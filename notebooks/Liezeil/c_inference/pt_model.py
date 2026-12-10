"""Loads the PyTorch models and data."""
import os
import subprocess
import sys
import warnings
from pathlib import Path

# torch crashes in this conda env with more than one thread
os.environ["OMP_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
# Used if this branch lacks the model files
SOURCE_COMMIT = "00f2979"
WEIGHTS = "weights/spec_cnn_c1_4_c2_4_seed0.pt"
DATA = "processed_data/spectrograms_128.npz"
FILES = ["model.py", "compress.py", WEIGHTS, DATA]
BATCH_SIZE = 32  # as in quantize_ptq.py


def source_dir():
    if all((HERE.parent / f).exists() for f in FILES):
        return HERE.parent
    inputs = HERE / "inputs"
    for name in FILES:
        target = inputs / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(
                ["git", "show", f"{SOURCE_COMMIT}:notebooks/Liezeil/{name}"],
                cwd=HERE, check=True, capture_output=True).stdout
            target.write_bytes(blob)
    return inputs


SOURCE = source_dir()
sys.path.insert(0, str(SOURCE))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
from compress import quantize  # noqa: E402
from model import SpecCNN  # noqa: E402


def load():
    """Returns the FP32 model, INT8 model and data."""
    data = dict(np.load(SOURCE / DATA))
    model = SpecCNN(conv1_filters=4, conv2_filters=4)
    model.load_state_dict(torch.load(SOURCE / WEIGHTS, weights_only=True))
    model.eval()
    calib = TensorDataset(torch.from_numpy(data["X_train"]).unsqueeze(1),
                          torch.from_numpy(data["y_train"]))
    quant_model = quantize(model, DataLoader(calib, batch_size=BATCH_SIZE, shuffle=False))
    return model, quant_model, data


# Same order as the C code
LAYER_NAMES = ["quantize", "conv1+relu", "pool1", "conv2+relu", "pool2",
               "conv3+relu", "avgpool", "linear"]


def layer_outputs(quant_model, x):
    """Every layer's integer output for one spectrogram."""
    f = quant_model.features
    with torch.no_grad():
        t = quant_model.quant(torch.from_numpy(x)[None, None])
        outputs = [t]
        for index in (0, 3, 4, 7, 8, 11):
            t = f[index](t)
            outputs.append(t)
        outputs.append(quant_model.classifier(t.flatten(1)))
    return [o.int_repr().numpy().ravel() for o in outputs]
