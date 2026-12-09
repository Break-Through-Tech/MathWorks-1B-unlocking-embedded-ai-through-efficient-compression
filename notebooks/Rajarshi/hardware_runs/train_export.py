"""Retrain the pruned + INT8 autoencoder models with a 4096-point window and export them to C.

Same pipeline as ../autoencoder.py, with one change: the window is the first 4096 readings of each
sample (a power of two, so a simple radix-2 FFT can run on the microcontroller).
Everything generated goes into build/.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'     # see ../autoencoder.py

import copy
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader
from scipy import io, signal

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[2] / 'data'
BUILD = HERE / 'build'

WINDOW = 4096
N_BINS = 100
HIDDEN_DIM, LATENT_DIM = 64, 8
SEEDS = range(5)
EXPORT_SEED = 0                                 # fixed in advance, not picked by its test result
LEVELS = [25, 50, 62.5, 75, 87.5]
torch.backends.quantized.engine = 'qnnpack'

def load_split(name):
    data = io.loadmat(DATA_DIR / f'{name}.mat')
    X = np.ascontiguousarray(data[f'{name}Data'][:, :WINDOW], dtype=np.float32)
    y = [str(label[0][0]) for label in data[f'{name}Labels']]
    return X, y

(X_train, y_train), (X_val, y_val), (X_test, y_test) = [load_split(n) for n in ('train', 'val', 'test')]
classes = sorted(set(y_train))
y_train_t, y_val_t, y_test_t = [torch.tensor([classes.index(c) for c in y]) for y in (y_train, y_val, y_test)]

def envelope_spectrum(X):
    X = X.astype(np.float64)
    X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    envelope = np.abs(signal.hilbert(X, axis=1))
    envelope = envelope - envelope.mean(axis=1, keepdims=True)
    return np.log1p(np.abs(np.fft.rfft(envelope, axis=1))[:, 1:N_BINS + 1])

S_train, S_val, S_test = [envelope_spectrum(X) for X in (X_train, X_val, X_test)]
train_mean, train_std = float(S_train.mean()), float(S_train.std())
S_train_t, S_val_t, S_test_t = [
    torch.from_numpy(np.ascontiguousarray((S - train_mean) / train_std, dtype=np.float32))
    for S in (S_train, S_val, S_test)]


# ---- model, training, pruning, quantization (as in ../autoencoder.py) ----

class FaultAutoencoder(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N_BINS, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, N_BINS))

    def forward(self, x):
        return self.decoder(self.encoder(x))

class EncoderClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        self.encoder.requires_grad_(False)
        self.fc = nn.Linear(encoder[-1].out_features, 3)

    def forward(self, x):
        return self.fc(self.encoder(x))

def train_model(model, criterion, X_tr, y_tr, X_va, y_va, epochs, lr, seed, batch_size=32):
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-5)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_loss, best_state = float('inf'), None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            va_loss = criterion(model(X_va), y_va).item()
        if va_loss < best_loss:
            best_loss, best_state = va_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

def train_both_stages(autoencoder, head_state, seed, ae_epochs, clf_epochs):
    train_model(autoencoder, nn.MSELoss(), S_train_t, S_train_t, S_val_t, S_val_t, ae_epochs, 1e-3, seed)
    classifier = EncoderClassifier(autoencoder.encoder)
    if head_state is not None:
        classifier.fc.load_state_dict(head_state)
    train_model(classifier, nn.CrossEntropyLoss(), S_train_t, y_train_t, S_val_t, y_val_t, clf_epochs, 1e-2, seed)
    return classifier

def strongest(layer, n):
    return layer.weight.norm(dim=1).topk(n).indices.sort().values

@torch.no_grad()
def copy_weights(new, old, outputs=slice(None), inputs=slice(None)):
    new.weight.copy_(old.weight[outputs][:, inputs])
    new.bias.copy_(old.bias[outputs])

def prune_model(autoencoder, classifier, percent):
    keep = 1 - percent / 100
    n_hidden, n_latent = max(1, round(HIDDEN_DIM * keep)), max(1, round(LATENT_DIM * keep))
    hidden = strongest(autoencoder.encoder[0], n_hidden)
    latent = strongest(autoencoder.encoder[2], n_latent)
    dec_hidden = strongest(autoencoder.decoder[0], n_hidden)
    small = FaultAutoencoder(n_hidden, n_latent)
    copy_weights(small.encoder[0], autoencoder.encoder[0], outputs=hidden)
    copy_weights(small.encoder[2], autoencoder.encoder[2], outputs=latent, inputs=hidden)
    copy_weights(small.decoder[0], autoencoder.decoder[0], outputs=dec_hidden, inputs=latent)
    copy_weights(small.decoder[2], autoencoder.decoder[2], inputs=dec_hidden)
    head = nn.Linear(n_latent, 3)
    copy_weights(head, classifier.fc, inputs=latent)
    return small, head.state_dict()

def quantize(classifier):
    encoder = copy.deepcopy(classifier.encoder)
    model = nn.Sequential(torch.ao.quantization.QuantStub(), encoder[0], encoder[1], encoder[2],
                          copy.deepcopy(classifier.fc), torch.ao.quantization.DeQuantStub()).eval()
    model.requires_grad_(False)
    model.qconfig = torch.ao.quantization.get_default_qconfig('qnnpack')
    torch.ao.quantization.fuse_modules(model, [['1', '2']], inplace=True)
    torch.ao.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        model(S_train_t)
    torch.ao.quantization.convert(model, inplace=True)
    return model

@torch.no_grad()
def accuracy(model, X, y):
    return (model(X).argmax(dim=1) == y).float().mean().item()


# ---- C export ----

def c_array(ctype, name, values, fmt):
    body = ',\n  '.join(', '.join(fmt(v) for v in values[i:i + 12]) for i in range(0, len(values), 12))
    return f'static const {ctype} {name}[{len(values)}] = {{\n  {body}\n}};\n'

def c_float(v):
    return f'{float(v):.9e}f'

def export_model(model, folder):
    """Write model.h with the INT8 weights, INT32 biases, scales and zero points."""
    quant_in, layers = model[0], [model[1], model[3], model[4]]
    in_scale, in_zero = float(quant_in.scale), int(quant_in.zero_point)
    out = ['/* Generated by train_export.py */', '#include <stdint.h>',
           f'#define N_BINS {N_BINS}', f'#define N_HIDDEN {layers[0].out_features}',
           f'#define N_LATENT {layers[1].out_features}', '#define N_CLASSES 3',
           f'#define FEATURE_MEAN {c_float(train_mean)}', f'#define FEATURE_STD {c_float(train_std)}',
           f'#define INPUT_SCALE {c_float(in_scale)}', f'#define INPUT_ZERO {in_zero}', '']
    scale = in_scale
    for i, layer in enumerate(layers, start=1):
        weight = layer.weight()
        w_scale = float(weight.q_scale())
        assert int(weight.q_zero_point()) == 0
        bias_q = np.round(layer.bias().detach().numpy().astype(np.float64) / (scale * w_scale)).astype(np.int64)
        out.append(c_array('int8_t', f'w{i}', weight.int_repr().numpy().ravel().tolist(), str))
        out.append(c_array('int32_t', f'b{i}', bias_q.tolist(), str))
        out.append(f'#define L{i}_MULT {c_float(scale * w_scale / float(layer.scale))}')
        out.append(f'#define L{i}_ZERO {int(layer.zero_point)}\n')
        scale = float(layer.scale)
    (folder / 'model.h').write_text('\n'.join(out))


def main():
    BUILD.mkdir(exist_ok=True)
    angles = -2 * np.pi * np.arange(WINDOW // 2) / WINDOW
    twiddle = np.stack([np.cos(angles), np.sin(angles)], axis=1).ravel()
    (BUILD / 'twiddle.h').write_text(f'#define WINDOW {WINDOW}\n' + c_array('float', 'twiddle', twiddle, c_float))
    X_test.tofile(BUILD / 'test_windows.bin')
    S_test_t.numpy().tofile(BUILD / 'test_features.bin')

    results = []
    base = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        autoencoder = FaultAutoencoder()
        base.append((autoencoder, train_both_stages(autoencoder, None, seed, 300, 200)))

    for percent in LEVELS:
        accs = {'val': [], 'test': []}
        for seed, (autoencoder, classifier) in zip(SEEDS, base):
            small, head_state = prune_model(autoencoder, classifier, percent)
            torch.manual_seed(seed)
            int8 = quantize(train_both_stages(small, head_state, seed, 100, 100))
            accs['val'].append(accuracy(int8, S_val_t, y_val_t))
            accs['test'].append(accuracy(int8, S_test_t, y_test_t))
            if seed == EXPORT_SEED:
                exported = int8

        tag = f'p{percent:g}'.replace('.', '_')
        folder = BUILD / tag
        folder.mkdir(exist_ok=True)
        export_model(exported, folder)
        with torch.no_grad():
            predictions = exported(S_test_t).argmax(dim=1)
        results.append({
            'tag': tag, 'percent': percent,
            'val_mean': float(np.mean(accs['val'])), 'test_mean': float(np.mean(accs['test'])),
            'test_worst': float(min(accs['test'])),
            'exported_test': accuracy(exported, S_test_t, y_test_t),
            'pytorch_predictions': predictions.tolist(),
        })
        r = results[-1]
        print(f"{percent:>5}%  val {r['val_mean']:.4f}  test mean {r['test_mean']:.4f}  "
              f"worst {r['test_worst']:.4f}  exported (seed {EXPORT_SEED}) {r['exported_test']:.4f}", flush=True)

    (BUILD / 'results.json').write_text(json.dumps(
        {'labels': y_test_t.tolist(), 'classes': classes, 'models': results}))


if __name__ == '__main__':
    main()
