"""Retrain Landon's structured 4-8-16 + INT8 model with 5 seeds and run each on the emulated STM32.

Uses Landon's model, fine-tuning, structured pruning and quantization code (read only).
The baseline training loop repeats Landon/train_model.py's defaults without writing its output files.
Run export_team.py and run_team.py first (they create build/testdata.bin).
"""
import argparse
import copy
import json
import random
import export_team as team          # sets up paths, data and threads; import before torch use
import run_team as sim
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train_model import BearingCNN, run_epoch
import compress_model as landon

SEEDS = range(5)
ORDER = team.NORMAL_FIRST
ARGS = argparse.Namespace(learning_rate=0.001, finetune_epochs=30, patience=8)    # Landon's defaults
CPU = torch.device('cpu')

# Landon's saved model has per-channel weights (made on an x86 machine, "fbgemm" settings).
# Use the same settings here; the default on this Mac would be different.
fbgemm = torch.ao.quantization.get_default_qconfig('fbgemm')
torch.ao.quantization.get_default_qconfig = lambda *a, **k: fbgemm

datasets = {split: TensorDataset(team.RAW[split], team.labels(y, ORDER))
            for split, y in (('train', team.y_train), ('val', team.y_val), ('test', team.y_test))}

def train_baseline(loaders):
    model = BearingCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss, best_state, stale = float('inf'), None, 0
    for _ in range(30):
        run_epoch(model, loaders['train'], criterion, CPU, optimizer)
        val_loss = run_epoch(model, loaders['val'], criterion, CPU)[0]
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    return model.eval()

def layers_of(quantized):
    quant, net = quantized[0], quantized[1]
    layers = [team.conv(net[0], True, None), team.maxpool((1, 4)), team.conv(net[3], True, None),
              team.maxpool((1, 4)), team.conv(net[6], True, None), team.globalpool(),
              team.linear(net[11], False)]
    return quant, layers

rows = []
for seed in SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders = {'train': DataLoader(datasets['train'], batch_size=32, shuffle=True),
               'val': DataLoader(datasets['val'], batch_size=32)}
    baseline = train_baseline(loaders)

    slim = baseline                                 # prune in steps, as compress_model.py does
    for keep in (0.75, 0.5, 0.375, 0.25):
        widths = [max(1, round(w * keep)) for w in landon.conv_widths(baseline)]
        slim = landon.fine_tune(landon.prune_structured(slim, widths), loaders, ARGS)
    assert widths == [4, 8, 16]
    int8 = landon.quantize_int8(slim, team.RAW['train'])

    tag = f'landon_seed{seed}'
    quant, layers = layers_of(int8)
    team.export(team.BUILD / tag, layers, float(quant.scale), int(quant.zero_point), (1, 1, 5000), 'raw')
    expected = team.predict(int8, team.RAW['test']).tolist()
    labels = team.labels(team.y_test, ORDER).tolist()
    host = sim.check_on_host(tag)
    sizes = sim.build_firmware(tag)
    emulated, stack = sim.emulate(tag, len(labels))
    row = {'seed': seed,
           'baseline_fp32_test': team.accuracy(baseline, team.RAW['test'], team.y_test, ORDER),
           'pruned_fp32_test': team.accuracy(slim, team.RAW['test'], team.y_test, ORDER),
           'int8_val': team.accuracy(int8, team.RAW['val'], team.y_val, ORDER),
           'int8_test': team.accuracy(int8, team.RAW['test'], team.y_test, ORDER),
           'emulated_test': sim.accuracy(emulated, labels),
           'emulated_agrees': sum(a == b for a, b in zip(emulated, expected)),
           'host_agrees': sum(a == b for a, b in zip(host, expected)),
           'flash': sizes['flash'], 'ram': sizes['ram_static'] + stack}
    rows.append(row)
    print(json.dumps(row), flush=True)

tests = [r['emulated_test'] for r in rows]
print(f'emulated test accuracy: mean {np.mean(tests):.4f}, worst {min(tests):.4f}, best {max(tests):.4f}')
(sim.HERE / 'landon_seeds.json').write_text(json.dumps(rows, indent=2))
