"""Landon's CNN before and after compression (4-8-16 structured pruning + INT8).

Accuracy is the 5-seed mean from landon_seeds.json. Weight storage is calculated: 4 bytes per FP32
parameter; INT8 uses 1 byte per weight and 4 per bias (the exported figure).
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
seeds = json.loads((HERE / 'landon_seeds.json').read_text())
saved = next(r for r in json.loads((HERE / 'team_results.json').read_text()) if r['tag'] == 'landon_4_8_16_int8')

def count(c1, c2, c3):      # BearingCNN: kernels 15, 9, 5 and a 3-class output layer
    return (c1 * 15 + c1) + (c1 * c2 * 9 + c2) + (c2 * c3 * 5 + c3) + (c3 * 3 + 3)

full, small = count(16, 32, 64), count(4, 8, 16)
full_kb, small_kb = full * 4 / 1024, saved['weight_bytes'] / 1024
full_acc = np.mean([s['baseline_fp32_test'] for s in seeds]) * 100
small_acc = np.mean([s['emulated_test'] for s in seeds]) * 100

panels = (('Parameters', [full, small], [f'{full:,}', f'{small:,}'], f'{full / small:.0f}x fewer'),
          ('Weight storage', [full_kb, small_kb], [f'{full_kb:.1f} KB', f'{small_kb:.1f} KB'],
           f'{full_kb / small_kb:.0f}x smaller'),
          ('Test accuracy (5-seed mean)', [full_acc, small_acc], [f'{full_acc:.1f}%', f'{small_acc:.1f}%'],
           f'{full_acc - small_acc:.1f} points lower'))

fig, axes = plt.subplots(1, 3, figsize=(11, 4.8))
for ax, (title, values, labels, change) in zip(axes, panels):
    ax.bar([0, 1], values, width=0.62, color=['#c3c2b7', '#2a78d6'])       # bars start at zero
    for x, value, label in zip([0, 1], values, labels):
        ax.text(x, value + max(values) * 0.02, label, ha='center', va='bottom', fontsize=11, color='#0b0b0b')
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_title(f'{title}\n', color='#0b0b0b', fontsize=12)
    ax.text(0.5, 1.02, change, transform=ax.transAxes, ha='center', fontsize=10, color='#52514e')
    ax.set_xticks([0, 1], ['Full model', 'Compressed'])
    ax.set_yticks([])
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e', length=0)
    ax.set_facecolor('#fcfcfb')
fig.suptitle("Landon's CNN: Before and After Compression", color='#0b0b0b', fontsize=14)
fig.text(0.01, 0.02, 'Compressed = structured pruning to 4-8-16 filters + INT8 quantization.',
         fontsize=9, color='#52514e')
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout(rect=(0, 0.05, 1, 0.97), w_pad=3)
fig.savefig(HERE / 'landon_compression.png', dpi=150)
print(full, small, round(full_kb, 2), round(small_kb, 2), full_acc, small_acc)
