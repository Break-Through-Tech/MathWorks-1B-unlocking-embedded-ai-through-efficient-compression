"""Plot Landon's 4-8-16 model: test accuracy for each of the 5 retrained seeds (landon_seeds.json)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / 'landon_seeds.json').read_text())
seeds = np.array([r['seed'] for r in rows])
# Many values are exactly 100%, so lines get thinner and markers smaller from first to last:
# where they coincide, all three stay visible
series = [('baseline_fp32_test', 'Full model (FP32)', '#2a78d6', 'o', 8, 15),
          ('pruned_fp32_test', 'Pruned 4-8-16 (FP32)', '#eb6834', 's', 4.5, 10),
          ('emulated_test', 'Pruned 4-8-16 + INT8 (emulated STM32)', '#1baf7a', '^', 2, 6)]

fig, ax = plt.subplots(figsize=(8, 4.8))
for key, label, color, marker, width, size in series:
    ax.plot(seeds, [r[key] * 100 for r in rows], color=color, linewidth=width, marker=marker,
            markersize=size, label=label)

int8 = [r['emulated_test'] * 100 for r in rows]
low = int(np.argmin(int8))
ax.annotate(f'{int8[low]:.1f}%', (seeds[low], int8[low]), textcoords='offset points', xytext=(10, -4),
            color='#0b0b0b', fontsize=9)

ax.set_title("Landon's CNN: Test Accuracy by Seed", color='#0b0b0b', fontsize=13, pad=12)
ax.set_xlabel('Training seed', color='#52514e')
ax.set_ylabel('Test accuracy (%), axis starts at 94', color='#52514e')
ax.set_xticks(seeds)
ax.set_xlim(-0.25, 4.25)
ax.set_ylim(94, 100.6)
ax.legend(frameon=False, labelcolor='#52514e', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.5, handlelength=3, markerscale=0.8)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_color('#c3c2b7')
ax.tick_params(colors='#52514e')
ax.yaxis.grid(True, color='#e1e0d9', linewidth=0.8)
ax.set_axisbelow(True)
fig.patch.set_facecolor('#fcfcfb')
ax.set_facecolor('#fcfcfb')
fig.tight_layout()
fig.savefig(HERE / 'landon_test_accuracy.png', dpi=150)
