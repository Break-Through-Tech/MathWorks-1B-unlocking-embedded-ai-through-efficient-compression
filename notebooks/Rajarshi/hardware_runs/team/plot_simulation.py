"""Accuracy, RAM and flash of all compressed models in the STM32F303RE simulation.

Reads team_results.json and the autoencoder's model_info.json.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
team = json.loads((HERE / 'team_results.json').read_text())
mine = json.loads((HERE.parent / 'model_62.5_int8' / 'model_info.json').read_text())
sim = mine['stm32f303re_emulated']

rows = []                   # name, accuracy, RAM bytes, flash bytes (None: does not fit)
for r in team:
    name = f"{r['owner']}: {r['description'].replace(' + INT8', '').replace('Spectrogram CNN', 'Spec CNN')}"
    if r['fits']:
        rows.append((name, r['emulated_accuracy'], r['ram_total'], r['flash']))
    else:
        rows.append((name, None, None, None))
rows.append(('Rajarshi: Autoencoder, structured 62.5%', mine['test_accuracy_this_model'],
             sim['ram_bytes'], sim['flash_bytes']))
rows.sort(key=lambda r: (r[2] is None, r[2] or 0))      # least RAM at the top, misfits last

y = np.arange(len(rows))[::-1]
fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True)
panels = (('Test accuracy (%)', 1, 100, 118, '#1baf7a', '{:.1f}'),
          ('RAM (KB)', 2, 1 / 1024, 76, '#2a78d6', '{:.1f}'),
          ('Flash (KB)', 3, 1 / 1024, 25, '#eb6834', '{:.1f}'))
for ax, (title, column, scale, limit, color, fmt) in zip(axes, panels):
    for position, row in zip(y, rows):
        if row[column] is None:
            ax.text(limit * 0.02, position, 'does not fit', va='center', fontsize=9, style='italic',
                    color='#52514e')
            continue
        value = row[column] * scale
        ax.barh(position, value, height=0.6, color=color)
        ax.text(value + limit * 0.012, position, fmt.format(value), va='center', fontsize=9, color='#0b0b0b',
                zorder=3, bbox=dict(facecolor='#fcfcfb', edgecolor='none', pad=0.5))
    ax.set_xlim(0, limit)
    ax.set_title(title, color='#0b0b0b', fontsize=12)
    for side in ('top', 'right', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e', length=0)
    ax.set_xticks([])
    ax.set_facecolor('#fcfcfb')
axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
axes[1].axvline(64, color='#52514e', linewidth=1, linestyle='--')
axes[1].text(65, y.max(), 'Limit\n64 KB', fontsize=8.5, color='#52514e', va='center')
fig.suptitle('Model performance on the STM32F303RE', color='#0b0b0b', fontsize=14)
fig.text(0.01, 0.015, 'All models INT8. Higher accuracy and lower memory are better. Flash limit is 512 KB.',
         fontsize=8.5, color='#52514e')
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(HERE / 'simulation_results.png', dpi=150)
