"""RAM and flash of every compressed model that fits on the STM32F303RE, with its accuracy.

Reads team_results.json, landon_seeds.json and the autoencoder's model_info.json. The 5-seed means for
the autoencoder and Liezeil come from those files; Landon's is from the retrained seeds.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
team = json.loads((HERE / 'team_results.json').read_text())
seeds = json.loads((HERE / 'landon_seeds.json').read_text())
mine = json.loads((HERE.parent / 'model_62.5_int8' / 'model_info.json').read_text())

rows = []
for r in team:
    if not r['fits']:
        continue
    mean = r['seed_mean'] if r['seeds'] == 5 else None
    if r['tag'] == 'landon_4_8_16_int8':
        mean = np.mean([s['emulated_test'] for s in seeds])
    name = f"{r['owner']}: {r['description'].replace(' + INT8', '').replace('Spectrogram CNN', 'Spec CNN')}"
    rows.append((name, r['ram_total'], r['flash'], r['emulated_accuracy'], mean, r['owner'] == 'Landon'))
sim = mine['stm32f303re_emulated']
rows.append(('Rajarshi: Autoencoder, structured 62.5%', sim['ram_bytes'], sim['flash_bytes'],
             mine['test_accuracy_this_model'], mine['test_accuracy_5_seed_mean'], False))
rows.sort(key=lambda r: r[1])                       # least RAM at the top

y = np.arange(len(rows))[::-1]
colors = ['#2a78d6' if r[5] else '#c3c2b7' for r in rows]
labels = [f"{r[0]}\n{r[3] * 100:.1f}% test" for r in rows]

fig, (ram_ax, flash_ax) = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
for ax, column, title in ((ram_ax, 1, 'RAM (KB)'), (flash_ax, 2, 'Flash (KB)')):
    values = [r[column] / 1024 for r in rows]
    ax.barh(y, values, height=0.6, color=colors)
    for position, value in zip(y, values):
        ax.text(value + 0.6, position, f'{value:.1f}', va='center', fontsize=9, color='#0b0b0b')
    ax.set_title(title, color='#0b0b0b', fontsize=12)
    for side in ('top', 'right', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e', length=0)
    ax.set_xticks([])
    ax.set_facecolor('#fcfcfb')
ram_ax.set_yticks(y, labels, fontsize=8.5)
ram_ax.set_xlim(0, 74)
ram_ax.axvline(64, color='#52514e', linewidth=1, linestyle='--')
ram_ax.text(64.8, y.max(), 'Board limit\n64 KB', fontsize=8.5, color='#52514e', va='center')
flash_ax.set_xlim(0, 25)
fig.suptitle('Compressed models on the STM32F303RE', color='#0b0b0b', fontsize=14)
fig.text(0.01, 0.015, 'All INT8, lower memory is better. Flash limit is 512 KB (far off this scale). '
         'Test set: 102 windows. RAM depends on the inference code used.', fontsize=8.5, color='#52514e')
fig.patch.set_facecolor('#fcfcfb')
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(HERE / 'memory_comparison.png', dpi=150)
