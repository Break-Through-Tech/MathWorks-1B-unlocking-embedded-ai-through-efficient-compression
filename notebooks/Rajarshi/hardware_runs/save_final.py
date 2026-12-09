"""Save the final model (62.5% structured pruning + INT8, seed 0) to model_62.5_int8/.

Run train_export.py first. Retrains that one model and checks it is identical to the emulated one.
"""
import json
import shutil
import tempfile
from pathlib import Path
import torch
import train_export as te

PERCENT, NAME = 62.5, 'model_62.5_int8'
OUT = te.HERE / NAME

torch.manual_seed(te.EXPORT_SEED)
autoencoder = te.FaultAutoencoder()
classifier = te.train_both_stages(autoencoder, None, te.EXPORT_SEED, 300, 200)
small, head = te.prune_model(autoencoder, classifier, PERCENT)
torch.manual_seed(te.EXPORT_SEED)
model = te.quantize(te.train_both_stages(small, head, te.EXPORT_SEED, 100, 100))

# Must match what run_simulation.py tested
emulated_header = (te.BUILD / 'p62_5' / 'model.h').read_text()
with tempfile.TemporaryDirectory() as tmp:
    te.export_model(model, Path(tmp))
    assert (Path(tmp) / 'model.h').read_text() == emulated_header, 'weights differ from the emulated model'

OUT.mkdir(exist_ok=True)
(OUT / 'model.h').write_text(emulated_header)
shutil.copy(te.BUILD / 'twiddle.h', OUT / 'twiddle.h')
torch.jit.save(torch.jit.script(model), str(OUT / f'{NAME}.pt'))

reloaded = torch.jit.load(str(OUT / f'{NAME}.pt'))
with torch.no_grad():
    assert torch.equal(reloaded(te.S_test_t), model(te.S_test_t)), 'saved file gives different outputs'

results = next(m for m in json.loads((te.BUILD / 'results.json').read_text())['models']
               if m['percent'] == PERCENT)
sim = next(r for r in json.loads((te.HERE / 'simulation_results.json').read_text())
           if r['percent'] == PERCENT)
info = {
    'name': NAME,
    'status': 'final',
    'pruning': '62.5% structured (hidden 24, code 3)',
    'quantization': 'INT8 post-training static (qnnpack)',
    'seed': te.EXPORT_SEED,
    'classes': te.classes,
    'preprocessing': {'window': te.WINDOW, 'sample_rate_hz': 48828, 'bins': te.N_BINS,
                      'feature_mean': te.train_mean, 'feature_std': te.train_std},
    'test_accuracy_this_model': results['exported_test'],
    'test_accuracy_5_seed_mean': results['test_mean'],
    'test_accuracy_5_seed_worst': results['test_worst'],
    'stm32f303re_emulated': {'flash_bytes': sim['flash_total'], 'weight_bytes': sim['flash_weights'],
                             'ram_bytes': sim['ram_total']},
}
(OUT / 'model_info.json').write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
