# Team comparison: compressed models on an emulated STM32F303RE

Board limits: 512 KB flash, 64 KB SRAM (65,536 bytes). Emulated in Renode; no latency or power figures.

| Owner | Model (all INT8) | Test acc. | 5-seed mean | Flash (B) | RAM (B) | Weights from |
|---|---|---|---|---|---|---|
| Rajarshi | Autoencoder, structured 62.5% | 100% | 99.0% | 21,624 | 33,500 | retrained, 4096 window |
| Maayan | Large CNN, INT8 only | 100%* | - | does not fit | > 85,000 | saved |
| Maayan | Large CNN, structured 50% | 100% | - | 18,148 | 45,276 | saved |
| Landon | CNN, structured 4-8-16 | 100% | 99.2% | 3,824 | 10,268 | saved; mean from retraining |
| Bharathi | CNN, unstructured 50% | 100%* | - | does not fit | > 120,000 | saved |
| Bharathi | CNN, structured 8/16/32 | 100% | - | 5,340 | 60,268 | retrained |
| Bharathi | CNN, structured 4/8/16 | 99.0% | - | 3,408 | 30,268 | retrained |
| Bharathi | CNN, structured 2/4/8 | 94.1% | - | 2,852 | 15,268 | saved |
| Liezeil | Spectrogram CNN, INT8 only | 100% | 100% | 11,332 | 44,284 | saved, INT8 redone |
| Liezeil | Spectrogram CNN, structured 4/4 | 100% | 100% | 6,704 | 25,388 | saved, INT8 redone |
| Liezeil | Spectrogram CNN, structured 2/4 | 100% | 99.6% | 6,600 | 15,932 | saved, INT8 redone |
| Liezeil | Spectrogram CNN, 4/4 + projection | 100% | 100% | 5,728 | 25,396 | retrained |

\* Not emulated because it does not fit. Accuracy is from the same C code run on a computer.

Test accuracy is for one trained model on 102 windows. For every model that fits, the emulated chip
predicted the same class as PyTorch on all 102 windows.

## Landon 4-8-16 retrained with 5 seeds

`python seeds_landon.py` (after the steps below) retrains it with Landon's code and emulates each seed.
Emulated test accuracy for seeds 0-4: 100, 96.1, 100, 100, 100% (mean 99.2%, worst 96.1%).
Flash and RAM are the same for every seed. The saved model in the table was made by Landon.

## How to read it

- Flash is the whole compiled program. RAM is static memory plus measured stack.
- RAM depends on the inference code. Here convolutions run one layer at a time (`engine.c`).
  A library that merges convolution with pooling could need much less.
- RAM excludes interrupt stack and any sensor buffering beyond the model's input.
- The autoencoder uses 4096 readings per window; the other models use all 5000.
- Not run: FP32 and unstructured-only variants, compressed models whose weights were not saved
  (other than those marked retrained), and uncompressed models.
- All data comes from one test rig.

## Run it

```bash
cd notebooks/Rajarshi/hardware_runs
docker build -t stm32-sim .          # once
cd team
python export_team.py                # reads teammates' folders, writes build/
python run_team.py                   # writes team_results.json
```

`export_team.py` only reads teammates' folders.
