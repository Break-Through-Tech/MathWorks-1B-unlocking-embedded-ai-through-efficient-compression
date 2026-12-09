# STM32F303RE simulation of the pruned + INT8 autoencoder models

## Run it

Needs the `mathworks1b` conda environment and Docker (the container is built for Apple Silicon / arm64).

```bash
cd notebooks/Rajarshi/hardware_runs
docker build -t stm32-sim .
python train_export.py      # retrain with a 4096-point window, export weights to build/
python run_simulation.py    # check C on this computer, compile for STM32, run in Renode
```

## Files

| File | Purpose |
|------|---------|
| `train_export.py` | Training, pruning, INT8 quantization, export to C headers |
| `inference.c`, `inference.h` | Preprocessing (float32) and INT8 inference in C |
| `main_host.c` | Compares the C features and predictions with Python |
| `main_stm32.c`, `stm32f303re.ld` | Firmware and memory layout |
| `stm32f303re.repl` | Renode description of the chip (CPU, memory, USART2 only) |
| `run_simulation.py` | Runs the checks, writes `simulation_results.json` |

## Results

Exported model is seed 0 at each pruning level. "Mean" and "worst" are test accuracy over seeds 0-4.
All five models gave the same class as PyTorch on 102/102 test windows, both in C on the host and
in the emulator.

| Pruned | Flash, total | of which weights | RAM (static + stack) | Emulated test acc. | Mean | Worst |
|--------|-------------|------------------|----------------------|--------------------|------|-------|
| 25%    | 24,352 B | 5,334 B | 33,524 B | 99.0%  | 99.2% | 97.1% |
| 50%    | 22,512 B | 3,496 B | 33,508 B | 100.0% | 98.8% | 97.1% |
| 62.5%  | 21,624 B | 2,601 B | 33,500 B | 100.0% | 99.0% | 98.0% |
| 75%    | 20,744 B | 1,722 B | 33,492 B | 97.1%  | 97.8% | 97.1% |
| 87.5%  | 19,820 B |   855 B | 33,476 B | 88.2%  | 91.4% | 81.4% |

Chip limits: 512 KB flash, 64 KB SRAM (plus 16 KB CCM, unused here).
The FFT lookup table is 16,384 B of the flash total.

## Limits of this simulation

- No latency or power figures. Renode is not cycle-accurate.
- Only the CPU, memory and USART2 are modelled. No clock setup, ADC, DMA or timers, so the firmware
  is not ready to flash and collect real sensor data.
- Test windows are read from an extra emulated memory region that the real board does not have.
- RAM excludes sensor buffering (4096 16-bit readings would add 8 KB) and interrupt stack.
- The window is the first 4096 readings of each 5000-reading sample.
- The data comes from a single test rig.

## Final model: `model_62.5_int8`

62.5% structured pruning + INT8 (seed 0). Test accuracy 99.0% mean over 5 seeds (worst 98.0%).

| File in `model_62.5_int8/` | Contents |
|------|----------|
| `model_62.5_int8.pt` | TorchScript INT8 model; input is the 100 scaled envelope-spectrum features |
| `model.h`, `twiddle.h` | Weights and FFT table used by `inference.c` |
| `model_info.json` | Preprocessing values, accuracy and memory figures |

Load in Python with `torch.backends.quantized.engine = 'qnnpack'`, then `torch.jit.load(...)`.
Recreate with `python save_final.py` (after the two steps above).
