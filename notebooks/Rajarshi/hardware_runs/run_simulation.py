"""Check the C code on this computer, build it for the STM32F303RE, and run it in Renode.

Run train_export.py first, and build the container once:  docker build -t stm32-sim .
"""
import json
import re
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / 'build'
CFLAGS = ['-O2', '-std=c11', '-Wall', '-Wextra']
ARM_FLAGS = ['-mcpu=cortex-m4', '-mthumb', '-mfpu=fpv4-sp-d16', '-mfloat-abi=hard', '-ffunction-sections',
             '-fdata-sections', '-fno-math-errno', '-ffreestanding', '-nostartfiles', '--specs=nano.specs',
             '-Wl,--gc-sections', '-T', 'stm32f303re.ld']

def run(command, **kwargs):
    done = subprocess.run(command, cwd=HERE, capture_output=True, text=True, **kwargs)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{done.stdout}\n{done.stderr}")
    return done.stdout

def docker(*command, **kwargs):
    return run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{HERE}:/work', '-w', '/work',
                'stm32-sim', *command], **kwargs)

def accuracy(predictions, labels):
    return sum(p == l for p, l in zip(predictions, labels)) / len(labels)

def check_on_host(tag):
    run(['cc', *CFLAGS, '-I', 'build', '-I', f'build/{tag}', '-I', '.', 'inference.c', 'main_host.c',
         '-o', f'build/{tag}/host', '-lm'])
    lines = run([str(BUILD / tag / 'host')]).split('\n')
    rows = [line.split() for line in lines if line]
    return [int(r[0]) for r in rows], max(float(r[1]) for r in rows)

def build_firmware(tag):
    elf = f'build/{tag}/firmware.elf'
    docker('arm-none-eabi-gcc', *CFLAGS, *ARM_FLAGS, '-I', 'build', '-I', f'build/{tag}', '-I', '.',
           'main_stm32.c', 'inference.c', '-o', elf, '-lm')
    sections = {}
    for line in docker('arm-none-eabi-size', '-A', elf).split('\n'):
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit():
            sections[parts[0]] = int(parts[1])
    symbols = {}
    for line in docker('arm-none-eabi-nm', '-S', elf).split('\n'):
        parts = line.split()
        if len(parts) == 4:
            symbols[parts[3]] = int(parts[1], 16)
    flash = sections.get('.text', 0) + sections.get('.ARM.exidx', 0) + sections.get('.data', 0)
    return {
        'flash_total': flash,
        'flash_weights': sum(symbols.get(n, 0) for n in ('w1', 'w2', 'w3', 'b1', 'b2', 'b3')),
        'flash_fft_table': symbols.get('twiddle', 0),
        'ram_static': sections.get('.data', 0) + sections.get('.bss', 0),
    }

def emulate(tag, n_windows):
    log = BUILD / tag / 'uart.log'
    log.unlink(missing_ok=True)
    script = BUILD / tag / 'run.resc'
    script.write_text(f'''mach create
machine LoadPlatformDescription @/work/stm32f303re.repl
sysbus LoadELF @/work/build/{tag}/firmware.elf
sysbus LoadBinary @/work/build/testdata.bin 0x90000000
cpu VectorTableOffset 0x08000000
usart2 CreateFileBackend @/work/build/{tag}/uart.log true
emulation RunFor "00:00:01"
''')
    # Keep advancing virtual time until the firmware reports it is done
    wait = (f'(cat /work/build/{tag}/run.resc; '
            f'for i in $(seq 1 2000); do grep -qE "done|FAULT" /work/build/{tag}/uart.log 2>/dev/null && break; '
            'echo \'emulation RunFor "00:00:02"\'; sleep 0.3; done; echo quit) '
            '| /opt/renode/renode --console --disable-xwt --plain > /work/build/' + tag + '/renode.log 2>&1')
    docker('sh', '-c', wait, timeout=1800)
    text = log.read_text() if log.exists() else ''
    if 'done' not in text:
        raise RuntimeError(f'{tag}: firmware did not finish. See build/{tag}/renode.log\n{text[-500:]}')
    predictions = [int(p) for p in re.findall(r'pred (\d)', text)]
    assert len(predictions) == n_windows, f'{tag}: got {len(predictions)} of {n_windows} predictions'
    return predictions, int(re.search(r'stack (\d+)', text).group(1))

def main():
    results = json.loads((BUILD / 'results.json').read_text())
    labels = results['labels']
    windows = (BUILD / 'test_windows.bin').read_bytes()
    (BUILD / 'testdata.bin').write_bytes(struct.pack('<I', len(labels)) + windows)

    report = []
    for model in results['models']:
        tag = model['tag']
        host, feature_error = check_on_host(tag)
        sizes = build_firmware(tag)
        emulated, stack = emulate(tag, len(labels))
        row = {
            'percent': model['percent'], **sizes, 'stack': stack,
            'ram_total': sizes['ram_static'] + stack,
            'feature_error': feature_error,
            'acc_pytorch': accuracy(model['pytorch_predictions'], labels),
            'acc_host_c': accuracy(host, labels),
            'acc_emulated': accuracy(emulated, labels),
            'host_vs_pytorch': sum(a == b for a, b in zip(host, model['pytorch_predictions'])),
            'emulated_vs_pytorch': sum(a == b for a, b in zip(emulated, model['pytorch_predictions'])),
            'seed_test_mean': model['test_mean'], 'seed_test_worst': model['test_worst'],
            'seed_val_mean': model['val_mean'],
        }
        report.append(row)
        print(json.dumps(row), flush=True)
    (HERE / 'simulation_results.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
