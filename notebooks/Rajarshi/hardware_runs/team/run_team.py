"""Check each exported model on this computer, build it for the STM32F303RE and run it in Renode.

Run export_team.py first. Uses the stm32-sim container built from ../Dockerfile.
"""
import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # hardware_runs/
BUILD = HERE / 'build'
CFLAGS = ['-O2', '-std=c11', '-Wall', '-Wextra']
ARM_FLAGS = ['-mcpu=cortex-m4', '-mthumb', '-mfpu=fpv4-sp-d16', '-mfloat-abi=hard', '-ffunction-sections',
             '-fdata-sections', '-fno-math-errno', '-ffreestanding', '-nostartfiles', '--specs=nano.specs',
             '-Wl,--gc-sections', '-T', '../stm32f303re.ld']

def run(command, check=True, timeout=None):
    done = subprocess.run(command, cwd=HERE, capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{done.stdout}\n{done.stderr}")
    return done

def docker(*command, name=None):
    return ['docker', 'run', '--rm', '--network', 'none', *(['--name', name] if name else []),
            '-v', f'{ROOT}:/work', '-w', '/work/team', 'stm32-sim', *command]

def check_on_host(tag):
    run(['cc', *CFLAGS, '-I', f'build/{tag}', '-I', '.', 'engine.c', 'main_host.c', '-o', f'build/{tag}/host', '-lm'])
    return [int(v) for v in run([str(BUILD / tag / 'host')]).stdout.split()]

def build_firmware(tag):
    """Returns memory sizes, or None if the linker says the program does not fit."""
    elf = f'build/{tag}/firmware.elf'
    done = run(docker('arm-none-eabi-gcc', *CFLAGS, *ARM_FLAGS, '-I', f'build/{tag}', '-I', '.',
                      'main_stm32.c', 'engine.c', '-o', elf, '-lm'), check=False)
    if done.returncode:
        if 'will not fit' in done.stderr or 'overflowed' in done.stderr:
            return None
        raise RuntimeError(done.stderr)
    sections = {}
    for line in run(docker('arm-none-eabi-size', '-A', elf)).stdout.split('\n'):
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit():
            sections[parts[0]] = int(parts[1])
    return {'flash': sections.get('.text', 0) + sections.get('.ARM.exidx', 0) + sections.get('.data', 0),
            'ram_static': sections.get('.data', 0) + sections.get('.bss', 0)}

def emulate(tag, n_windows, limit_seconds=3600):
    log = BUILD / tag / 'uart.log'
    log.unlink(missing_ok=True)
    (BUILD / tag / 'run.resc').write_text(f'''mach create
machine LoadPlatformDescription @/work/team/stm32f303re.repl
sysbus LoadELF @/work/team/build/{tag}/firmware.elf
sysbus LoadBinary @/work/team/build/testdata.bin 0x90000000
cpu VectorTableOffset 0x08000000
usart2 CreateFileBackend @/work/team/build/{tag}/uart.log true
start
''')
    name = f'stm32-{tag}'
    command = (f'sleep infinity | /opt/renode/renode --console --disable-xwt --plain '
               f'-e "include @/work/team/build/{tag}/run.resc" > build/{tag}/renode.log 2>&1')
    process = subprocess.Popen(docker('sh', '-c', command, name=name), cwd=HERE)
    started = time.time()
    try:
        while True:
            text = log.read_text(errors='replace') if log.exists() else ''
            if 'done' in text or 'FAULT' in text:
                break
            if process.poll() is not None or time.time() - started > limit_seconds:
                raise RuntimeError(f'{tag}: emulation stopped early. See build/{tag}/renode.log\n{text[-300:]}')
            time.sleep(2)
    finally:
        run(['docker', 'kill', name], check=False)
        process.wait()
    predictions = [int(p) for p in re.findall(r'pred (\d)', text)]
    assert 'FAULT' not in text and len(predictions) == n_windows, f'{tag}: {len(predictions)} predictions'
    return predictions, int(re.search(r'stack (\d+)', text).group(1))

def accuracy(predictions, labels):
    return sum(p == l for p, l in zip(predictions, labels)) / len(labels)

def main():
    models = json.loads((BUILD / 'results.json').read_text())
    n = len(models[0]['labels'])
    (BUILD / 'testdata.bin').write_bytes(struct.pack('<I', n) + (BUILD / 'test_windows.bin').read_bytes())
    only = sys.argv[1:]
    report = []
    for model in models:
        tag = model['tag']
        if only and tag not in only:
            continue
        host = check_on_host(tag)
        assert len(host) == n
        row = {k: model[k] for k in ('tag', 'owner', 'description', 'source', 'weight_bytes', 'arena_bytes',
                                     'val_accuracy', 'test_accuracy', 'seed_mean', 'seeds')}
        row.update(host_accuracy=accuracy(host, model['labels']),
                   host_agrees=sum(a == b for a, b in zip(host, model['pytorch_predictions'])))
        sizes = build_firmware(tag)
        row['fits'] = sizes is not None
        if sizes:
            emulated, stack = emulate(tag, n)
            row.update(**sizes, stack=stack, ram_total=sizes['ram_static'] + stack,
                       emulated_accuracy=accuracy(emulated, model['labels']),
                       emulated_agrees=sum(a == b for a, b in zip(emulated, model['pytorch_predictions'])))
        report.append(row)
        print(json.dumps(row), flush=True)
    if not only:
        (HERE / 'team_results.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
