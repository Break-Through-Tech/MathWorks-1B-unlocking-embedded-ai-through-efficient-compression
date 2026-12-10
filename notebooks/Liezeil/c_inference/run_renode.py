"""Runs the firmware in Renode. Run export_header.py and test_host.py first."""
import json
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
IMAGE = "stm32-sim"
FLASH_LIMIT = 512 * 1024
RAM_LIMIT = 64 * 1024
CFLAGS = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
          "-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard",
          "-ffunction-sections", "-fdata-sections", "-fno-math-errno"]
LDFLAGS = ["-nostartfiles", "--specs=nano.specs", "-T", "stm32/stm32f303re.ld",
           "-Wl,--gc-sections", "-lm"]


def docker(*command, timeout=600):
    return subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-v", f"{HERE}:/work", "-w", "/work",
         IMAGE, *command],
        check=True, capture_output=True, text=True, timeout=timeout).stdout


def build_firmware():
    docker("arm-none-eabi-gcc", *CFLAGS, "-I", ".", "stm32/main.c", "cnn.c", "nn.c",
           "-o", "build/firmware.elf", *LDFLAGS)
    sections = {}
    for line in docker("arm-none-eabi-size", "-A", "build/firmware.elf").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit():
            sections[parts[0]] = int(parts[1])
    symbols = {}
    for line in docker("arm-none-eabi-nm", "-S", "build/firmware.elf").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            symbols[parts[-1]] = int(parts[1], 16) if len(parts) == 4 else 0
    assert not {"malloc", "_malloc_r", "_sbrk"} & set(symbols), "firmware links a heap"
    flash = sum(sections.get(s, 0) for s in (".text", ".ARM.exidx", ".data"))
    params = sum(size for name, size in symbols.items()
                 if re.fullmatch(r"(conv\d|fc)_(weight|bias)(\.\d+)?", name))
    return {"flash_bytes": flash, "flash_weights_and_biases_bytes": params,
            "ram_static_bytes": sections.get(".data", 0) + sections.get(".bss", 0),
            "ram_buffer_bytes": symbols["small_buf"] + symbols["large_buf"]}


def emulate():
    log = BUILD / "uart.log"
    log.unlink(missing_ok=True)
    (BUILD / "run.resc").write_text("""mach create
machine LoadPlatformDescription @/work/stm32/stm32f303re.repl
sysbus LoadELF @/work/build/firmware.elf
sysbus LoadBinary @/work/build/testdata.bin 0x90000000
cpu VectorTableOffset 0x08000000
usart2 CreateFileBackend @/work/build/uart.log true
emulation RunFor "00:00:01"
""")
    # Run until the firmware prints "done"
    shell = ('(cat build/run.resc; for i in $(seq 1 3000); do '
             'grep -qE "done|FAULT" build/uart.log 2>/dev/null && break; '
             'echo \'emulation RunFor "00:00:01"\'; sleep 0.2; done; echo quit) '
             '| /opt/renode/renode --console --disable-xwt --plain > build/renode.log 2>&1')
    docker("sh", "-c", shell, timeout=1800)
    text = log.read_text() if log.exists() else ""
    if "done" not in text:
        raise RuntimeError(f"firmware did not finish, see build/renode.log\n{text[-500:]}")
    rows = [[int(v) for v in m] for m in
            re.findall(r"pred (\d+) scores (\d+) (\d+) (\d+)", text)]
    return rows, int(re.search(r"stack (\d+)", text).group(1))


def main():
    host = json.loads((BUILD / "host_results.json").read_text())
    inputs = (BUILD / "test_inputs.bin").read_bytes()
    count = host["test_spectrograms"]
    (BUILD / "testdata.bin").write_bytes(struct.pack("<I", count) + inputs)

    sizes = build_firmware()
    rows, stack = emulate()
    assert len(rows) == count, f"got {len(rows)} of {count} predictions"
    predictions = [r[0] for r in rows]
    expected = host.pop("pytorch_int8_predictions")
    expected_scores = host.pop("pytorch_int8_scores")

    labels = np.array(host.pop("labels"))

    results = {
        **host,
        "emulated_matches_pytorch_int8": sum(a == b for a, b in zip(predictions, expected)),
        "emulated_scores_identical": sum(r[1:] == s for r, s in zip(rows, expected_scores)),
        "acc_emulated": float(np.mean(np.array(predictions) == labels)),
        **sizes,
        "ram_stack_bytes": stack,
        "ram_total_bytes": sizes["ram_static_bytes"] + stack,
        "flash_limit_bytes": FLASH_LIMIT,
        "ram_limit_bytes": RAM_LIMIT,
    }
    assert results["flash_bytes"] <= FLASH_LIMIT and results["ram_total_bytes"] <= RAM_LIMIT
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "layers"}, indent=2))
    assert results["emulated_scores_identical"] == count, "emulator differs from PyTorch"


if __name__ == "__main__":
    main()
