"""Compares C with PyTorch, layer by layer."""
import json
import subprocess
import sys

import pt_model
import numpy as np
import torch

HERE = pt_model.HERE
BUILD = HERE / "build"


def build():
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / "host"
    subprocess.run(["cc", "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-I", str(HERE), str(HERE / "nn.c"), str(HERE / "cnn.c"),
                    str(HERE / "host_main.c"), "-o", str(exe), "-lm"], check=True)
    return exe


def main():
    fp32, q, data = pt_model.load()
    X, y = data["X_test"], data["y_test"]
    reference = [pt_model.layer_outputs(q, x) for x in X]
    with torch.no_grad():
        batch = torch.from_numpy(X).unsqueeze(1)
        fp32_pred = fp32(batch).argmax(1).numpy()
        int8_pred = q(batch).argmax(1).numpy()

    exe = build()
    (BUILD / "test_inputs.bin").write_bytes(X.astype("<f4").tobytes())
    subprocess.run([str(exe), str(BUILD / "test_inputs.bin"), str(BUILD / "host_outputs.bin")],
                   check=True)
    raw = np.frombuffer((BUILD / "host_outputs.bin").read_bytes(), dtype=np.uint8)

    sizes = [len(o) for o in reference[0]]
    assert len(raw) == len(X) * (sum(sizes) + 1), "unexpected output size from C"
    mismatched = np.zeros(len(sizes), dtype=int)
    max_diff = np.zeros(len(sizes), dtype=int)
    host_pred = []
    pos = 0
    for outputs in reference:
        for i, expected in enumerate(outputs):
            got = raw[pos:pos + sizes[i]]
            diff = np.abs(got.astype(int) - expected.astype(int))
            mismatched[i] += int((diff != 0).sum())
            max_diff[i] = max(max_diff[i], int(diff.max()))
            pos += sizes[i]
        host_pred.append(int(raw[pos]))
        pos += 1
    host_pred = np.array(host_pred)

    print(f"{'layer':12} {'values compared':>16} {'mismatched':>11} {'max diff':>9}")
    for name, size, bad, diff in zip(pt_model.LAYER_NAMES, sizes, mismatched, max_diff):
        print(f"{name:12} {size * len(X):16,} {bad:11} {diff:9}")
    same = int((host_pred == int8_pred).sum())
    print(f"predicted class: C matches PyTorch INT8 on {same}/{len(X)}")
    print(f"test accuracy: PyTorch FP32 {np.mean(fp32_pred == y):.4f}, "
          f"PyTorch INT8 {np.mean(int8_pred == y):.4f}, C {np.mean(host_pred == y):.4f}")

    summary = {
        "test_spectrograms": len(X),
        "labels": y.tolist(),
        "layers": [{"name": n, "values": s * len(X), "mismatched": int(b), "max_diff": int(d)}
                   for n, s, b, d in zip(pt_model.LAYER_NAMES, sizes, mismatched, max_diff)],
        "host_matches_pytorch_int8": same,
        "acc_pytorch_fp32": float(np.mean(fp32_pred == y)),
        "acc_pytorch_int8": float(np.mean(int8_pred == y)),
        "acc_c_host": float(np.mean(host_pred == y)),
        "pytorch_int8_predictions": int8_pred.tolist(),
        "pytorch_int8_scores": [r[-1].tolist() for r in reference],
    }
    (BUILD / "host_results.json").write_text(json.dumps(summary))
    sys.exit(0 if mismatched.sum() == 0 and same == len(X) else 1)


if __name__ == "__main__":
    main()
