"""Capture a CPU mtmd fixture from the pinned llama.cpp build.

Usage: python capture.py <reference-exe> <text.gguf> <mmproj.gguf> <output.json>
Place the pinned llama.cpp DLL directory on PATH before running on Windows.
"""
import base64
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile


def rgb(seed):
    # Same unsigned arithmetic as ReferenceSyntheticImage in the vision tests.
    w = h = 256
    out = bytearray()
    for y in range(h):
        for x in range(w):
            dx, dy = abs(x - w // 3), abs(y - 2 * h // 5)
            ring = ((dx * dx + dy * dy) // (w // 16 + 1)) & 63
            for c in range(3):
                k = ((x * 73856093) ^ (y * 19349663) ^
                     (seed * 83492791 + c * 2654435761)) & 0xffffffff
                k ^= k >> 13
                k = (k * 0x5bd1e995) & 0xffffffff
                k ^= k >> 15
                base = x * (c + 1) * 160 // w + y * (3 - c) * 120 // h
                block = ((x // 24 + y // 24 + c) & 1) * 40
                out.append((base + ring + block + (k >> 27)) & 255)
    return out


def main():
    if len(sys.argv) not in (5, 6) or (len(sys.argv) == 6 and sys.argv[5] != "--identical"):
        sys.exit(__doc__)
    exe, model, projector, dest = sys.argv[1:5]
    identical = len(sys.argv) == 6
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        first, second, output = root / "first.rgb", root / "second.rgb", root / "pair.f32"
        first.write_bytes(rgb(1))
        second.write_bytes(rgb(1 if identical else 2))
        subprocess.run([exe, model, projector, str(first), str(second), str(output)], check=True)
        values = [v[0] for v in struct.iter_unpack("<f", output.read_bytes())]
    rows, width, sample_rows = 64, 2048, [0, 15, 31, 63]
    if len(values) != rows * width or not all(map(math.isfinite, values)):
        raise ValueError("Invalid reference output")
    samples = b"".join(struct.pack("<e", v) for row in sample_rows
                       for v in values[row * width:(row + 1) * width])
    fixture = dict(reference="pinned llama.cpp mtmd CPU, merged RGB24 frames, seeds " + ("1 and 1" if identical else "1 and 2"),
                   rows=rows, width=width, sample_rows=sample_rows,
                   sample_f16=base64.b64encode(samples).decode("ascii"),
                   mean=sum(values) / len(values),
                   rms=math.sqrt(sum(v * v for v in values) / len(values)))
    pathlib.Path(dest).write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
