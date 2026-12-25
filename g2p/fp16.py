#!/usr/bin/env python3
"""
model.onnx (fp32) -> model.fp16.onnx: every float32 weight of 1,024 values or more is stored as
float16 and turned back into float32 by a Cast node in front of the graph. The file is half the size;
ONNX Runtime folds the Casts when it loads the model, so it computes in float32 on every CPU (true
float16 arithmetic is missing or slow on most of them). The only change is the rounding of the weights.

Checks the new model against fp32 on the dev polyphones (it must agree on at least 99.9%), then writes
own-g2p-fp16.zip with the pack's other files.

  python -m g2p.fp16 build/pack [--data build/data] [--out build/fp16]
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import log, read_jsonl
from .infer import G2P

PACK_FILES = ("vocab.txt", "labels.txt", "readings.json", "manifest.json", "README.md")


def to_fp16(src, dst, min_size=1024):
    m = onnx.load(str(src))
    g = m.graph
    casts, kept, n16 = [], [], 0
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type != TensorProto.FLOAT or arr.size < min_size:
            kept.append(init)
            continue
        if np.abs(arr).max() > 65000:
            sys.exit(f"{init.name}: values beyond float16's range")
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        kept.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        n16 += arr.size
    del g.initializer[:]
    g.initializer.extend(kept)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    log(f"{len(casts)} weights ({n16:,} values) stored as float16: {Path(src).stat().st_size / 1e6:.1f} MB -> {Path(dst).stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="folder with model.onnx and the pack files")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/fp16")
    a = ap.parse_args()
    pack, out = Path(a.pack), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    to_fp16(pack / "model.onnx", pack / "model.fp16.onnx")

    texts = [r["text"] for r in read_jsonl(Path(a.data) / "dev.jsonl")]
    fp32, fp16 = G2P(pack, "model.onnx"), G2P(pack, "model.fp16.onnx")
    ref, got = fp32.readings_of(texts), fp16.readings_of(texts)
    pairs = [(x, y) for t, r, g in zip(texts, ref, got) for c, x, y in zip(t, r, g) if c in fp32.columns]
    agree = sum(x == y for x, y in pairs) / max(1, len(pairs))
    log(f"fp16 vs fp32 on {len(texts)} dev sentences: {agree:.4%} of {len(pairs)} polyphone readings agree")
    assert agree >= 0.999, "fp16 model disagrees with fp32"

    with zipfile.ZipFile(out / "own-g2p-fp16.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pack / "model.fp16.onnx", "model.fp16.onnx")
        for f in PACK_FILES:
            if (pack / f).exists():
                z.write(pack / f, f)
    (out / "check.json").write_text(json.dumps({"dev_sentences": len(texts), "polyphones": len(pairs), "agreement": agree,
                                                "model_bytes": (pack / "model.fp16.onnx").stat().st_size,
                                                "zip_bytes": (out / "own-g2p-fp16.zip").stat().st_size}, indent=1), encoding="utf-8")
    log(f"own-g2p-fp16.zip: {(out / 'own-g2p-fp16.zip').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
