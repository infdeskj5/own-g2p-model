#!/usr/bin/env python3
"""
best.pt -> ONNX (fp32) and ONNX int8 (dynamic quantization), checks that both agree with PyTorch,
scores them on the test sets and writes the release pack.

  build/release/pack/       model.onnx, model.int8.onnx, vocab.txt, labels.txt, readings.json, manifest.json, README.md
  build/release/own-g2p-int8.zip, own-g2p-fp32.zip
  build/release/report.md   scores and most frequent errors
"""

import argparse
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .common import log, sha256
from .evaluate import markdown, score
from .infer import G2P
from .model import Vocab, from_config

PACK_README = """# own-g2p polyphone model

Input: `input_ids`, `attention_mask`, int64, shape [batch, length]. `input_ids` = [CLS]=2, then the id of
every character (its line number in vocab.txt, lower-cased; unknown -> [UNK]=1), then [SEP]=3. At most
126 characters per call: split longer text.

Output: `logits`, float32 [batch, length, readings]. For character k of the text use row k+1.

`readings.json` maps a character to its readings. One reading: use it. Two or more: take the reading of
`labels.txt` with the highest logit among those readings only. Not in the file: not a Chinese character
known to the table, leave it to the caller.

Readings use numbered tones (5 = neutral), `v` for u-umlaut. Citation tones: tone sandhi (3-3, 一, 不)
is left to the caller.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/release")
    ap.add_argument("--limit", type=int, default=0, help="test sentences per set (smoke test)")
    ap.add_argument("--strict", action="store_true", help="fail when int8 loses more than 0.3 points")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    pack = out / "pack"
    pack.mkdir(parents=True)

    config = json.loads((work / "config.json").read_text(encoding="utf-8"))
    model = from_config(config, attn_implementation="eager")
    model.load_state_dict(torch.load(work / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    history, finished = [], (work / "done").exists()
    if (work / "state.pt").exists():
        history = torch.load(work / "state.pt", map_location="cpu", weights_only=True)["history"]
    if not finished:
        log("WARNING: training did not reach its last step")

    for f in ("vocab.txt", "labels.txt", "readings.json"):
        shutil.copy(work / f, pack / f)
    vocab = Vocab.load(pack / "vocab.txt")
    example = torch.tensor([vocab.encode("我们还得再等一会儿")])
    onnx_path = pack / "model.onnx"
    torch.onnx.export(model, (example, torch.ones_like(example)), str(onnx_path), opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "length"}, "attention_mask": {0: "batch", 1: "length"},
                                    "logits": {0: "batch", 1: "length"}}, do_constant_folding=True, dynamo=False)

    # int8: per-channel weights; the output layer (the last MatMul, 778 readings) stays fp32, it is small.
    # reduce_range (7-bit weights): without it the u8s8 kernels of x86 CPUs without VNNI (AVX2, AVX-512 before
    # Cascade Lake) can saturate, and the per-channel model then gives wrong answers with full confidence on those
    # machines only (own-g2p-v4, mine run 51452033689: 银行 read xíng 2,749 times).
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    matmuls = [n.name for n in onnx.load(str(onnx_path)).graph.node if n.op_type in ("MatMul", "Gemm")]
    quantize_dynamic(str(onnx_path), str(pack / "model.int8.onnx"), weight_type=QuantType.QInt8, per_channel=True,
                     reduce_range=True, nodes_to_exclude=matmuls[-1:])
    log(f"int8: {len(matmuls) - 1} of {len(matmuls)} MatMul/Gemm quantized per channel (7-bit range), {matmuls[-1:]} kept fp32")
    cpu = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    log("CPU:", next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("model name")), "?"),
        "| VNNI:", "yes" if ("avx512_vnni" in cpu or "avx_vnni" in cpu) else "no")

    # PyTorch and ONNX must agree on a few sentences of different lengths.
    import onnxruntime as ort
    texts = ["他还得长大", "银行行长说重新调查", "这个问题我们得好好想一想，不能着急。" * 3]
    for name in ("model.onnx", "model.int8.onnx"):
        s = ort.InferenceSession(str(pack / name), providers=["CPUExecutionProvider"])
        for t in texts:
            ids = torch.tensor([vocab.encode(t)])
            with torch.inference_mode():
                ref = model(ids, torch.ones_like(ids)).numpy()
            got = s.run(["logits"], {"input_ids": ids.numpy(), "attention_mask": np.ones_like(ids.numpy())})[0]
            diff = float(np.abs(ref - got).max())
            log(f"{name} vs PyTorch, {len(t)} chars: max |diff| {diff:.4f}")
            if name == "model.onnx":
                assert diff < 1e-2, "fp32 ONNX differs from PyTorch"

    # int8 and fp32 must give the same readings almost everywhere (catches a broken quantization on this CPU).
    from .common import read_jsonl
    dev_texts = [r["text"] for r in read_jsonl(Path(a.data) / "dev.jsonl", 3000)]
    fp32 = G2P(pack, "model.onnx")
    ref, got = fp32.readings_of(dev_texts), G2P(pack, "model.int8.onnx").readings_of(dev_texts)
    pairs = [(x, y) for t, r, g in zip(dev_texts, ref, got) for c, x, y in zip(t, r, g) if c in fp32.columns]
    agree = sum(x == y for x, y in pairs) / max(1, len(pairs))
    log(f"int8 vs fp32 on {len(dev_texts)} dev sentences: {agree:.4%} of the readings agree")
    assert agree > 0.995, "int8 model disagrees with fp32: broken quantization"

    scores = {}
    for name in ("model.onnx", "model.int8.onnx"):
        g = G2P(pack, name, threads=os.cpu_count() or 2)
        scores[name] = score(g, a.data, a.limit)
        log(name, {t: {k: round(v["exact"], 2) for k, v in r["groups"].items()} for t, r in scores[name].items()})

    sizes = {f.name: f.stat().st_size for f in pack.iterdir()}
    manifest = {
        "model": "own-g2p polyphone tagger (mainland readings, simplified text)",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA"), "encoder": f"{config['encoder']}@{config['revision']}",
        "readings": config["n_labels"], "vocabulary": config["vocab_size"], "finished_training": finished,
        "dev_history": history,
        "scores": {n: {t: {k: round(v["exact"], 3) for k, v in r["groups"].items()} for t, r in s.items()} for n, s in scores.items()},
    }
    (pack / "README.md").write_text(PACK_README, encoding="utf-8")
    files = sorted(pack.iterdir())
    manifest["files"] = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    common = [p for p in files if not p.name.endswith(".onnx")] + [pack / "manifest.json"]
    for zip_name, model_file in (("own-g2p-int8.zip", "model.int8.onnx"), ("own-g2p-fp32.zip", "model.onnx")):
        with zipfile.ZipFile(out / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in common + [pack / model_file]:
                z.write(p, p.name)

    md = [f"# own-g2p: {config['encoder']}, {config['n_labels']} readings", "",
          f"- `own-g2p-int8.zip`: {(out / 'own-g2p-int8.zip').stat().st_size / 1e6:.1f} MB (model {sizes['model.int8.onnx'] / 1e6:.1f} MB)",
          f"- `own-g2p-fp32.zip`: {(out / 'own-g2p-fp32.zip').stat().st_size / 1e6:.1f} MB (model {sizes['model.onnx'] / 1e6:.1f} MB)",
          f"- training finished: {finished}; dev accuracy by step: " + ", ".join(f"{s}: {100 * v:.2f}%" for s, v in history[-12:]), ""]
    report = "\n".join(md) + "\n" + markdown(scores)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)

    if a.strict:
        e8 = scores["model.int8.onnx"].get("test_everyday", {}).get("groups", {}).get("all polyphones", {}).get("exact", 0)
        e32 = scores["model.onnx"].get("test_everyday", {}).get("groups", {}).get("all polyphones", {}).get("exact", 0)
        if e8 < e32 - 0.3:
            sys.exit(f"ERROR: int8 {e8:.2f}% is more than 0.3 points below fp32 {e32:.2f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
