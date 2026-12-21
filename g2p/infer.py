#!/usr/bin/env python3
"""
Reference runtime for a released pack: numpy + onnxruntime only, the same steps an Android app takes.

  pack/model.onnx (or model.int8.onnx)   input_ids, attention_mask (int64, [batch, length]) -> logits [batch, length, readings]
  pack/vocab.txt      one token per line; a character's id is its line number (lower-cased; else [UNK] = 1)
  pack/labels.txt     reading of each logit column
  pack/readings.json  {character: [readings]}: one reading -> answer without the model;
                      2+ -> argmax over the logit columns of those readings only

  python -m g2p.infer pack/ 我们还得再等一会儿
"""

import json
import sys
from pathlib import Path

import numpy as np

CLS, SEP, UNK = 2, 3, 1
MAX_CHARS = 126


class G2P:
    def __init__(self, folder, model="model.int8.onnx", threads=0):
        import onnxruntime as ort
        folder = Path(folder)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / model), so, providers=["CPUExecutionProvider"])
        self.vocab = {t: k for k, t in enumerate((folder / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n"))}
        self.labels = (folder / "labels.txt").read_text(encoding="utf-8").split()
        col = {p: k for k, p in enumerate(self.labels)}
        self.readings = json.loads((folder / "readings.json").read_text(encoding="utf-8"))
        self.columns = {c: np.array([col[p] for p in r]) for c, r in self.readings.items() if len(r) > 1}

    def logits(self, texts):
        n = max(len(t) for t in texts) + 2
        ids = np.zeros((len(texts), n), dtype=np.int64)
        att = np.zeros_like(ids)
        for b, t in enumerate(texts):
            ids[b, :len(t) + 2] = [CLS] + [self.vocab.get(c.lower(), UNK) for c in t] + [SEP]
            att[b, :len(t) + 2] = 1
        return self.session.run(["logits"], {"input_ids": ids, "attention_mask": att})[0]

    def readings_of(self, texts):
        """One list per text: the reading of each character (None for characters not in readings.json)."""
        return self._run(texts, lambda c, cols, z: self.labels[cols[int(np.argmax(z[cols]))]])

    def probabilities_of(self, texts):
        """One dict per text: {position of a polyphone: {reading: probability}} (softmax over its readings)."""
        def soft(c, cols, z):
            e = np.exp(z[cols] - z[cols].max())
            return dict(zip(self.readings[c], (e / e.sum()).tolist()))
        out = self._run(texts, soft)
        return [{i: p for i, p in enumerate(row) if isinstance(p, dict)} for row in out]

    def _run(self, texts, pick):
        pieces = []  # (text index, offset, piece)
        for k, t in enumerate(texts):
            for s in range(0, max(1, len(t)), MAX_CHARS):
                pieces.append((k, s, t[s:s + MAX_CHARS]))
        out = [[None] * len(t) for t in texts]
        order = sorted(range(len(pieces)), key=lambda j: len(pieces[j][2]))
        for i in range(0, len(order), 64):
            group = [pieces[j] for j in order[i:i + 64]]
            need = [g for g in group if any(c in self.columns for c in g[2])]
            lg = self.logits([g[2] for g in need]) if need else None
            row = {id(g): b for b, g in enumerate(need)}
            for g in group:
                k, s, piece = g
                for j, c in enumerate(piece):
                    r = self.readings.get(c)
                    if not r:
                        continue
                    if len(r) == 1:
                        out[k][s + j] = r[0]
                    else:
                        out[k][s + j] = pick(c, self.columns[c], lg[row[id(g)], j + 1])
        return out

    def __call__(self, text):
        return self.readings_of([text])[0]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    g = G2P(sys.argv[1])
    for text in sys.argv[2:]:
        print(" ".join(p or c for c, p in zip(text, g(text))))
