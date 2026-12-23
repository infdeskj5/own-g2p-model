#!/usr/bin/env python3
"""
Averages the weights of several fine-tunings of the same model ("model soup") and scores each input and the
average on the whole dev set, so the choice is made on dev, not on the tests.

Each input is a weights file: a best.pt (a state dict) or a state.pt (its "model" entry is used). They must share
the architecture of --work/config.json. The average is written to --work/best.pt, ready for g2p/export.py.

  python -m g2p.soup a/state.pt b/best.pt b/state.pt [--work build/train] [--data build/data]
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from .common import log, read_jsonl
from .model import Labels, Vocab, encode_rows, from_config
from .train import accuracy


def load(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    return s["model"] if "model" in s and "optimizer" in s else s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--data", default="build/data")
    a = ap.parse_args()
    work = Path(a.work)
    config = json.loads((work / "config.json").read_text(encoding="utf-8"))
    labels = Labels.load(a.data)
    vocab = Vocab.load(work / "vocab.txt")
    dev = encode_rows(read_jsonl(Path(a.data) / "dev.jsonl"), vocab, labels)
    model = from_config(config)
    torch.set_num_threads(torch.get_num_threads())

    states = [load(p) for p in a.weights]
    scores = {}
    for p, s in zip(a.weights, states):
        model.load_state_dict(s)
        scores[p] = accuracy(model, dev, labels, "cpu")
        log(f"dev {scores[p]:.4%}  {p}")
    avg = {k: sum(s[k].float() for s in states) / len(states) if states[0][k].is_floating_point() else states[0][k]
           for k in states[0]}
    model.load_state_dict(avg)
    scores["average"] = accuracy(model, dev, labels, "cpu")
    log(f"dev {scores['average']:.4%}  average of {len(states)}")
    torch.save(avg, work / "best.pt")
    (work / "soup.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
