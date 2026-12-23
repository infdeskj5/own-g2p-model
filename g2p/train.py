#!/usr/bin/env python3
"""
Trains the polyphone model on build/data. Runs until --epochs or --minutes, whichever comes first, and
saves its state, so a later run (a later GitHub job) continues where it stopped.

  build/train/config.json   encoder, revision, label count, vocabulary size
  build/train/vocab.txt     single-character vocabulary (input of the model)
  build/train/state.pt      everything needed to resume
  build/train/best.pt       weights with the best dev accuracy so far
  build/train/done          written when the last step is reached

--init <folder of an earlier build/train> starts from that model's best.pt (fine-tuning, with a new
schedule) instead of from the encoder; its vocabulary and labels are kept. Ignored when state.pt exists.

Works on CPU (GitHub runners) and on a CUDA GPU (Kaggle, Colab) without changes.
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .common import log, read_jsonl
from .model import Labels, Vocab, build, collate, encode_rows, from_config

ENCODER = "hfl/rbt3"
REVISION = "0aa0527ff4170f29e1dfd3eb6ef60dc67e1bf75c"


def batches(samples, size, seed):
    """Shuffled batches of similar length; the same list for the same seed, so a resumed run continues it."""
    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        part = sorted(order[i:i + size * 50], key=lambda k: len(samples[k][0]))
        out += [part[j:j + size] for j in range(0, len(part), size)]
    rng.shuffle(out)
    return out


def accuracy(model, samples, labels, device, size=64):
    model.eval()
    right = total = 0
    ordered = sorted(samples, key=lambda s: len(s[0]))
    with torch.inference_mode():
        for i in range(0, len(ordered), size):
            ids, att, rows, cols, ys, masks = collate(ordered[i:i + size], labels)
            logits = model(ids.to(device), att.to(device))[rows, cols].float().cpu() + masks
            right += int((logits.argmax(-1) == ys).sum())
            total += len(ys)
    model.train()
    return right / max(1, total)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--minutes", type=float, default=320)
    ap.add_argument("--eval-every", type=int, default=3000, help="steps between dev evaluations")
    ap.add_argument("--dev-limit", type=int, default=0, help="dev sentences used to pick the checkpoint (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="first N training sentences only (smoke test)")
    ap.add_argument("--init", default="", help="build/train folder of a trained model to fine-tune")
    ap.add_argument("--init-from", choices=["best", "last"], default="best",
                    help="weights of --init to start from: best.pt or the last step in state.pt")
    a = ap.parse_args()
    started = time.time()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1313)
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)

    labels = Labels.load(a.data)
    train_rows = read_jsonl(Path(a.data) / "train.jsonl", a.limit)
    dev_rows = read_jsonl(Path(a.data) / "dev.jsonl")
    random.Random(3).shuffle(dev_rows)
    if a.limit:
        dev_rows = dev_rows[:min(a.dev_limit or len(dev_rows), max(200, a.limit // 10))]
    elif a.dev_limit:
        dev_rows = dev_rows[:a.dev_limit]

    state_path, best_path, cfg_path = work / "state.pt", work / "best.pt", work / "config.json"
    if state_path.exists():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab = Vocab.load(work / "vocab.txt")
        model = from_config(config)
    elif a.init:
        init = Path(a.init)
        for f in ("labels.txt", "readings.json"):
            assert (init / f).read_text(encoding="utf-8") == (Path(a.data) / f).read_text(encoding="utf-8"), \
                f"{f} of {init} differs from the data's: the heads would not match"
        config = json.loads((init / "config.json").read_text(encoding="utf-8"))
        config.update({"epochs": a.epochs, "batch": a.batch, "lr": a.lr, "head_lr": a.head_lr, "limit": a.limit,
                       "init": f"{init} ({a.init_from})"})
        model = from_config(config)
        if a.init_from == "last":
            model.load_state_dict(torch.load(init / "state.pt", map_location="cpu", weights_only=True)["model"])
        else:
            model.load_state_dict(torch.load(init / "best.pt", map_location="cpu", weights_only=True))
        vocab = Vocab.load(init / "vocab.txt")
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        vocab.save(work / "vocab.txt")
        for f in ("labels.txt", "readings.json"):
            shutil.copy(Path(a.data) / f, work / f)
        log(f"fine-tuning the {a.init_from} weights of {init}")
    else:
        seen = Counter(c for r in train_rows for c in r["text"])
        chars = {c for c, n in seen.items() if n >= 3} | labels.poly
        model, vocab, added = build(a.encoder, a.revision, len(labels.labels), chars)
        config = {"encoder": a.encoder, "revision": a.revision, "n_labels": len(labels.labels),
                  "vocab_size": len(vocab.tokens), "added_chars": added, "epochs": a.epochs, "batch": a.batch,
                  "lr": a.lr, "head_lr": a.head_lr, "limit": a.limit}
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        vocab.save(work / "vocab.txt")
        for f in ("labels.txt", "readings.json"):
            shutil.copy(Path(a.data) / f, work / f)
    model.to(device)

    samples = encode_rows(train_rows, vocab, labels)
    dev = encode_rows(dev_rows, vocab, labels)
    unk = sum(t == 1 for s in samples[:20000] for t in s[0]) / max(1, sum(len(s[0]) for s in samples[:20000]))
    log(f"{len(samples)} training pieces ({sum(len(s[1]) for s in samples)} labels), {len(dev)} dev pieces, "
        f"{len(labels.labels)} readings, vocabulary {len(vocab.tokens)} ({config['added_chars']} added), "
        f"[UNK] {unk:.3%} of tokens, device {device}, {torch.get_num_threads()} threads")

    groups = defaultdict(list)
    for name, p in model.named_parameters():
        enc = name.startswith("encoder.")
        decay = p.ndim > 1 and "LayerNorm" not in name
        groups[enc, decay].append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": a.lr if enc else a.head_lr, "weight_decay": 0.01 if dec else 0.0}
                             for (enc, dec), ps in groups.items()])
    per_epoch = math.ceil(len(samples) / a.batch)
    total = max(1, int(per_epoch * config["epochs"]))
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))

    step, best, history = 0, 0.0, []
    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=True)
        assert s["total"] == total, f"the saved state belongs to other settings ({s['total']} steps, now {total})"
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["schedule"])
        step, best, history = s["step"], s["best"], s["history"]
        log(f"resuming at step {step}/{total}, best dev {best:.4%}")

    def save():
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
                    "step": step, "total": total, "best": best, "history": history}, state_path)

    def evaluate():
        nonlocal best
        acc = accuracy(model, dev, labels, device)
        history.append([step, round(acc, 6)])
        if acc > best:
            best = acc
            torch.save(model.state_dict(), best_path)
        log(f"== step {step}/{total}: dev {acc:.4%}, best {best:.4%}")

    if a.init and step == 0 and not history:
        evaluate()  # the starting model on this dev: fine-tuning keeps it unless it does better
    model.train()
    run_loss, seen_n, t0 = 0.0, 0, time.time()
    while step < total:
        epoch_batches = batches(samples, a.batch, 1313 + step // per_epoch)
        for batch in epoch_batches[step % per_epoch:]:
            ids, att, rows, cols, ys, masks = collate([samples[k] for k in batch], labels)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(ids.to(device), att.to(device))
            logits = logits[rows.to(device), cols.to(device)].float() + masks.to(device)
            loss = torch.nn.functional.cross_entropy(logits, ys.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += loss.item()
            seen_n += len(batch)
            if step % 100 == 0:
                rate = seen_n / (time.time() - t0)
                log(f"step {step}/{total} loss {run_loss / 100:.4f}, {rate:.1f} pieces/s, "
                    f"about {(total - step) * a.batch / rate / 60:.0f} min left")
                run_loss, seen_n, t0 = 0.0, 0, time.time()
            if step % a.eval_every == 0 or step == total:
                evaluate()
                t0, seen_n, run_loss = time.time(), 0, 0.0
            if step >= total:
                break
            if time.time() - started > a.minutes * 60:
                evaluate()
                save()
                log(f"time is up at step {step}/{total}; run again to continue")
                return
    if not best_path.exists():
        evaluate()
    save()
    (work / "done").write_text(f"{step}\n", encoding="utf-8")
    log(f"done: best dev {best:.4%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
