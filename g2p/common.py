"""Shared helpers: pinned sources, downloads, pinyin spelling, the JSONL format."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

MARK = "▁"  # CPP and CVTE-Poly put this before and after each labelled character

G2PM_COMMIT = "170526efad0a3ef9b55a9ad4579f73218f9be06c"
G2PW_COMMIT = "b9328ce8129c4717a70f16a2688542a0197541dd"
CVTE_COMMIT = "9fd7524e6a07e94107f681a8ba735f21df79be61"
AISHELL_REVISION = "f20d5db4a31fe779ef07bb1af4ea92da5c786622"

CPP = f"https://raw.githubusercontent.com/kakaobrain/g2pM/{G2PM_COMMIT}/data/"
CPP_CHARS = f"https://raw.githubusercontent.com/GitYCC/g2pW/{G2PW_COMMIT}/cpp_dataset/POLYPHONIC_CHARS.txt"
CVTE = f"https://raw.githubusercontent.com/NewZsh/polyphone/{CVTE_COMMIT}/data/"
AISHELL = f"https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/{AISHELL_REVISION}/"

ROOT = Path(__file__).resolve().parent.parent
MAX_CHARS = 126  # characters per model call: + [CLS] and [SEP] = 128 tokens


def log(*a):
    print(*a, flush=True)


def fetch(url, dest):
    """Download once; later calls reuse the file."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "own-g2p-model"})
        token = os.environ.get("HF_TOKEN")
        if token and "huggingface.co" in url:
            req.add_header("Authorization", f"Bearer {token}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def read_lines(path):
    return Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(py):
    """
    One spelling for every source: lower case, numbered tone, v for u-umlaut (lv4, nv3), u after
    j q x y (ju2, not jv2), er5 for the erhua suffix (CPP writes r5), 5 for the neutral tone.
    """
    if py is None:
        return None
    py = py.strip().lower().replace("u:", "v").replace("ü", "v")
    if not py:
        return None
    if not py[-1].isdigit():
        py += "5"
    if py[-1] == "0":
        py = py[:-1] + "5"
    if py[:1] in "jqxy":
        py = py[0] + py[1:].replace("v", "u")
    return "er5" if py == "r5" else py


def is_hanzi(c):
    return "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" or "\U00020000" <= c <= "\U0003134f"


def unmark(s):
    """'看▁重▁新' -> ('看重新', [1]). None if the marks do not enclose single characters."""
    out, at, inside, run = [], [], False, 0
    for ch in s:
        if ch == MARK:
            if inside and run != 1:
                return None
            inside, run = not inside, 0
            continue
        if inside:
            at.append(len(out))
            run += 1
        out.append(ch)
    if inside:
        return None
    return "".join(out), at


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path, limit=0):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def windows(text, labels):
    """Splits a long sentence into pieces of at most MAX_CHARS; each label goes to the piece where it sits most centrally."""
    if len(text) <= MAX_CHARS:
        return [(0, text, labels)]
    stride = MAX_CHARS * 3 // 4
    starts = list(range(0, len(text) - MAX_CHARS, stride)) + [len(text) - MAX_CHARS]
    pieces = {s: [] for s in starts}
    for i, p in labels:
        best = max(starts, key=lambda s: min(i - s, s + MAX_CHARS - 1 - i) if s <= i < s + MAX_CHARS else -1)
        pieces[best].append([i - best, p])
    return [(s, text[s:s + MAX_CHARS], pieces[s]) for s in starts if pieces[s]]
