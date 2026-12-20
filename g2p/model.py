"""
The model: a small Chinese BERT encoder and one linear layer that scores every reading for every
character, in a single pass over the sentence (g2pW runs once per polyphone). The scores of readings
the character cannot have are masked out, so the model only ever chooses among the dictionary's readings.

Tokens are single characters, looked up in vocab.txt (lower-cased; unknown -> [UNK]), so position k of
the output is character k-1 of the text ([CLS] comes first). The app needs nothing but vocab.txt to
build the input: no WordPiece.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .common import MAX_CHARS, windows  # noqa: F401

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
PAD, UNK, CLS, SEP = 0, 1, 2, 3


class Vocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: k for k, t in enumerate(self.tokens)}

    @classmethod
    def load(cls, path):
        return cls(Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n"))

    def save(self, path):
        Path(path).write_text("\n".join(self.tokens) + "\n", encoding="utf-8", newline="\n")

    def encode(self, text):
        return [CLS] + [self.index.get(c.lower(), UNK) for c in text] + [SEP]


class Labels:
    """The reading list and, per character, which readings it may take."""

    def __init__(self, labels, readings):
        self.labels = labels
        self.id = {p: k for k, p in enumerate(labels)}
        self.readings = readings
        self.poly = {c for c, r in readings.items() if len(r) > 1}
        self._masks = {}

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        labels = (folder / "labels.txt").read_text(encoding="utf-8").split()
        return cls(labels, json.loads((folder / "readings.json").read_text(encoding="utf-8")))

    def mask(self, char):
        m = self._masks.get(char)
        if m is None:
            m = np.full(len(self.labels), -1e4, dtype=np.float32)
            for p in self.readings.get(char, []):
                if p in self.id:
                    m[self.id[p]] = 0
            self._masks[char] = m
        return m


def encode_rows(rows, vocab, labels):
    """[(token ids, [(token position, label id)])] for training rows (labels outside the list are skipped)."""
    out = []
    for r in rows:
        for _, text, ls in windows(r["text"], r["labels"]):
            ys = [(i + 1, labels.id[p]) for i, p in ls if p in labels.id]
            if ys:
                out.append((np.array(vocab.encode(text), dtype=np.int32), ys, text))
    return out


def collate(samples, labels):
    n = max(len(s[0]) for s in samples)
    ids = np.zeros((len(samples), n), dtype=np.int64)
    att = np.zeros_like(ids)
    rows, cols, ys, masks = [], [], [], []
    for b, (tok, lab, text) in enumerate(samples):
        ids[b, :len(tok)] = tok
        att[b, :len(tok)] = 1
        for pos, y in lab:
            rows.append(b)
            cols.append(pos)
            ys.append(y)
            masks.append(labels.mask(text[pos - 1]))
    return (torch.from_numpy(ids), torch.from_numpy(att), torch.tensor(rows), torch.tensor(cols),
            torch.tensor(ys), torch.from_numpy(np.stack(masks)))


class Tagger(torch.nn.Module):
    def __init__(self, encoder, n_labels, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(encoder.config.hidden_size, n_labels)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.dropout(h))


def build(encoder_name, revision, n_labels, chars):
    """
    The pretrained encoder with its vocabulary cut to single characters (WordPiece '##' pieces and
    multi-character tokens are never used here), plus any character of `chars` it lacks, whose
    embedding starts as the mean of the others.
    """
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder_name, revision=revision)
    enc = AutoModel.from_pretrained(encoder_name, revision=revision, add_pooling_layer=False)
    old = tok.get_vocab()
    keep = [t for t in SPECIAL if t in old]
    assert keep == SPECIAL, "the encoder's vocabulary lacks a special token"
    keep += sorted((t for t in old if len(t) == 1 and t not in SPECIAL), key=old.get)
    have = set(keep)
    extra = sorted(c for c in chars if c not in have and c.lower() == c)
    emb = enc.get_input_embeddings().weight.data
    new = torch.cat([emb[[old[t] for t in keep]], emb.mean(0, keepdim=True).repeat(len(extra), 1)])
    layer = torch.nn.Embedding(new.shape[0], new.shape[1], padding_idx=PAD)
    layer.weight.data.copy_(new)
    enc.set_input_embeddings(layer)
    enc.config.vocab_size = new.shape[0]
    return Tagger(enc, n_labels), Vocab(keep + extra), len(extra)


def from_config(config, **kw):
    """An untrained model with the shapes in config (for loading a checkpoint)."""
    from transformers import AutoConfig, AutoModel
    c = AutoConfig.from_pretrained(config["encoder"], revision=config["revision"])
    c.vocab_size = config["vocab_size"]
    enc = AutoModel.from_config(c, add_pooling_layer=False, **kw)
    return Tagger(enc, config["n_labels"])
