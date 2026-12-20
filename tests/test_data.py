"""Fast checks of the data code (no downloads, no torch): python -m pytest tests"""
import re

from g2p.common import MAX_CHARS, canon, unmark, windows
from g2p.prepare import Corrections, sandhi_fix


def test_canon():
    assert canon("lu:4") == "lv4"
    assert canon("LÜ4") == "lv4"
    assert canon("jv2") == "ju2"
    assert canon("r5") == "er5"
    assert canon("de") == "de5"
    assert canon("ma0") == "ma5"


def test_unmark():
    assert unmark("看▁重▁新") == ("看重新", [1])
    assert unmark("▁重▁▁重▁的") == ("重重的", [0, 1])
    assert unmark("坏▁的") is None
    assert unmark("▁重新▁") is None


def test_windows():
    text = "中" * 300
    labels = [[0, "a"], [150, "b"], [299, "c"]]
    pieces = windows(text, labels)
    got = sorted(s + i for s, t, ls in pieces for i, _ in ls)
    assert got == [0, 150, 299]
    assert all(len(t) <= MAX_CHARS for _, t, _ in pieces)
    assert windows("短句", [[0, "x"]]) == [(0, "短句", [[0, "x"]])]


def test_sandhi():
    table = {"处": ["chu3", "chu4"], "拧": ["ning2", "ning3", "ning4"], "理": ["li3"]}
    assert sandhi_fix("处理", [[0, "chu2"], [1, "li3"]], table) == [[0, "chu3"], [1, "li3"]]
    assert sandhi_fix("拧理", [[0, "ning2"], [1, "li3"]], table) == [[1, "li3"]]


def test_patterns(tmp_path, monkeypatch):
    import g2p.prepare as P
    (tmp_path / "patterns.tsv").write_text("pattern\tnew\tonly\tnote\n提(供)\tgong1\t*\t\n(行)长\thang2\tcvte\t\n", encoding="utf-8")
    (tmp_path / "items_x.tsv").write_text("text\tindex\tchar\told\tnew\tnote\n我提供\t2\t供\tgong4\t?\t\n", encoding="utf-8")
    monkeypatch.setattr(P, "CORR", tmp_path)
    c = Corrections({"供": ["gong1", "gong4"], "行": ["hang2", "xing2"]})
    assert c.apply({"id": "cpp/1", "text": "他提供", "labels": [[2, "gong4"]]})["labels"] == [[2, "gong1"]]
    assert c.apply({"id": "cpp/2", "text": "我提供", "labels": [[2, "gong4"]]})["labels"] == []
    assert c.apply({"id": "cpp/3", "text": "行长", "labels": [[0, "xing2"]]})["labels"] == [[0, "xing2"]]
    assert c.apply({"id": "cvte/3", "text": "行长", "labels": [[0, "xing2"]]})["labels"] == [[0, "hang2"]]


def test_repo_corrections_parse():
    from g2p.prepare import CORR, tsv
    for f in CORR.glob("items*.tsv"):
        for row in tsv(f):
            assert row["text"][int(row["index"])] == row["char"], row
    for row in tsv(CORR / "patterns.tsv"):
        assert re.compile(row["pattern"]).groups == 1, row
    for row in tsv(CORR / "audit_decisions.tsv"):
        assert row["char"] in row["word"] and row["decision"] in ("fix", "keep"), row
