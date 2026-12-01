"""Run from eval/. Word-bag precision/recall/F1 vs truth/ (order-insensitive, lowercase, NFKC, punctuation kept inside tokens stripped at edges)."""
import collections, re, sys, unicodedata
from pathlib import Path
def words(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return collections.Counter(w.strip(".,!?:;()\"'*·—→-") for w in s.split() if w.strip(".,!?:;()\"'*·—→-"))
for d in sorted(Path("results").iterdir()):
    tp = fp = fn = 0; per = []
    for t in sorted(Path("truth").glob("*.txt")):
        g, h = words(t.read_text()), words((d / t.name).read_text())
        a, b, c = sum((g & h).values()), sum((h - g).values()), sum((g - h).values())
        tp += a; fp += b; fn += c; per.append(f"{t.stem}={2*a/(2*a+b+c):.2f}")
    print(f"{d.name:40} P={tp/(tp+fp):.3f} R={tp/(tp+fn):.3f} F1={2*tp/(2*tp+fp+fn):.3f}  " + " ".join(per))
