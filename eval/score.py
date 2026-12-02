"""Run from eval/. Word-bag precision/recall/F1 vs truth/ (order-insensitive, lowercase, NFKC, punctuation kept inside tokens stripped at edges)."""
import collections, re, sys, unicodedata
from pathlib import Path
def words(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return collections.Counter(w.strip(".,!?:;()\"'*·—→-") for w in s.split() if w.strip(".,!?:;()\"'*·—→-"))
def div(a, b): return a / b if b else 0.0  # all-empty output scores 0, not a crash
if __name__ == "__main__":  # embed_eval.py imports words()
  truths = sorted(Path("truth").glob("*.txt"))
  for d in sorted(Path("results").iterdir()):
      if missing := [t.name for t in truths if not (d / t.name).exists()]:
          print(f"{d.name:40} incomplete, skipped (missing {', '.join(missing)})"); continue
      tp = fp = fn = 0; per = []
      for t in truths:
          g, h = words(t.read_text()), words((d / t.name).read_text())
          a, b, c = sum((g & h).values()), sum((h - g).values()), sum((g - h).values())
          tp += a; fp += b; fn += c; per.append(f"{t.stem}={div(2*a, 2*a+b+c):.2f}")
      print(f"{d.name:40} P={div(tp, tp+fp):.3f} R={div(tp, tp+fn):.3f} F1={div(2*tp, 2*tp+fp+fn):.3f}  " + " ".join(per))
