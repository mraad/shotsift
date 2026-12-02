#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers>=5"]
# ///
"""Search screenshot text by meaning, on this Mac (Qwen3-Embedding-0.6B, docs section 7.2).

    ./search.py lastyear.json "what did parking cost"      # top 5; # is the review app's list number
    ./search.py lastyear.json                              # only build the embeddings
    ./search.py lastyear.json --serve                      # for the review app: query lines in, JSON lines out

Embeddings are saved next to the JSON as <name>.embeddings.npz and rebuilt when the text changes.
They are derived from your screenshot text: keep them private, like the JSON.
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np

MODEL = "Qwen/Qwen3-Embedding-0.6B"
INSTRUCT = "Instruct: Given a search query, retrieve the screenshot text that answers it\nQuery: "


def title(text: str) -> str:
    """First line with a word in it, so a phone clock like '3:02' is skipped."""
    return next((l.strip() for l in text.splitlines() if re.search(r"[^\W\d_]{3}", l)), "(no text)")


def text_vectors(src: Path, shots: list[dict], m) -> np.ndarray:
    """One normalized vector per screenshot text, cached next to the JSON (also used by cluster.py)."""
    texts = [s["text"] or "(no text)" for s in shots]
    key = hashlib.sha256(json.dumps([MODEL, texts]).encode()).hexdigest()
    cache = src.with_suffix(".embeddings.npz")
    if cache.exists() and (z := np.load(cache))["key"] == key:
        return z["vecs"]
    vecs = m.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    np.savez(cache, key=key, vecs=vecs)
    print(f"embedded {len(texts)} screenshots -> {cache}", file=sys.stderr)
    return vecs


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    shots = json.loads(src.read_text())["screenshots"]
    texts = [s["text"] or "(no text)" for s in shots]
    from sentence_transformers import SentenceTransformer  # slow import: after argument checks
    m = SentenceTransformer(MODEL)
    vecs = text_vectors(src, shots, m)

    def hits(q: str, n: int) -> list[tuple[int, float]]:
        scores = vecs @ m.encode(INSTRUCT + q, normalize_embeddings=True)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores) if shots[i]["text"].strip()][:n]  # no-text never a result

    if sys.argv[2:3] == ["--serve"]:
        for line in sys.stdin:  # one query per line -> one JSON line [[index, score], ...]
            print(json.dumps(hits(line.strip(), 10)), flush=True)
        return
    for q in sys.argv[2:3]:
        for i, score in hits(q, 5):
            print(f"{score:.2f}  #{i + 1:<3} {title(texts[i])[:70]:70}  {Path(shots[i]['file']).name}")


if __name__ == "__main__":
    main()
