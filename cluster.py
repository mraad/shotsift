#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers>=5", "umap-learn", "scikit-learn", "pyarrow", "pillow>=10", "ocrmac>=1.0"]
# ///
"""Show your interests: groups of screenshots with similar text, with names and counts by month (docs 6.5).

    ./cluster.py lastyear.json              # about sqrt(n/2) groups
    ./cluster.py lastyear.json --groups 8

Only the OCR text counts, embedded with the search model; screenshots without text are left out.
A small thumbnail (about 3 KB) is kept in the map and the table, so you can still look back at a
screenshot after you delete the photo to free storage. It writes, next to the JSON:
    <name>.clusters.json   groups, names, counts by month, and the screenshots of each group
    <name>.map.html        screenshots with similar text near each other; open it in a browser
    <name>.atlas.parquet   the same for Embedding Atlas
All of them hold your screenshot text: keep them private, like the JSON.
"""
import argparse, base64, collections, html, io, json, math, sys
from pathlib import Path
import numpy as np

COLORS = ["#cba6f7", "#89dceb", "#a6e3a1", "#f9e2af", "#fab387", "#f38ba8", "#74c7ec", "#b4befe", "#94e2d5", "#eba0ac"]


def group(X: np.ndarray, k: int) -> np.ndarray:
    """Group label per row. Ward gives groups of even size; average linkage put 54 of 65 texts in one group (docs 7.4)."""
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=min(k, len(X)), linkage="ward").fit_predict(X)


def names(texts: list[str], labels: np.ndarray) -> dict[int, str]:
    """Words that are frequent in one group and rare in the others (c-TF-IDF)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = sorted(set(labels.tolist()))
    docs = [" ".join(t for t, l in zip(texts, labels) if l == c) for c in ids]
    out = {c: f"group {c + 1}" for c in ids}
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[^\W\d_]{3,}\b", max_df=0.6 if len(ids) > 2 else 1.0, sublinear_tf=True)
    try:
        m = vec.fit_transform(docs)
    except ValueError:  # no word is left after the filters
        return out
    terms = vec.get_feature_names_out()
    for k, c in enumerate(ids):
        row = m[k].toarray()[0]
        top = [str(terms[j]) for j in np.argsort(-row)[:5] if row[j] > 0]
        if top:
            out[c] = ", ".join(top)
    return out


def thumbnail(s: dict) -> bytes | None:
    """Small JPEG for looking back after the photo is deleted: from the file, else the scanner's stored one."""
    f = Path(s["file"])
    if not s["file"] or not f.exists():
        return base64.b64decode(s["thumb"]) if s.get("thumb") else None
    from PIL import Image
    try:
        with Image.open(f) as im:
            im = im.convert("RGB"); im.thumbnail((160, 160)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
        return b.getvalue()
    except Exception:  # e.g. a HEIC original Pillow cannot read
        return base64.b64decode(s["thumb"]) if s.get("thumb") else None


def write_map(path: Path, rows: list[dict]) -> None:
    """One card per screenshot at its map position: thumbnail (or its first text line), border color = group."""
    from search import title
    xy = np.array([[r["x"], r["y"]] for r in rows]); lo, hi = xy.min(0), xy.max(0)
    cards = []
    for r, (x, y) in zip(rows, (xy - lo) / (hi - lo + 1e-9)):
        tip = html.escape(f"#{r['n']} · {r['month']} · {r['group']}\n{r['text'][:400]}")
        body = (f'<img src="data:image/jpeg;base64,{base64.b64encode(r["image"]).decode()}">' if r["image"]
                else html.escape(title(r["text"])[:28]))
        cards.append(f'<div title="{tip}" style="left:{x * 92:.1f}%;top:{y * 88:.1f}%;border-color:{COLORS[r["label"] % len(COLORS)]}">{body}</div>')
    legend = "".join(f'<li><b style="color:{COLORS[c % len(COLORS)]}">■</b> {html.escape(n)}</li>'
                     for c, n in sorted({r["label"]: r["group"] for r in rows}.items()))
    path.write_text(f"""<!doctype html><meta charset=utf-8><title>Screenshot interests (private)</title>
<style>body{{background:#11111b;color:#cdd6f4;font:14px system-ui;margin:16px}}li{{list-style:none}}
#map{{position:relative;height:80vh;border:1px solid #45475a;border-radius:12px}}
#map div{{position:absolute;max-width:11em;padding:2px;font-size:11px;background:#1e1e2e;border:3px solid;border-radius:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
#map img{{display:block;max-width:56px;max-height:90px}}#map div:hover{{z-index:9;transform:scale(2.5)}}</style>
<h3>Screenshots with similar text are near each other. The color shows the group. Private: do not publish.</h3>
<ul>{legend}</ul><div id=map>{''.join(cards)}</div>""")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", type=Path)
    ap.add_argument("--groups", type=int, help="number of groups (default: about sqrt(n/2))")
    a = ap.parse_args()
    shots = json.loads(a.json.read_text())["screenshots"]
    keep = [i for i, s in enumerate(shots) if s["text"].strip()]
    if len(keep) < 3:
        sys.exit("need at least 3 screenshots with text")
    k = a.groups or max(2, round(math.sqrt(len(keep) / 2)))
    from screenshots_to_json import taken
    from search import MODEL, text_vectors
    from sentence_transformers import SentenceTransformer
    from umap import UMAP  # pyright: ignore[reportPrivateImportUsage]
    X = text_vectors(a.json, shots, SentenceTransformer(MODEL))[keep]
    texts = [shots[i]["text"] for i in keep]
    labels = group(X, k)
    label_names = names(texts, labels)
    def month(s: dict) -> str:  # stored date first: the photo may be deleted; older JSON files have no "taken"
        f = Path(s["file"])
        return s["taken"][:7] if s.get("taken") else taken(f).strftime("%Y-%m") if s["file"] and f.exists() else ""
    months = [month(shots[i]) for i in keep]
    xy = np.asarray(UMAP(n_neighbors=min(8, len(keep) - 1), min_dist=0.3, metric="cosine", random_state=0).fit_transform(X))
    rows = [{"n": i + 1, "text": t, "month": m, "label": int(l), "group": label_names[l], "x": float(p[0]), "y": float(p[1]),
             "image": thumbnail(shots[i])}
            for i, t, m, l, p in zip(keep, texts, months, labels, xy)]
    all_months = sorted(set(months) - {""})
    groups = []
    for c in sorted(label_names, key=lambda c: -int((labels == c).sum())):
        per = collections.Counter(r["month"] for r in rows if r["label"] == c and r["month"])
        groups.append({"name": label_names[c], "size": int((labels == c).sum()), "by_month": {m: per.get(m, 0) for m in all_months},
                       "screenshots": [r["n"] - 1 for r in rows if r["label"] == c]})
    out = a.json.with_suffix(".clusters.json")
    out.write_text(json.dumps({"months": all_months, "groups": groups,
                               "no_text": [i for i, s in enumerate(shots) if not s["text"].strip()]}, indent=1, ensure_ascii=False))
    write_map(a.json.with_suffix(".map.html"), rows)
    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([{**{c: r[c] for c in ("n", "text", "month", "group", "x", "y")}, "image": {"bytes": r["image"]}} for r in rows]),
                   a.json.with_suffix(".atlas.parquet"))
    for g in groups:
        print(f"{g['size']:4}  {g['name'][:60]:60}  " + " ".join(str(g["by_month"][m]) for m in all_months))
    print(f"months: {' '.join(all_months)}; {len(shots) - len(keep)} screenshots without text left out\n"
          f"-> {out}, {a.json.with_suffix('.map.html')}, {a.json.with_suffix('.atlas.parquet')}", file=sys.stderr)


if __name__ == "__main__":
    main()
