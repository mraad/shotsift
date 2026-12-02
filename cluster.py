#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sentence-transformers[image]>=5", "opencv-python-headless", "umap-learn", "scikit-learn",
#                 "pyarrow", "pillow>=10", "ocrmac>=1.0"]
# ///
"""Show your interests: groups of similar screenshots, with names and counts by month (docs section 7.4).

    ./cluster.py lastyear.json              # about sqrt(n/2) groups
    ./cluster.py lastyear.json --groups 8

Each screenshot gets one vector from its text (the search model) and one from its image
(Mistral-Multimodal-Embed-1B), so screenshots without text are grouped too. It writes, next to the JSON:
    <name>.clusters.json   groups, names, counts by month, and the group of each screenshot
    <name>.map.html        similar screenshots near each other; open it in a browser
    <name>.atlas.parquet   the same for Embedding Atlas (docs 7.4)
All of them hold your screenshots or their text: keep them private, like the JSON.
"""
import argparse, base64, collections, hashlib, html, io, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image

IMAGE_MODEL = "mistralai/Mistral-Multimodal-Embed-1B"  # trust_remote_code: code examined 2026-12-02 (docs 7.3)
COLORS = ["#cba6f7", "#89dceb", "#a6e3a1", "#f9e2af", "#fab387", "#f38ba8", "#74c7ec", "#b4befe", "#94e2d5", "#eba0ac"]


def image_vectors(src: Path, shots: list[dict]) -> np.ndarray:
    """One normalized vector per image, cached next to the JSON. A missing file gets a zero vector."""
    files = [Path(s["file"]) for s in shots]
    key = hashlib.sha256(json.dumps([IMAGE_MODEL, [[str(f), f.stat().st_size if f.exists() else 0] for f in files]]).encode()).hexdigest()
    cache = src.with_suffix(".image-embeddings.npz")
    if cache.exists() and (z := np.load(cache))["key"] == key:
        return z["vecs"]
    from sentence_transformers import SentenceTransformer
    ok = [i for i, f in enumerate(files) if f.exists()]
    got = SentenceTransformer(IMAGE_MODEL, trust_remote_code=True).encode([str(files[i]) for i in ok], normalize_embeddings=True)
    vecs = np.zeros((len(files), got.shape[1]), dtype=np.float32)
    vecs[ok] = got
    np.savez(cache, key=key, vecs=vecs)
    print(f"embedded {len(ok)} images -> {cache}", file=sys.stderr)
    return vecs


def group(X: np.ndarray, k: int) -> np.ndarray:
    """Group label per row. HDBSCAN finds too few groups in some hundred screenshots, so a fixed k (docs 7.4)."""
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=min(k, len(X)), metric="cosine", linkage="average").fit_predict(X)


def names(texts: list[str], labels: np.ndarray) -> dict[int, str]:
    """Words that are frequent in one group and rare in the others (c-TF-IDF)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = sorted(set(labels.tolist()))
    docs = [" ".join(t for t, l in zip(texts, labels) if l == c) for c in ids]
    out = {c: "(images, no text)" for c in ids}
    if not any(d.strip() for d in docs):
        return out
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


def write_map(path: Path, shots: list[dict], xy: np.ndarray, labels: np.ndarray, label_names: dict[int, str], months: list[str]) -> None:
    lo, hi = xy.min(0), xy.max(0)
    cells = []
    for i, s in enumerate(shots):
        f = Path(s["file"])
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB"); im.thumbnail((70, 110)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
        x, y = (xy[i] - lo) / (hi - lo + 1e-9)
        tip = html.escape(f"#{i + 1} · {months[i]} · {label_names[labels[i]]}\n{s['text'][:300]}")
        cells.append(f'<img title="{tip}" src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" '
                     f'style="left:{x * 92:.1f}%;top:{y * 88:.1f}%;border-color:{COLORS[labels[i] % len(COLORS)]}">')
    legend = "".join(f'<li><b style="color:{COLORS[c % len(COLORS)]}">■</b> {html.escape(n)}</li>' for c, n in label_names.items())
    path.write_text(f"""<!doctype html><meta charset=utf-8><title>Screenshot interests (private)</title>
<style>body{{background:#11111b;color:#cdd6f4;font:14px system-ui;margin:16px}}li{{list-style:none}}
#map{{position:relative;height:80vh;border:1px solid #45475a;border-radius:12px}}
#map img{{position:absolute;border:3px solid;border-radius:6px}}#map img:hover{{transform:scale(2.5);z-index:9}}</style>
<h3>Similar screenshots are near each other. The color shows the group. Private: do not publish.</h3>
<ul>{legend}</ul><div id=map>{''.join(cells)}</div>""")


def write_atlas(path: Path, shots: list[dict], xy: np.ndarray, labels: np.ndarray, label_names: dict[int, str], months: list[str]) -> None:
    import pyarrow as pa, pyarrow.parquet as pq

    def jpeg(f: Path) -> bytes | None:
        if not f.exists():
            return None
        im = Image.open(f).convert("RGB"); im.thumbnail((384, 384)); b = io.BytesIO(); im.save(b, "JPEG", quality=80)
        return b.getvalue()
    pq.write_table(pa.table({
        "n": [i + 1 for i in range(len(shots))], "text": [s["text"] for s in shots], "month": months,
        "group": [label_names[l] for l in labels], "x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(),
        "image": [{"bytes": jpeg(Path(s["file"]))} for s in shots]}), path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", type=Path)
    ap.add_argument("--groups", type=int, help="number of groups (default: about sqrt(n/2))")
    a = ap.parse_args()
    shots = json.loads(a.json.read_text())["screenshots"]
    if len(shots) < 3:
        sys.exit("need at least 3 screenshots")
    k = a.groups or max(2, round(math.sqrt(len(shots) / 2)))
    from screenshots_to_json import taken
    from search import MODEL, text_vectors
    from sentence_transformers import SentenceTransformer
    from umap import UMAP  # pyright: ignore[reportPrivateImportUsage]
    X = np.hstack([text_vectors(a.json, shots, SentenceTransformer(MODEL)), image_vectors(a.json, shots)]) / math.sqrt(2)  # equal weight
    labels = group(X, k)
    label_names = names([s["text"] for s in shots], labels)
    months = [taken(Path(s["file"])).strftime("%Y-%m") if Path(s["file"]).exists() else "" for s in shots]
    xy = UMAP(n_neighbors=min(8, len(shots) - 1), min_dist=0.3, metric="cosine", random_state=0).fit_transform(X)
    all_months = sorted(set(months) - {""})
    groups = []
    for c in sorted(label_names, key=lambda c: -int((labels == c).sum())):
        per = collections.Counter(m for m, l in zip(months, labels) if l == c and m)
        groups.append({"name": label_names[c], "size": int((labels == c).sum()), "by_month": {m: per.get(m, 0) for m in all_months},
                       "screenshots": [i for i, l in enumerate(labels) if l == c]})
    out = a.json.with_suffix(".clusters.json")
    out.write_text(json.dumps({"months": all_months, "groups": groups}, indent=1, ensure_ascii=False))
    write_map(a.json.with_suffix(".map.html"), shots, xy, labels, label_names, months)
    write_atlas(a.json.with_suffix(".atlas.parquet"), shots, xy, labels, label_names, months)
    for g in groups:
        print(f"{g['size']:4}  {g['name'][:60]:60}  " + " ".join(str(g["by_month"][m]) for m in all_months))
    print(f"months: {' '.join(all_months)}\n-> {out}, {a.json.with_suffix('.map.html')}, {a.json.with_suffix('.atlas.parquet')}", file=sys.stderr)


if __name__ == "__main__":
    main()
