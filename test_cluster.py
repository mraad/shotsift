"""uv run --with 'sentence-transformers>=5' --with umap-learn --with scikit-learn --with pyarrow --with pillow --with ocrmac python -m unittest test_cluster -v

Synthetic data only; the embedding model is mocked, so no download is needed."""
import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from PIL import Image
import cluster


def library(d: Path) -> tuple[Path, np.ndarray]:
    """6 coffee screenshots (October and November) and 6 code screenshots (November), plus vectors that separate them."""
    shots, vecs = [], []
    for i in range(12):
        f = d / f"s{i}.png"
        Image.new("RGB", (40, 80), "brown" if i < 6 else "navy").save(f)
        month = (2026, 10) if i < 3 else (2026, 11)
        os.utime(f, (0, __import__("datetime").datetime(*month, 15).timestamp()))
        text = "" if i == 5 else ("Latte espresso coffee order" if i < 6 else "Python traceback code error")
        shots.append({"file": str(f), "detected_by": "filename", "text": text})
        v = np.zeros(8); v[0 if i < 6 else 1] = 1; v[2 + i % 3] = 0.1
        vecs.append(v / np.linalg.norm(v))
    src = d / "shots.json"
    src.write_text(json.dumps({"screenshots": shots}))
    return src, np.array(vecs, dtype=np.float32)


class Cluster(unittest.TestCase):
    def test_groups_by_text_names_months_and_outputs(self):
        d = Path(tempfile.mkdtemp())
        src, vecs = library(d)
        Path(json.loads(src.read_text())["screenshots"][1]["file"]).unlink()  # deleted photo: text stays, no thumbnail
        with mock.patch("search.text_vectors", return_value=vecs), \
             mock.patch("sentence_transformers.SentenceTransformer"), \
             mock.patch.object(sys, "argv", ["x", str(src), "--groups", "2"]):
            cluster.main()
        got = json.loads(src.with_suffix(".clusters.json").read_text())
        self.assertEqual(got["months"], ["2026-10", "2026-11"])
        self.assertEqual(got["no_text"], [5])  # left out: only the text counts
        coffee = next(g for g in got["groups"] if "coffee" in g["name"])
        code = next(g for g in got["groups"] if "python" in g["name"])
        self.assertEqual(coffee["screenshots"], [0, 1, 2, 3, 4])
        self.assertEqual(coffee["by_month"], {"2026-10": 2, "2026-11": 2})  # the deleted one has no stored date
        self.assertEqual(code["by_month"], {"2026-10": 0, "2026-11": 6})
        page = src.with_suffix(".map.html").read_text()
        self.assertEqual(page.count("<img"), 10)  # 11 with text, one photo deleted
        import pyarrow.parquet as pq
        t = pq.read_table(src.with_suffix(".atlas.parquet")).to_pylist()
        self.assertEqual(len(t), 11)
        self.assertLess(max(len(r["image"]["bytes"] or b"") for r in t), 20_000)  # thumbnails stay small

    def test_stored_date_counts_after_the_photo_is_deleted(self):
        d = Path(tempfile.mkdtemp())
        src, vecs = library(d)
        data = json.loads(src.read_text())
        data["screenshots"][1]["taken"] = "2026-10-15"
        Path(data["screenshots"][1]["file"]).unlink()
        src.write_text(json.dumps(data))
        with mock.patch("search.text_vectors", return_value=vecs), \
             mock.patch("sentence_transformers.SentenceTransformer"), \
             mock.patch.object(sys, "argv", ["x", str(src), "--groups", "2"]):
            cluster.main()
        coffee = next(g for g in json.loads(src.with_suffix(".clusters.json").read_text())["groups"] if "coffee" in g["name"])
        self.assertEqual(coffee["by_month"], {"2026-10": 3, "2026-11": 2})

    def test_stored_thumbnail_when_the_file_is_gone(self):
        d = Path(tempfile.mkdtemp())
        f = d / "x.png"; Image.new("RGB", (40, 80), "red").save(f)
        stored = cluster.thumbnail({"file": str(f)})
        assert stored is not None
        f.unlink()
        import base64
        self.assertEqual(cluster.thumbnail({"file": "", "thumb": base64.b64encode(stored).decode()}), stored)
        self.assertIsNone(cluster.thumbnail({"file": str(f)}))
        f.write_bytes(b"not an image")  # a file Pillow cannot read falls back to the stored thumbnail
        self.assertEqual(cluster.thumbnail({"file": str(f), "thumb": base64.b64encode(stored).decode()}), stored)

    def test_names_fall_back_when_no_word_is_left(self):
        self.assertEqual(cluster.names(["12 34", "56"], np.array([0, 1])), {0: "group 1", 1: "group 2"})


if __name__ == "__main__":
    unittest.main()
