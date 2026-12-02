"""uv run --with 'sentence-transformers>=5' --with umap-learn --with scikit-learn --with pyarrow --with pillow --with ocrmac python -m unittest test_cluster -v

Synthetic data only; the embedding models are mocked, so no download is needed."""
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
    def test_groups_names_months_and_outputs(self):
        d = Path(tempfile.mkdtemp())
        src, vecs = library(d)
        with mock.patch("search.text_vectors", return_value=vecs), \
             mock.patch.object(cluster, "image_vectors", return_value=vecs), \
             mock.patch("sentence_transformers.SentenceTransformer"), \
             mock.patch.object(sys, "argv", ["x", str(src), "--groups", "2"]):
            cluster.main()
        got = json.loads(src.with_suffix(".clusters.json").read_text())
        self.assertEqual(got["months"], ["2026-10", "2026-11"])
        by_name = {g["name"]: g for g in got["groups"]}
        coffee = next(g for n, g in by_name.items() if "coffee" in n)
        code = next(g for n, g in by_name.items() if "python" in n)
        self.assertEqual(coffee["screenshots"], [0, 1, 2, 3, 4, 5])  # the no-text one joins by its image vector
        self.assertEqual(coffee["by_month"], {"2026-10": 3, "2026-11": 3})
        self.assertEqual(code["by_month"], {"2026-10": 0, "2026-11": 6})
        self.assertIn("<img", src.with_suffix(".map.html").read_text())
        import pyarrow.parquet as pq
        t = pq.read_table(src.with_suffix(".atlas.parquet"))
        self.assertEqual(t.num_rows, 12)
        self.assertTrue(set(["text", "image", "x", "y", "group", "month"]) <= set(t.column_names))

    def test_names_for_groups_without_text(self):
        self.assertEqual(cluster.names(["", ""], np.array([0, 1])), {0: "(images, no text)", 1: "(images, no text)"})

    def test_image_vectors_cached_and_missing_file_is_zero(self):
        d = Path(tempfile.mkdtemp())
        src, _ = library(d)
        shots = json.loads(src.read_text())["screenshots"]
        shots[0]["file"] = str(d / "gone.png")
        st = mock.MagicMock()
        st.return_value.encode.side_effect = lambda files, **kw: np.ones((len(files), 4), dtype=np.float32)
        with mock.patch("sentence_transformers.SentenceTransformer", st):
            a = cluster.image_vectors(src, shots)
            b = cluster.image_vectors(src, shots)
        self.assertEqual(st.call_count, 1)  # second call read the cache
        self.assertFalse(a[0].any())
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
