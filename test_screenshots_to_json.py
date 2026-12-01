"""uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json -v"""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
from PIL import Image
import screenshots_to_json as s2j
from screenshots_to_json import classify, EXIF_MAKE, EXIF_USER_COMMENT, ExifTags


class Classify(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_cases(self):
        img = Image.new("RGB", (64, 64), "white")
        img.save(self.d / "Screenshot 2026-01-01.jpg")
        img.save(self.d / "plain.png")
        img.save(self.d / "plain.jpg")
        cam = Image.Exif(); cam[EXIF_MAKE] = "Canon"
        img.save(self.d / "camera.png", exif=cam)
        ios = Image.Exif(); ios.get_ifd(ExifTags.IFD.Exif)[EXIF_USER_COMMENT] = b"Screenshot"
        img.save(self.d / "IMG_0001.jpg", exif=ios)
        got = {p.name: classify(p) for p in self.d.iterdir()}
        self.assertEqual(got["Screenshot 2026-01-01.jpg"], (True, "filename"))
        self.assertEqual(got["plain.png"], (True, "lossless-no-camera"))
        self.assertEqual(got["plain.jpg"], (False, "default-photo"))
        self.assertEqual(got["camera.png"], (False, "camera-exif"))
        self.assertEqual(got["IMG_0001.jpg"], (True, "exif-usercomment"))


class Taken(unittest.TestCase):
    def test_exif_date_wins_over_mtime(self):
        d = Path(tempfile.mkdtemp())
        e = Image.Exif(); e.get_ifd(ExifTags.IFD.Exif)[s2j.EXIF_DATETIME_ORIGINAL] = "2015:10:07 21:48:03"
        Image.new("RGB", (8, 8)).save(d / "old.jpg", exif=e)
        Image.new("RGB", (8, 8)).save(d / "noexif.png")
        self.assertEqual(s2j.taken(d / "old.jpg"), s2j.date(2015, 10, 7))
        self.assertEqual(s2j.taken(d / "noexif.png"), s2j.date.today())


class Main(unittest.TestCase):
    def test_library_filter_errors_and_clairic_failure(self):
        d = Path(tempfile.mkdtemp())
        for rel in ("X.photoslibrary/resources/thumb.png", "X.photoslibrary/originals/real.png", "photo.jpg"):
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(d / rel)
        (d / "broken.jpg").write_bytes(b"not an image")
        out = d / "out.json"
        env = {"CLOUDFLARE_ACCOUNT_ID": "a", "CLOUDFLARE_AUTH_TOKEN": "t"}
        with mock.patch.object(s2j, "ocr", return_value="hello"), \
             mock.patch.object(s2j, "clairic", side_effect=RuntimeError("HTTP 400: bad field")), \
             mock.patch.dict("os.environ", env), \
             mock.patch.object(sys, "argv", ["x", str(d), "-o", str(out), "--clairic"]):
            s2j.main()
        got = json.loads(out.read_text())
        self.assertEqual([Path(e["file"]).name for e in got["screenshots"]], ["real.png"])
        self.assertEqual(got["screenshots"][0]["text"], "hello")  # OCR kept despite Clairic error
        self.assertEqual(got["screenshots"][0]["fields"], {"error": "HTTP 400: bad field"})
        self.assertEqual([Path(e["file"]).name for e in got["errors"]], ["broken.jpg"])
        self.assertEqual(got["photos_skipped"], 1)

    def test_clairic_without_env_exits_early(self):
        with mock.patch.dict("os.environ", {}, clear=True), \
             mock.patch.object(sys, "argv", ["x", ".", "--clairic"]), \
             self.assertRaises(SystemExit):
            s2j.main()


    def test_interrupted_run_keeps_previous_output(self):
        d = Path(tempfile.mkdtemp())
        for n in ("a.png", "b.png"):
            Image.new("RGB", (8, 8)).save(d / n)
        out = d / "out.json"
        out.write_text("previous")
        with mock.patch.object(s2j, "ocr", side_effect=["text", KeyboardInterrupt]), \
             mock.patch.object(sys, "argv", ["x", str(d), "-o", str(out)]), \
             self.assertRaises(KeyboardInterrupt):
            s2j.main()
        self.assertEqual(out.read_text(), "previous")
        partial = json.loads((d / "out.partial.json").read_text())
        self.assertEqual([Path(e["file"]).name for e in partial["screenshots"]], ["a.png"])

    def test_missing_folder_exits_without_writing(self):
        out = Path(tempfile.mkdtemp()) / "out.json"
        with mock.patch.object(sys, "argv", ["x", "/no/such/folder", "-o", str(out)]), \
             self.assertRaises(SystemExit):
            s2j.main()
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
