"""uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json -v"""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
from PIL import Image
import screenshots_to_json as s2j
from screenshots_to_json import classify, ExifTags


class Classify(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_cases(self):
        img = Image.new("RGB", (64, 64), "white")
        img.save(self.d / "Screenshot 2026-01-01.jpg")
        img.save(self.d / "plain.png")
        img.save(self.d / "plain.jpg")
        cam = Image.Exif(); cam[ExifTags.Base.Make] = "Canon"
        img.save(self.d / "camera.png", exif=cam)
        ios = Image.Exif(); ios.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.UserComment] = b"Screenshot"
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
        e = Image.Exif(); e.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2015:10:07 21:48:03"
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
        self.assertEqual(got["screenshots"][0]["taken"], s2j.date.today().isoformat())  # no EXIF: file time
        self.assertEqual(got["screenshots"][0]["fields"], {"error": "HTTP 400: bad field"})
        self.assertEqual([Path(e["file"]).name for e in got["errors"]], ["broken.jpg"])
        self.assertEqual(got["photos_skipped"], 1)

    def test_clairic_without_env_exits_early(self):
        with mock.patch.dict("os.environ", {}, clear=True), \
             mock.patch.object(sys, "argv", ["x", ".", "--clairic"]), \
             self.assertRaises(SystemExit):
            s2j.main()

    def test_remote_without_env_exits_early(self):
        with mock.patch.dict("os.environ", {"SHOTSIFT_OCR_URL": "http://h:1"}, clear=True), \
             mock.patch.object(sys, "argv", ["x", ".", "--ocr", "remote"]), \
             self.assertRaises(SystemExit):
            s2j.main()

    def test_remote_ocr_request(self):
        p = Path(tempfile.mkdtemp()) / "shot.png"
        Image.new("RGB", (8, 8)).save(p)
        reply = mock.MagicMock()
        reply.__enter__.return_value = reply
        reply.read.return_value = json.dumps({"choices": [{"message": {"content": " Hello\n"}}]}).encode()
        env = {"SHOTSIFT_OCR_URL": "http://gpu:8001/", "SHOTSIFT_OCR_MODEL": "qwen3.6"}
        with mock.patch.dict("os.environ", env), \
             mock.patch.object(s2j.urllib.request, "urlopen", return_value=reply) as urlopen:
            self.assertEqual(s2j.ocr(p, "remote"), "Hello")
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://gpu:8001/v1/chat/completions")
        body = json.loads(req.data)
        self.assertEqual(body["model"], "qwen3.6")
        self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
        reply.read.return_value = json.dumps({"choices": [{"finish_reason": "length", "message": {"content": "Hel"}}]}).encode()
        with mock.patch.dict("os.environ", env), \
             mock.patch.object(s2j.urllib.request, "urlopen", return_value=reply), \
             self.assertRaisesRegex(RuntimeError, "cut off"):
            s2j.ocr(p, "remote")
        for said, want in [("There is no text in the image.", ""), ("No text was found.", ""), ("no visible text", ""),
                           ("No text was found. Retry?", "No text was found. Retry?")]:  # only a whole-answer placeholder
            reply.read.return_value = json.dumps({"choices": [{"message": {"content": said}}]}).encode()
            with mock.patch.dict("os.environ", env), mock.patch.object(s2j.urllib.request, "urlopen", return_value=reply):
                self.assertEqual(s2j.ocr(p, "remote"), want, said)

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
