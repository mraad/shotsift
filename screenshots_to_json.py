#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10", "ocrmac>=1.0", "mlx-vlm>=0.8", "pyobjc-framework-Photos>=10"]
# ///
"""Scan a folder of photos, keep the screenshots, OCR them, write one JSON file.

    ./screenshots_to_json.py ~/Pictures -o screenshots.json
    ./screenshots_to_json.py ~/Pictures -o screenshots.json --clairic   # + typed fields via Cloudflare
    ./screenshots_to_json.py ~/Pictures -o screenshots.json --photos    # + screenshots kept only in iCloud

--photos asks Photos for every screenshot in the library, also those whose original is only in iCloud
("Optimize Mac Storage"). It downloads each original into a temporary file, reads it, keeps the text
and a small thumbnail, and deletes its temporary file. Photos itself keeps the downloaded originals in
the library until macOS needs the space (Optimize Mac Storage removes them again).

OCR runs locally on macOS: GLM-OCR via MLX by default (~5 s/image, most accurate; ~2 GB download on
first use), or --ocr vision for Apple Vision (~0.2 s/image, weaker on stylised text).
--ocr remote sends each screenshot to an OpenAI-compatible vision server you run (e.g. vLLM with
Qwen3.6-35B-A3B on a GPU box, the most accurate in docs section 7.1); it needs SHOTSIFT_OCR_URL
(e.g. http://gpu-host:8001) and SHOTSIFT_OCR_MODEL.
--clairic sends each screenshot to Cloudflare Workers AI (@cf/cloudflare/clairic);
it needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_AUTH_TOKEN. Without --clairic or --ocr remote nothing
leaves the machine.
"""
import argparse
import base64
import functools
import io
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

from ocrmac import ocrmac
from PIL import ExifTags, Image

# HEIC left out: iPhone camera photos, never screenshots (those are PNG); Pillow needs a plugin for it
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def taken(path: Path) -> date:
    """Capture date from EXIF; file mtime when missing (mtime is import time in Photos libraries)."""
    with Image.open(path) as im:
        raw = im.getexif().get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal)
    try:
        return datetime.strptime(str(raw)[:10], "%Y:%m:%d").date()
    except ValueError:
        return date.fromtimestamp(path.stat().st_mtime)


def classify(path: Path) -> tuple[bool, str]:
    """Return (is_screenshot, reason). Cheap metadata checks, strongest signal first."""
    name = path.name.lower()
    if "screenshot" in name or "screen shot" in name:
        return True, "filename"
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        comment = sub.get(ExifTags.Base.UserComment, b"")  # iOS writes "Screenshot" here
        if b"screenshot" in (comment if isinstance(comment, bytes) else comment.encode()).lower():
            return True, "exif-usercomment"
        if exif.get(ExifTags.Base.Make) or exif.get(ExifTags.Base.Model):
            return False, "camera-exif"
        # shortcut: lossless + no camera metadata ≈ screenshot; misses JPEG screenshots
        # re-saved by chat apps. Upgrade to an image classifier if that matters.
        if im.format in ("PNG", "WEBP"):
            return True, "lossless-no-camera"
    return False, "default-photo"


GLM_OCR_MODEL = "mlx-community/GLM-OCR-bf16"


@functools.cache
def glm():
    """Load GLM-OCR once per run; imported lazily so the default path never loads MLX."""
    from mlx_vlm.utils import load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(GLM_OCR_MODEL)
    return model, processor, apply_chat_template(processor, model.config, "Text Recognition:", num_images=1)


REMOTE_ENV = ("SHOTSIFT_OCR_URL", "SHOTSIFT_OCR_MODEL")
REMOTE_MAX_TOKENS = 8192  # long scrolling screenshots ran past 4096
REMOTE_PROMPT = ("Transcribe all text visible in this screenshot exactly as written, in reading order, "
                 "one line per line of text. Output only the text.")
# A model's whole answer for a screenshot without text, e.g. "There is no text in the image." or "No text was found."
NO_TEXT = re.compile(r"(there (is|are) |there's )?no (visible |readable |legible )?text( (was|is))?"
                     r"( (found|visible|detected|present))?( in (the|this) (image|screenshot))?\.?", re.I)


def remote_ocr(path: Path) -> str:
    """OCR on any OpenAI-compatible vision server (e.g. vLLM); prompt as tested in eval/ (docs 7.1)."""
    with Image.open(path) as im:
        mime = Image.MIME.get(im.format or "", "image/png")
    body = {"model": os.environ[REMOTE_ENV[1]], "temperature": 0, "max_tokens": REMOTE_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},  # Qwen3: answer directly; others ignore it
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"}},
                {"type": "text", "text": REMOTE_PROMPT}]}]}
    req = urllib.request.Request(os.environ[REMOTE_ENV[0]].rstrip("/") + "/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            choice = json.load(r)["choices"][0]
        text = choice["message"]["content"].strip()
        if choice.get("finish_reason") == "length":  # a cut-off prefix must not pass as the full text...
            lines = text.splitlines()[:-1]  # the last line may be cut mid-word
            run = next((i for i in range(len(lines) - 1, 0, -1) if lines[i - 1] != lines[i]), 0)
            if not lines or len(lines) - run <= len(lines) // 2:  # ...unless it ends looping on one line (a watermark)
                raise RuntimeError(f"OCR output cut off at max_tokens ({REMOTE_MAX_TOKENS})")
            text = "\n".join(lines[:run + 1])
        return "" if NO_TEXT.fullmatch(text) else text  # a placeholder sentence is not screenshot text
    except urllib.error.HTTPError as e:  # keep the server's explanation
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e


def ocr(path: Path, engine: str = "glm") -> str:
    if engine == "remote":
        return remote_ocr(path)
    if engine == "glm":
        from mlx_vlm.generate.dispatch import generate
        model, processor, prompt = glm()
        return generate(model, processor, prompt, image=[str(path)], max_tokens=4096,  # pyright: ignore[reportArgumentType]  # mlx-vlm stubs too narrow
                        temperature=0.0, verbose=False).text.strip()
    # Apple Vision: one line per text block in reading order
    return "\n".join(text for text, _conf, _box in ocrmac.OCR(str(path)).recognize())


CLAIRIC_ENV = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_AUTH_TOKEN")
CLAIRIC_FIELDS = {
    "app": {"type": "text", "instructions": "App or website shown in the screenshot"},
    "title": {"type": "text", "instructions": "Main heading or subject"},
    "urls": {"type": "list", "items": "text", "instructions": "URLs visible"},
    "dates": {"type": "list", "items": "date", "instructions": "Dates visible"},
    "amounts": {"type": "list", "items": "number", "instructions": "Money amounts visible"},
}


def clairic(path: Path, text: str) -> dict:
    """Typed extraction via Cloudflare Clairic. OCR text is the state so text answers are spans of it."""
    with Image.open(path) as im:
        mime = Image.MIME.get(im.format or "")
    if mime not in ("image/png", "image/jpeg", "image/webp") or path.stat().st_size > 4 * 2**20:
        return {"skipped": "clairic takes PNG/JPEG/WebP up to 4 MiB"}
    body = {
        "model": "clairic",
        "state": text,
        "images": [{"content_type": mime, "base64": base64.b64encode(path.read_bytes()).decode()}],
        "fields": CLAIRIC_FIELDS,
    }
    url = (f"https://api.cloudflare.com/client/v4/accounts/{os.environ[CLAIRIC_ENV[0]]}"
           "/ai/run/@cf/cloudflare/clairic")
    req = urllib.request.Request(url, json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {os.environ[CLAIRIC_ENV[1]]}",
        "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:  # keep Cloudflare's explanation, not just "HTTP Error 400"
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
    resp = resp.get("result", resp)  # docs don't say whether REST wraps it in {success, result}
    return {k: v.get("value") for k, v in resp.get("answers", {}).items()}


def thumbnail(path: Path) -> str:
    """~3 KB base64 JPEG: a reference after the photo is deleted or when the original is only in iCloud."""
    with Image.open(path) as im:
        im = im.convert("RGB"); im.thumbnail((160, 160)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
    return base64.b64encode(b.getvalue()).decode()


def photos_screenshots(since: date | None):
    """Yield (PhotoKit id, capture date, download) for each screenshot in Photos, oldest first.
    download() returns the original image bytes, from iCloud if they are not on this Mac."""
    import importlib
    from typing import Any
    Photos: Any = importlib.import_module("Photos")  # pyobjc, attributes made at runtime; macOS asks for access once
    opts = Photos.PHFetchOptions.alloc().init()
    opts.setPredicate_(Photos.NSPredicate.predicateWithFormat_("(mediaSubtypes & %d) != 0", Photos.PHAssetMediaSubtypePhotoScreenshot))
    opts.setSortDescriptors_([Photos.NSSortDescriptor.sortDescriptorWithKey_ascending_("creationDate", True)])
    opts.setIncludeHiddenAssets_(True)
    assets = Photos.PHAsset.fetchAssetsWithMediaType_options_(Photos.PHAssetMediaTypeImage, opts)
    req = Photos.PHImageRequestOptions.alloc().init()
    req.setNetworkAccessAllowed_(True); req.setSynchronous_(True)
    req.setVersion_(Photos.PHImageRequestOptionsVersionOriginal)
    req.setDeliveryMode_(Photos.PHImageRequestOptionsDeliveryModeHighQualityFormat)

    def download(asset) -> bytes:
        got: dict = {}
        Photos.PHImageManager.defaultManager().requestImageDataAndOrientationForAsset_options_resultHandler_(
            asset, req, lambda data, uti, orientation, info: got.update(data=data, info=info))
        if not got.get("data"):
            raise RuntimeError(f"Photos gave no image: {(got.get('info') or {}).get('PHImageErrorKey')}")
        data = bytes(got["data"])
        try:
            Image.open(io.BytesIO(data)).verify()
            return data
        except Exception:  # e.g. HEIC, which Pillow cannot read: ask Photos to render it (TIFF)
            img: dict = {}
            Photos.PHImageManager.defaultManager().requestImageForAsset_targetSize_contentMode_options_resultHandler_(
                asset, Photos.PHImageManagerMaximumSize, Photos.PHImageContentModeDefault, req,
                lambda image, info: img.update(image=image))
            if not img.get("image"):
                raise RuntimeError("Photos could not render the image")
            return bytes(img["image"].TIFFRepresentation())

    for k in range(assets.count()):
        a = assets.objectAtIndex_(k)
        d = a.creationDate() or a.modificationDate()  # both nullable in PhotoKit
        when = datetime.fromtimestamp(d.timeIntervalSince1970()).date() if d else None
        if since and (when is None or when < since):
            continue
        yield str(a.localIdentifier()), when, functools.partial(download, a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    # default output lives next to this script (the project folder), wherever it is run from
    ap.add_argument("-o", "--out", type=Path, default=Path(__file__).resolve().parent / "screenshots.json")
    ap.add_argument("--since", type=date.fromisoformat, help="only images taken on/after YYYY-MM-DD")
    ap.add_argument("--ocr", choices=["glm", "vision", "remote"], default="glm",
                    help="OCR engine (default: glm). remote needs SHOTSIFT_OCR_URL and SHOTSIFT_OCR_MODEL")
    ap.add_argument("--clairic", action="store_true", help="add typed fields via Cloudflare Clairic")
    ap.add_argument("--photos", action="store_true", help="take Photos library screenshots from Photos, also iCloud-only ones")
    args = ap.parse_args()
    if args.clairic and (missing := [v for v in CLAIRIC_ENV if not os.environ.get(v)]):
        ap.error(f"--clairic needs {', '.join(missing)}")
    if args.ocr == "remote" and (missing := [v for v in REMOTE_ENV if not os.environ.get(v)]):
        ap.error(f"--ocr remote needs {', '.join(missing)}")
    if not args.folder.is_dir():
        ap.error(f"not a folder: {args.folder}")

    results, errors, skipped, done = [], [], 0, False
    on_disk: dict[str, Path] = {}  # library originals by UUID, so --photos entries point at the file when it is here

    def finish(entry: dict, path: Path) -> None:
        if args.clairic:
            try:  # a Clairic failure must not throw away the OCR text
                entry["fields"] = clairic(path, entry["text"])
            except Exception as e:
                entry["fields"] = {"error": str(e)}
        results.append(entry)
        print(f"{entry['detected_by']:20} {entry['file'] or entry.get('photos_id')}", file=sys.stderr)

    try:
        for path in sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in EXTS):
            in_library = any(x.endswith(".photoslibrary") for x in path.parts)
            # inside an Apple Photos library only originals/ holds real files; the rest are thumbnails
            if in_library and "originals" not in path.parts:
                continue
            if in_library and args.photos:  # Photos lists these below, with the iCloud-only ones
                on_disk[path.stem] = path
                continue
            try:  # one bad file must not kill the batch
                if args.since and taken(path) < args.since:
                    continue
                is_shot, reason = classify(path)
                if not is_shot:
                    skipped += 1
                    continue
                # the date is stored because the file can be deleted later; cluster.py counts by month from it
                entry: dict = {"file": str(path), "detected_by": reason, "taken": taken(path).isoformat(), "text": ocr(path, args.ocr)}
            except Exception as e:
                errors.append({"file": str(path), "error": str(e)})
                print(f"{'error':20} {path}", file=sys.stderr)
                continue
            finish(entry, path)
        def from_photos(item) -> tuple[dict | None, str]:
            pid, when, download = item
            try:
                with tempfile.TemporaryDirectory() as tmp:  # the iCloud download is deleted after OCR
                    path = Path(tmp) / "original"
                    path.write_bytes(download())
                    local = on_disk.get(pid.split("/")[0])
                    entry = {"file": str(local or ""), "photos_id": pid, "detected_by": "photokit-screenshot",
                             "text": ocr(path, args.ocr), "thumb": thumbnail(path)}
                    if when:
                        entry["taken"] = when.isoformat()
                    if args.clairic:
                        try:  # a Clairic failure must not throw away the OCR text
                            entry["fields"] = clairic(path, entry["text"])
                        except Exception as e:
                            entry["fields"] = {"error": str(e)}
                    return entry, ""
            except Exception as e:
                return None, f"{pid}: {e}"

        # A remote server answers several requests at once; local engines run one at a time.
        with ThreadPoolExecutor(8 if args.ocr == "remote" else 1) as pool:
            def collect(shot: dict | None, err: str) -> None:
                if shot:
                    results.append(shot)
                    print(f"{shot['detected_by']:20} {shot['file'] or shot['photos_id']}", file=sys.stderr)
                else:
                    pid, _, msg = err.partition(": ")
                    errors.append({"file": pid, "error": msg})
                    print(f"{'error':20} {pid}", file=sys.stderr)
            jobs = [pool.submit(from_photos, item) for item in (photos_screenshots(args.since) if args.photos else ())]
            i = 0
            try:
                for i, job in enumerate(jobs):  # in order: oldest first
                    collect(*job.result())
            except BaseException:  # Ctrl-C: stop queued work, but keep every result that already finished
                pool.shutdown(cancel_futures=True)
                for job in jobs[i:]:
                    if job.done() and not job.cancelled():
                        collect(*job.result())
                raise
        done = True
    finally:  # Ctrl-C still saves what finished, but never over the last complete output
        out = args.out if done else args.out.with_suffix(".partial.json")
        out.write_text(json.dumps(
            {"ocr": args.ocr, "screenshots": results, "errors": errors, "photos_skipped": skipped},
            indent=2, ensure_ascii=False))
        print(f"{len(results)} screenshots, {len(errors)} errors, {skipped} photos skipped -> {out}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
