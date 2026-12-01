#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10", "ocrmac>=1.0", "mlx-vlm>=0.8"]
# ///
"""Scan a folder of photos, keep the screenshots, OCR them, write one JSON file.

    ./screenshots_to_json.py ~/Pictures -o screenshots.json
    ./screenshots_to_json.py ~/Pictures -o screenshots.json --clairic   # + typed fields via Cloudflare

OCR runs locally on macOS: GLM-OCR via MLX by default (~5 s/image, most accurate; ~2 GB download on
first use), or --ocr vision for Apple Vision (~0.2 s/image, weaker on stylised text).
--clairic sends each screenshot to Cloudflare Workers AI (@cf/cloudflare/clairic);
it needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_AUTH_TOKEN. Without it nothing leaves the machine.
"""
import argparse
import base64
import functools
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

from ocrmac import ocrmac
from PIL import ExifTags, Image

# HEIC left out: iPhone camera photos, never screenshots (those are PNG); Pillow needs a plugin for it
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
EXIF_MAKE, EXIF_MODEL = 0x010F, 0x0110
EXIF_USER_COMMENT = 0x9286  # iOS writes "Screenshot" here
EXIF_DATETIME_ORIGINAL = 0x9003


def taken(path: Path) -> date:
    """Capture date from EXIF; file mtime when missing (mtime is import time in Photos libraries)."""
    with Image.open(path) as im:
        raw = im.getexif().get_ifd(ExifTags.IFD.Exif).get(EXIF_DATETIME_ORIGINAL)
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
        comment = sub.get(EXIF_USER_COMMENT, b"")
        if b"screenshot" in (comment if isinstance(comment, bytes) else comment.encode()).lower():
            return True, "exif-usercomment"
        if exif.get(EXIF_MAKE) or exif.get(EXIF_MODEL):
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


def ocr(path: Path, engine: str = "glm") -> str:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    # default output lives next to this script (the project folder), wherever it is run from
    ap.add_argument("-o", "--out", type=Path, default=Path(__file__).resolve().parent / "screenshots.json")
    ap.add_argument("--since", type=date.fromisoformat, help="only images taken on/after YYYY-MM-DD")
    ap.add_argument("--ocr", choices=["glm", "vision"], default="glm", help="OCR engine (default: glm)")
    ap.add_argument("--clairic", action="store_true", help="add typed fields via Cloudflare Clairic")
    args = ap.parse_args()
    if args.clairic and (missing := [v for v in CLAIRIC_ENV if not os.environ.get(v)]):
        ap.error(f"--clairic needs {', '.join(missing)}")
    if not args.folder.is_dir():
        ap.error(f"not a folder: {args.folder}")

    results, errors, skipped, done = [], [], 0, False
    try:
        for path in sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in EXTS):
            # inside an Apple Photos library only originals/ holds real files; the rest are thumbnails
            if any(x.endswith(".photoslibrary") for x in path.parts) and "originals" not in path.parts:
                continue
            try:  # one bad file must not kill the batch
                if args.since and taken(path) < args.since:
                    continue
                is_shot, reason = classify(path)
                if not is_shot:
                    skipped += 1
                    continue
                entry: dict = {"file": str(path), "detected_by": reason, "text": ocr(path, args.ocr)}
            except Exception as e:
                errors.append({"file": str(path), "error": str(e)})
                print(f"{'error':20} {path}", file=sys.stderr)
                continue
            if args.clairic:
                try:  # a Clairic failure must not throw away the OCR text
                    entry["fields"] = clairic(path, entry["text"])
                except Exception as e:
                    entry["fields"] = {"error": str(e)}
            results.append(entry)
            print(f"{reason:20} {path}", file=sys.stderr)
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
