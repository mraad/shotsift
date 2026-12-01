# shotsift

Find the screenshots in a macOS photo library, read their text locally, and review them in a terminal app.

- `screenshots_to_json.py`: detects screenshots from metadata (filename, iOS EXIF tag, lossless format
  without camera data), runs OCR on your Mac, and writes one JSON file. OCR engines: GLM-OCR via MLX
  (default, most accurate) or Apple Vision (`--ocr vision`, fast). Optional `--clairic` adds typed fields
  through [Cloudflare's Clairic](https://blog.cloudflare.com/clairic-extraction-model) extraction model;
  without it nothing leaves the machine.
- `review/`: Rust TUI (ratatui) to browse the results with image previews, and to move screenshots you
  no longer need to Photos' Recently Deleted.

```sh
./screenshots_to_json.py ~/Pictures --since 2026-09-01   # writes ./screenshots.json
cd review && cargo install --path . && ./launch.sh
```

Requires macOS (Apple Silicon for GLM-OCR), [uv](https://docs.astral.sh/uv/), Rust, and Ghostty for the
frosted-glass window. Not affiliated with Cloudflare; "Clairic" refers only to their API.

Tests: `uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json -v` and
`cd review && cargo test`.
