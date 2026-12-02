# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Two macOS-only programs joined by one JSON file:

- `screenshots_to_json.py`: a `uv run --script` scanner. It detects screenshots in a photo folder from metadata, runs OCR on the Mac, optionally calls Cloudflare Clairic, and writes the JSON.
- `review/`: a Rust TUI, binary `shotsift` (ratatui + ratatui-image), that browses the JSON. It can move photos to Photos' Recently Deleted through PhotoKit.

User-facing docs: `docs/index.html`, written in STE100 style. Update it when flags, keys, JSON fields or behaviour change.

## Commands

```sh
# Scanner (uv installs deps from the script header; first GLM run downloads ~2 GB)
./screenshots_to_json.py ~/Pictures --since 2026-09-01            # GLM-OCR, writes ./screenshots.json
./screenshots_to_json.py ~/Pictures --ocr vision -o out.json     # Apple Vision, ~25x faster
SHOTSIFT_OCR_URL=http://HOST:8001 SHOTSIFT_OCR_MODEL=qwen3.6 ./screenshots_to_json.py ~/Pictures --ocr remote  # vLLM server, most accurate (docs 7.1)

# Python tests / one test / types (pyright needs mlx-vlm installed to resolve imports)
uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json -v
uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json.Main.test_interrupted_run_keeps_previous_output
uv run --with pillow --with ocrmac --with mlx-vlm --with pyright pyright screenshots_to_json.py

# OCR model comparison (run inside eval/; docs 7.1, process in 7.3). Synthetic images only, never personal screenshots;
# invented names only in eval/pages (the repo is public).
python3 score.py                # re-score saved outputs in results/
python3 run.py "vlm:MODEL@http://HOST:8001"   # any OpenAI-compatible server; serve.sh starts vLLM on a GPU box
python3 embed_eval.py keyword [results/MODEL]  # search test (docs 7.2); also st:<hf model> (Mac) or api:MODEL@URL

# Rust (run inside review/)
cargo test                      # one test: cargo test local_id
cargo clippy --release
cargo install --path .          # the Shotsift.app launcher runs ~/.cargo/bin/shotsift
./launch.sh ../last3months.json # frosted-glass Ghostty window; flags apply to that window only
```

## Architecture that spans files

- **JSON contract**: `{ocr, screenshots: [{file, detected_by, taken, text, fields?, photos_id?, thumb?}], errors, photos_skipped}` (`taken` = ISO capture date, kept for month counts after deletion; absent in older files. `--photos` adds `photos_id` and a base64 `thumb`, and `file` is "" when the original is iCloud-only). Python writes it (`main()` in the script). Rust reads it (`Report`/`Shot` in `review/src/main.rs`, `serde(default)` on optional keys). Change both sides together, plus the Rust parse test and the docs.
- **The review app never writes the JSON.** The user requires that OCR text survives photo deletion. "In Photos / deleted" state is recomputed at startup from PhotoKit (`photos::library_state`, one batched fetch) and kept in `Shot.in_photos` (`serde(skip)`).
- **Photos library rules**:
  - The scanner skips everything inside `*.photoslibrary` except `originals/`. With `--photos` it lists library screenshots through PhotoKit instead (`photos_screenshots`, pyobjc), downloads iCloud-only originals to a temp dir, OCRs and deletes them; the app uses `photos_id` (`Shot::key`) and falls back to `thumb` for the preview.
  - Rust derives the PhotoKit id from the file name as `<UUID>/L0/001` (`photos.rs::local_id`). This format is undocumented.
  - Delete only through `PHAssetChangeRequest::deleteAssets`. Never remove files inside the library, because that corrupts it and iCloud never sees the change.
  - Photos already in Recently Deleted still have files on disk, so a scan still picks them up.
- **Scanner safety**: a missing folder exits before any write. An interrupted run writes `<out>.partial.json` so the previous output is never overwritten. The default `-o` is resolved next to the script, not the current folder.
- **OCR**: `ocr(path, engine)`. GLM-OCR (`mlx-community/GLM-OCR-bf16`) is imported lazily and loaded once via `functools.cache`. `remote` (`remote_ocr`) posts to any OpenAI-compatible server from `SHOTSIFT_OCR_URL`/`SHOTSIFT_OCR_MODEL`; never hard-code a host, the repo is public. Tests mock `ocr`, `clairic` and `urlopen`, so no model or network is needed.
- **Search**: `/` in the TUI starts `../search.py <json> --serve` (path fixed at build time via `CARGO_MANIFEST_DIR`): query lines in, JSON `[[index, score], ...]` lines out, model loaded once. Embeddings cache in `<json>.embeddings.npz` (gitignored, private like the JSON). The query blocks the UI.
- **Interests**: `cluster.py <json> [--groups N]` (docs 6.5, research 7.4): groups by OCR text only (the user: the text matters, not the image), via `search.text_vectors` and its cache; Ward groups, c-TF-IDF names, counts by month from `taken()`; no-text screenshots left out. Small thumbnails (~3 KB vs ~2 MB originals) go in the map/table only as a reference after the photo is deleted, never for grouping. Writes `<json>.clusters.json`, `.map.html`, `.atlas.parquet` (all gitignored, private). Tests: `test_cluster.py` (models mocked).
- **TUI loop**: it renders and decodes images only when no input is queued (`event::poll(ZERO)`), so held keys skip intermediate images. `select()` is cheap; `load_image()` does the decode.
- **Look**: the Catppuccin Mocha palette is constants in `main.rs`. Every background is painted explicitly so Ghostty's `background-opacity-cells` turns the panels into glass. Use `card()` for all panels and dialogs.

## Testing the TUI

- Headless: `tmux new-session -d -s t -x 200 -y 50 "shotsift file.json"`, then `tmux send-keys` and `capture-pane`. In tmux, ratatui-image's terminal query swallows the **first** key, so send a throwaway key first.
- Real rendering needs Ghostty (kitty graphics). Confirm the Shotsift window is frontmost before sending keystrokes with osascript, or they land in another app.
- **Never send `d` in a headless test.** It has no in-app dialog: it goes straight to the macOS dialog, and one confirm deletes real photos (all marked ones) from the user's library. Test marking with Space and clear it with Esc.

## Privacy and repo state

- `last3months.json` and other output files hold the user's personal screenshot text. They are gitignored; keep them out of commits, docs and published pages. Docs use SVG diagrams, not real app screenshots.
- The GitHub repo `mraad/shotsift` is **public** (since 2026-12-01). Anything pushed is visible to everyone. Commits are authored with a personal email the user chose to keep public; do not rewrite history to change it.
- `main` is protected: PRs need an approving review from the code owner (`.github/CODEOWNERS`), no force pushes or deletion. The author pushes directly as admin (admins are not enforced).
- "Clairic" is Cloudflare's product name. Use it only for the `--clairic` API integration, never as this project's name.
- `--clairic` has never run against the live API, and the response envelope is unconfirmed (`resp.get("result", resp)`).
