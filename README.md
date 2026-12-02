# shotsift

**Find every screenshot in your Mac photo library, make its text searchable, and clear out the ones
you no longer need. The text stays on your Mac.**

Screenshots pile up: receipts, boarding passes, recipes, error messages, chats. They take up iCloud
space, and you can't search what's in them. shotsift finds them, reads the text in each one, and gives
you a fast terminal app to go through them and delete the ones you're done with.

<p align="center"><img src="docs/images/ui-layout.svg" alt="The shotsift review app: a list of screenshots on the left, the image preview and its text on the right" width="720"></p>

## How it works

shotsift has two parts, joined by one JSON file:

1. **The scanner** (`screenshots_to_json.py`) looks through a folder of photos and picks out the
   screenshots. It reads the text in each one with OCR on your Mac, then writes everything to
   `screenshots.json`.
2. **The review app** (`shotsift`, in `review/`) opens that file in your terminal. You browse the
   screenshots with a preview and their text, and you can send any of them to Photos' **Recently
   Deleted**.

<p align="center"><img src="docs/images/architecture.svg" alt="Diagram: photo folder, then the scanner, then screenshots.json, then the review app, which talks to the Photos library" width="720"></p>

### How it spots a screenshot

No AI guessing is involved. It checks each image's metadata, strongest clue first:

| Clue | Recorded as (`detected_by`) |
| --- | --- |
| The file name contains "screenshot" or "screen shot" | `filename` |
| iPhone/iPad marked it as a screenshot in its EXIF data | `exif-usercomment` |
| PNG or WebP with no camera make or model | `lossless-no-camera` |

Photos taken with a camera are skipped. Screenshots that a chat app re-saved as JPEG can be missed.

## What you need

- A Mac. GLM-OCR, the default text reader, needs Apple Silicon.
- [uv](https://docs.astral.sh/uv/) to run the scanner. It installs the Python packages it needs by itself.
- [Rust](https://rustup.rs/) to build the review app.
- Optional: [Ghostty](https://ghostty.org/) for full-quality image previews and the frosted-glass
  window. kitty, iTerm2 and WezTerm also show full images. Other terminals show a rough block preview.

## Quick start

```sh
git clone https://github.com/mraad/shotsift.git
cd shotsift

# 1. Find and read your screenshots (writes screenshots.json in this folder)
./screenshots_to_json.py ~/Pictures --since 2026-09-01

# 2. Build and install the review app (puts `shotsift` in ~/.cargo/bin)
cd review && cargo install --path .

# 3. Open it
shotsift ../screenshots.json      # in the terminal you're using
./launch.sh                       # or in its own frosted-glass Ghostty window
```

Your Photos library is normally inside `~/Pictures`, so scanning that folder covers it. The scanner
only looks at the original files inside the library and skips its caches and thumbnails.

The first run with GLM-OCR downloads a model of about 2 GB. After that, GLM-OCR takes about 5 seconds
per image. If you want speed over accuracy, use Apple's built-in Vision OCR, which is about 25 times
faster but worse at reading stylised text:

```sh
./screenshots_to_json.py ~/Pictures --ocr vision
```

How do these engines compare with larger models? On 10 synthetic test screenshots, GLM-OCR scored
0.948 word F1 and Apple Vision 0.920. Qwen3.6-35B-A3B on a DGX Spark scored 0.986 at 1.3 s per image.
GLM-OCR also wrote an Arabic sentence that was not in the image. The full comparison of 11 models is in
section 7.1 of [`docs/index.html`](docs/index.html#ocr-comparison), and you can re-run it from `eval/`.

To use such a model, serve it with vLLM on a GPU machine (`eval/serve.sh` shows how) and point the
scanner at it:

```sh
SHOTSIFT_OCR_URL=http://gpu-host:8001 SHOTSIFT_OCR_MODEL=qwen3.6 \
  ./screenshots_to_json.py ~/Pictures --ocr remote
```

## Scanner options

| Option | What it does |
| --- | --- |
| `folder` | The folder to scan, for example `~/Pictures`. |
| `--since YYYY-MM-DD` | Only scan images taken on or after this date. |
| `--ocr glm` / `vision` / `remote` | Choose the OCR engine. The default is `glm`. `remote` uses a vision model on a server you run (set `SHOTSIFT_OCR_URL` and `SHOTSIFT_OCR_MODEL`). |
| `-o FILE` | Where to write the JSON. The default is `screenshots.json` next to the script. |
| `--clairic` | Experimental: also pull typed fields out of each screenshot with Cloudflare's model (see [Privacy](#privacy)). |
| `--photos` | Also read screenshots whose original is only in iCloud ("Optimize Mac Storage"). Each is downloaded through Photos and read; the JSON keeps its text and a ~3 KB thumbnail. Photos keeps the downloaded originals in its library until macOS needs the space ("Optimize Mac Storage" removes them again). |

Your previous results are safe. If you stop a scan part-way, it writes `<name>.partial.json` and
leaves the old file alone. A folder that doesn't exist stops the scan before anything is written.

## Review app keys

| Key | Action |
| --- | --- |
| `↑` `↓` or `k` `j` | Move up and down the list |
| `g` / `G` (or `Home` / `End`) | Jump to the first or last screenshot |
| `PgDn`, `PgUp` | Scroll the text |
| `Space` | Mark or unmark for deletion, then go to the next screenshot (`Esc` in the full list clears all marks) |
| `o` | Open the full-size image in Preview |
| `/` | Search by meaning, for example "where to eat pizza" (Esc shows all again) |
| `d` | Move the marked photos (or the selected one) to Photos' Recently Deleted; macOS asks once |
| `q` (or `Esc` with no search open and nothing marked) | Quit |

### Deleting

Deleting is safe and you can undo it:

- macOS asks you to confirm every delete; no app can skip that dialog. Mark many photos with `Space`
  and press `d` once, and you confirm them all in one dialog.
- The photo goes to **Recently Deleted** in Photos, so you can restore it there for 30 days. Deleting
  goes through Photos itself, so iCloud and your other devices stay in sync.
- The app never changes `screenshots.json`, so you keep the text of deleted screenshots and can still
  search it.
- Photos that are already deleted are shown crossed out.

Only photos inside your Photos library can be deleted this way. Loose image files in other folders
are shown, but `d` leaves them alone.

## Searching your screenshots

`screenshots.json` is plain JSON, so any tool can search it. For example, with
[jq](https://jqlang.org/):

```sh
jq -r '.screenshots[] | select(.text | test("invoice"; "i")) | .file' screenshots.json
```

A keyword search misses questions in your own words, such as "what did parking cost". An embedding
model finds those too: on the test screenshots, Qwen3-Embedding-0.6B on the Mac put the right screenshot
first for 88% of the queries, against 68% for keywords. See section 7.2 of
[`docs/index.html`](docs/index.html#search-comparison). Press `/` in the review app to search this way, or run
`./search.py screenshots.json "what did parking cost"`. It runs on your Mac; the first search downloads a 1.2 GB model.

To see what your screenshots are about, run `./cluster.py screenshots.json`. It groups similar screenshots by
their OCR text only, names each group, counts each group by month, and writes a map with small thumbnails
(`screenshots.map.html`), so you can look back after you delete the photos, plus a table for [Embedding Atlas](https://apple.github.io/embedding-atlas/). It shows
interests, not statistics. See section 6.5 of [`docs/index.html`](docs/index.html#interests).

Each entry looks like this:

```json
{ "file": "/path/to/IMG_1234.PNG", "detected_by": "exif-usercomment", "text": "…the text OCR found…" }
```

## Privacy

Without `--clairic` or `--ocr remote`, **nothing leaves your Mac**: detection and OCR both run locally.

With `--ocr remote`, each screenshot goes to the vision server named in `SHOTSIFT_OCR_URL`. That is a
machine you run, but the images travel over your network (plain HTTP for an `http://` address).

With `--clairic`, each screenshot is sent to Cloudflare Workers AI
([Clairic](https://blog.cloudflare.com/clairic-extraction-model)) to pull out typed fields. This needs
the `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_AUTH_TOKEN` environment variables. The option has not yet
been tested against the live API.

The output JSON holds the text of your screenshots, and search saves embeddings made from that text in
`<name>.embeddings.npz`. `cluster.py` writes a map, a table and image embeddings next to the JSON
(`<name>.map.html`, `.atlas.parquet`, `.clusters.json`), with thumbnails in the first two. Both run on your Mac. Treat all these files as private and keep them out of version
control (`.gitignore` already does).

shotsift is not affiliated with Cloudflare. "Clairic" refers only to their API.

## More

- Full guide: [`docs/index.html`](docs/index.html)
- Make a double-clickable Shotsift app: see [`review/README.md`](review/README.md)
- Run the tests:

  ```sh
  uv run --with pillow --with ocrmac python -m unittest test_screenshots_to_json -v
  cd review && cargo test
  ```

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository and create a branch.
2. Make your change. Run both test suites (see above).
3. Open a pull request against `main`.

`main` is protected. Every pull request needs the author's approval before it can be merged.

## License

[MIT](LICENSE)
