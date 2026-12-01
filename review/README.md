# shotsift (review app)

Terminal viewer for the JSON written by `../screenshots_to_json.py`: screenshot list, image preview, OCR text.

```sh
cargo run --release -- ../screenshots.json   # ↑↓/jk move, g/G first/last, PgUp/PgDn scroll, o open in Preview, d delete from Photos, q quit
cargo install --path .                       # puts shotsift in ~/.cargo/bin
```

Images show at full resolution in Ghostty, kitty, iTerm2 and WezTerm. Other terminals get a coarse block preview.
In tmux the first keypress is swallowed by the terminal capability query.

Desktop app: `./launch.sh [file.json]` opens it in a dedicated Ghostty window with macOS
Liquid Glass (frosted, 72% opacity, Catppuccin Mocha). The flags live in `launch.sh` and apply
only to that window; your global Ghostty config is untouched. To make it double-clickable
(or Spotlight "Shotsift"), replace the path with your checkout:

```sh
osacompile -o ~/Applications/Shotsift.app -e 'do shell script "/path/to/shotsift/review/launch.sh"'
```

## Deleting from Photos

`d` moves the selected photo to **Recently Deleted** through PhotoKit, after an in-app prompt and
the macOS confirmation dialog. iCloud storage is freed when Recently Deleted is emptied (or after
30 days). The app never writes the JSON, so the OCR text of deleted photos is kept. Items already in
Recently Deleted are shown crossed out. Only files inside the Photos library can be deleted.
