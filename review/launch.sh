#!/bin/sh
# Open shotsift in its own frosted-glass Ghostty window. Flags apply to this window only;
# the global Ghostty config is untouched. Usage: launch.sh [screenshots.json]
# Default JSON: screenshots.json in the project folder (where screenshots_to_json.py writes it).
JSON="${1:-$(cd "$(dirname "$0")/.." && pwd)/screenshots.json}"
# make it absolute: `open` starts Ghostty in another folder, where a relative path does not exist
[ -f "$JSON" ] || { echo "launch.sh: no such file: $JSON" >&2; exit 1; }
DIR="$(CDPATH= cd -P -- "$(dirname -- "$JSON")" && pwd)" || exit 1  # CDPATH= : cd must print nothing
JSON="$DIR/$(basename -- "$JSON")"
exec open -na Ghostty.app --args \
  --title="Shotsift" \
  --theme="Catppuccin Mocha" \
  --background-opacity=0.72 \
  --background-blur=macos-glass-regular \
  --background-opacity-cells=true \
  --macos-titlebar-style=transparent \
  --window-padding-x=12 --window-padding-y=8 \
  --window-width=210 --window-height=58 \
  --window-save-state=never \
  -e "$HOME/.cargo/bin/shotsift" "$JSON"
