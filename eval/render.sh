#!/bin/bash
# Rebuild img/*.png and truth/*.txt from pages/*.html with headless Chrome. Run from eval/.
# The committed images are the ones scored in docs section 7.1; other Chrome versions can render differently.
set -eu
C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
mkdir -p img truth
shot() { "$C" --headless --disable-gpu --hide-scrollbars --force-device-scale-factor="$2" --window-size="$3" \
  --screenshot="img/$1.png" "file://$PWD/pages/$1.html" 2>/dev/null; }
text() { python3 -c '
import sys, html.parser
class P(html.parser.HTMLParser):
    t = []
    def handle_data(s, d): s.t.append(d)
p = P(); p.feed(open(sys.argv[1]).read()); print(" ".join(p.t))' "pages/$1.html" > "truth/$1.txt"; }
for n in chat code multi post receipt settings stylish; do shot $n 2 640,420; text $n; done
shot inbox 2 640,200; text inbox
shot lowres 1 640,200; text lowres   # 1x: a low-resolution capture
# the long code line is clipped at the window edge: truth holds only the visible part
sed -i '' 's|math.sin(math.radians(lon2 - lon1) / 2) \*\* 2|math.sin(math.radians|' truth/code.txt
# chat again, through JPEG quality 35: compression artefacts
sips -s format jpeg -s formatOptions 35 img/chat.png --out /tmp/shotsift-jpegchat.jpg >/dev/null
sips -s format png /tmp/shotsift-jpegchat.jpg --out img/jpegchat.png >/dev/null && rm /tmp/shotsift-jpegchat.jpg
cp truth/chat.txt truth/jpegchat.txt
