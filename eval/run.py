"""Usage: run.py ENGINE  -> writes results/<ENGINE, percent-encoded>/*.txt and prints seconds per image.
ENGINE: glm | vision (project's ocr()) or vlm:<model>@<base_url> (OpenAI-compatible).
Env for vlm: PROMPT (replaces default), EXTRA (JSON merged into the request), TEXT_FIRST=1, STRIP (regex removed from output)."""
import base64, json, os, re, sys, time, urllib.request
from urllib.parse import quote
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
eng = sys.argv[1]
PROMPT = os.environ.get("PROMPT") or "Transcribe all text visible in this screenshot exactly as written, in reading order, one line per line of text. Output only the text."
def vlm(path):
    model, base = eng[4:].split("@")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}},
               {"type": "text", "text": PROMPT}]
    if os.environ.get("TEXT_FIRST"): content.reverse()
    body = {"model": model, "temperature": 0, "max_tokens": 8192,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]} | json.loads(os.environ.get("EXTRA", "{}"))
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
    return re.sub(os.environ.get("STRIP", "(?!)"), "", out).strip()
if eng.startswith("vlm:"):
    f = vlm
elif eng in ("glm", "vision"):
    from screenshots_to_json import ocr
    f = lambda p: ocr(p, eng)
else:  # ocr() falls back to Vision for unknown names, which would mislabel the results
    sys.exit(f"unknown engine {eng!r}: use glm, vision or vlm:<model>@<base_url>")
imgs = sorted(Path("img").glob("*.png")); f(imgs[0])  # warm-up (model load) not timed
out = Path("results") / quote(eng.split("@")[0], safe=""); out.mkdir(parents=True, exist_ok=True)  # percent-encoded: distinct names never share a folder
for old in out.glob("*.txt"): old.unlink()  # a failed rerun must leave an incomplete folder, not a mix of two runs
t = time.time()
for p in imgs:
    (out / f"{p.stem}.txt").write_text(f(p))
print(f"{eng}: {(time.time() - t) / len(imgs):.2f} s/image")
