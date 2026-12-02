"""Run from eval/. Does a search find the right screenshot? Scores queries.txt against one text per page.
Usage: embed_eval.py ENGINE [DOCS]   DOCS: truth (default), a results/<model> folder, or img (image embeddings)
ENGINE: keyword                 word overlap weighted by rarity (the baseline)
        st:<hf model>           sentence-transformers on this Mac:
                                uv run --with sentence-transformers python embed_eval.py st:Qwen/Qwen3-Embedding-0.6B
                                image models (e.g. mistralai/Mistral-Multimodal-Embed-1B) also take DOCS=img
        api:<model>@<base_url>  OpenAI-compatible /v1/embeddings (vLLM --runner pooling)
Prints recall@1 (right page ranked first), MRR (mean of 1/rank) and the misses."""
import base64, json, math, sys, time, urllib.request
from pathlib import Path
from score import words

INSTRUCT = "Instruct: Given a search query, retrieve the screenshot text that answers it\nQuery: "
eng, docs_dir = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "truth")
if "qwen" not in eng.lower():
    INSTRUCT = ""  # the instruction is Qwen3-Embedding's query format; other models take the plain query
docs = sorted(docs_dir.glob("*.png" if docs_dir.name == "img" else "*.txt"))
names = [d.stem for d in docs]
queries = [l.split("\t") for l in Path("queries.txt").read_text().splitlines() if l and not l.startswith("#")]

def cos(a, b): return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b) or 1)

def api(inputs):
    model, base = eng[4:].split("@")
    out = []
    for x in inputs:  # one request per input: image inputs need the chat form
        if isinstance(x, Path):
            body = {"model": model, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(x.read_bytes()).decode()}}]}]}
        else:
            body = {"model": model, "input": [x]}
        req = urllib.request.Request(base + "/v1/embeddings", json.dumps(body).encode(), {"Content-Type": "application/json"})
        out.append(json.load(urllib.request.urlopen(req, timeout=300))["data"][0]["embedding"])
    return out

t = time.time()
if eng == "keyword":
    bags = [words(d.read_text()) for d in docs]
    idf = {w: math.log(len(docs) / sum(w in b for b in bags)) + 1 for b in bags for w in b}
    rank = lambda q: [sum(idf[w] for w in words(q) if w in b) for b in bags]
elif eng.startswith("st:"):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(eng[3:], trust_remote_code=True)
    inputs = [str(d) if d.suffix == ".png" else d.read_text() for d in docs]  # an image path embeds the image
    m.encode(inputs[:1])
    t = time.time()  # model load and warm-up not timed
    dv = m.encode(inputs)
    rank = lambda q: (lambda qv: [cos(qv, v) for v in dv])(m.encode(INSTRUCT + q))
elif eng.startswith("api:"):
    dv = api([d if d.suffix == ".png" else d.read_text() for d in docs])
    rank = lambda q: (lambda qv: [cos(qv, v) for v in dv])(api([INSTRUCT + q])[0])
else:
    sys.exit(f"unknown engine {eng!r}")

rr, misses = [], []
for want, q in queries:
    scores = rank(q)
    ok = [i for i, n in enumerate(names) if n in want.split("|")]
    best = max(scores[i] for i in ok)
    r = 1 + sum(scores[i] >= best for i in range(len(docs)) if i not in ok)  # a tie counts against the search
    rr.append(1 / r)
    if r > 1: misses.append(f"  rank {r}: {q!r} -> got {names[max(range(len(docs)), key=lambda i: scores[i])]}, want {want}")
print(f"{eng.split('@')[0]:40} {docs_dir}  R@1={sum(x == 1 for x in rr) / len(rr):.2f}  MRR={sum(rr) / len(rr):.3f}"
      f"  {time.time() - t:.1f}s for {len(docs)} docs + {len(queries)} queries")
print("\n".join(misses))
