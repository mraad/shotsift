"""Nemotron-3.5-Parse via transformers (vLLM in the b12x image lacks its architecture).
Usage: parse_run.py IMG_DIR OUT_DIR -> OUT_DIR/<stem>.txt, prints seconds per image (warm-up excluded)."""
import re, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, GenerationConfig

MODEL = "nvidia/Nemotron-3.5-Parse"
TASK = "</s><s><no_bbox><no_classes><output_plain><predict_text_in_pic>"  # card's text-only prompt
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
gen = GenerationConfig.from_pretrained(MODEL)
gen.max_new_tokens = 8192
# strip only the model's own <...> control tokens (<x_..>, <class_..>, ...), never literal tags in the screenshot;
# its added vocabulary also holds plain characters such as newline, "#" and "+", which must stay
CONTROL = re.compile("|".join(map(re.escape, sorted((t for t in proc.tokenizer.get_added_vocab() if t.startswith("<") and t.endswith(">")), key=len, reverse=True))))

def ocr(p):
    inputs = proc(images=[Image.open(p).convert("RGB")], text=TASK, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, generation_config=gen)
    return CONTROL.sub("", proc.batch_decode(out, skip_special_tokens=False)[0]).strip()

imgs, out = sorted(Path(sys.argv[1]).glob("*.png")), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ocr(imgs[0])
t = time.time()
for p in imgs:
    (out / f"{p.stem}.txt").write_text(ocr(p))
print(f"parse: {(time.time() - t) / len(imgs):.2f} s/image")
