"""PaddleOCR-VL-1.6 via transformers, prompt "OCR:" (the b12x vLLM build crashes in its warmup for this model).
Element-level path from the model card: the whole screenshot is one element, no layout pipeline.
Usage: paddle_run.py IMG_DIR OUT_DIR -> OUT_DIR/<stem>.txt, prints seconds per image (warm-up excluded)."""
import sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "PaddlePaddle/PaddleOCR-VL-1.6"
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
proc = AutoProcessor.from_pretrained(MODEL)

def ocr(p):
    msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")}, {"type": "text", "text": "OCR:"}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")  # default size cap (~1 MP)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
    return proc.decode(out[0][inputs["input_ids"].shape[-1]:-1]).strip()

imgs, out = sorted(Path(sys.argv[1]).glob("*.png")), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ocr(imgs[0])
t = time.time()
for p in imgs:
    (out / f"{p.stem}.txt").write_text(ocr(p))
print(f"paddle: {(time.time() - t) / len(imgs):.2f} s/image")
