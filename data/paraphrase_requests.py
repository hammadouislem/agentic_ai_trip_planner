"""Rewrites template requests with a stronger LLM (Colab GPU) to make the dataset less template-like."""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import SPLITS

PROMPT = ("Rewrite this travel request so it sounds like a real person wrote it, in the SAME language/dialect "
          "({lang}). Keep exactly the same destination, number of days, budget amount, group and interests. "
          "Vary the wording and word order. Answer with the rewritten request only.\n\nRequest: {text}")


def load(model_id):
    """Load a 4-bit instruction model (7B fits a free T4)."""
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    return tok, AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto",
                                                 dtype=torch.float16)  # T4 has no bf16; fp16 non-quantised layers


def keeps_numbers(original, rewritten):
    """Reject paraphrases that dropped or changed a number (days/budget) - gold labels must stay true."""
    nums = lambda s: sorted(re.sub(r"[ ,.]", "", n) for n in re.findall(r"\d[\d ,.]*\d|\d", s))
    return nums(original) == nums(rewritten)


def paraphrase(rows, tok, model, batch=16, temperature=0.8):
    """Paraphrase rows in batches, keeping the original text when the rewrite is unsafe."""
    kept = 0
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(lang=r["lang"], text=r["input"])}],
                                           tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=120, do_sample=True, temperature=temperature,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(chunk, texts):
            t = t.strip().strip('"')
            if t and keeps_numbers(r["input"], t):
                r["template_input"], r["input"] = r["input"], t
                kept += 1
        print(f"{min(i + batch, len(rows))}/{len(rows)} paraphrased, kept {kept}", end="\r")
    return rows


def main():
    """Paraphrase a share of each split in place; the test CSV must be re-checked by hand afterwards."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--share", type=float, default=0.6, help="fraction of each split to rewrite")
    args = ap.parse_args()
    tok, model = load(args.model)
    for split in ["train", "val", "test"]:
        path = SPLITS / f"{split}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        n = int(len(rows) * args.share)
        rows[:n] = paraphrase(rows[:n], tok, model)
        path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n{split}: done")
    print("Re-run the hand check on data/splits/test.json (paraphrases can drift).")


if __name__ == "__main__":
    main()
