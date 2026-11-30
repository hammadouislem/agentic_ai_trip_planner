"""Fine-tunes Qwen2.5-1.5B-Instruct with QLoRA (4-bit) for request -> JSON preference extraction."""
import argparse
import math
import shutil

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from config import BASE_MODEL, EXTRACT_INSTRUCTION, LORA_DIR, SPLITS


# LoRA (Hu et al., 2021) adapts W + (alpha / r) * B A with B in R^{d x r}, A in R^{r x k}; QLoRA (Dettmers et al.,
# 2023) keeps W frozen in 4-bit NF4. "qv" is the original LoRA choice; "all" adapts every linear layer (QLoRA paper).
TARGETS = {"qv": ["q_proj", "v_proj"],
           "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
           "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def to_chat(example):
    """Convert an alpaca row into the prompt/completion chat format (loss only on the completion)."""
    return {"prompt": [{"role": "system", "content": EXTRACT_INSTRUCTION},
                       {"role": "user", "content": example["input"]}],
            "completion": [{"role": "assistant", "content": example["output"]}]}


def load_base(model_id):
    """Load the tokenizer and the 4-bit NF4 quantised base model."""
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto",
                                                 dtype=torch.float16)  # T4 has no bf16; fp16 non-quantised layers
    return tok, prepare_model_for_kbit_training(model)


def main():
    """Parse hyper-parameters, train the LoRA adapter and save it to training/lora_extractor."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=16, choices=[4, 8, 16, 32])
    ap.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 2 * r)")
    ap.add_argument("--target", default="qv", choices=list(TARGETS), help="which linear layers get adapters")
    ap.add_argument("--train_frac", type=float, default=1.0, help="share of train.json used (learning curve)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4, help="per-device batch")
    ap.add_argument("--grad_accum", type=int, default=2, help="effective batch = batch * grad_accum")
    ap.add_argument("--output", default=str(LORA_DIR))
    args = ap.parse_args()

    tok, model = load_base(BASE_MODEL)
    data = load_dataset("json", data_files={"train": str(SPLITS / "train.json"), "validation": str(SPLITS / "val.json")})
    data = data.map(to_chat, remove_columns=data["train"].column_names)
    if args.train_frac < 1.0:
        n = max(1, int(len(data["train"]) * args.train_frac))
        data["train"] = data["train"].shuffle(seed=args.seed).select(range(n))
    alpha = args.alpha or 2 * args.r
    print(f"r={args.r} alpha={alpha} target={args.target} train={len(data['train'])} seed={args.seed}")

    peft_config = LoraConfig(r=args.r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
                             target_modules=TARGETS[args.target], task_type="CAUSAL_LM")
    # 5% warmup as a step count: transformers 5 removed warmup_ratio, and an int works in every version
    total_steps = math.ceil(len(data["train"]) / (args.batch * args.grad_accum)) * args.epochs
    sft_args = SFTConfig(
        output_dir=args.output + "_ckpt", per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
        lr_scheduler_type="cosine", warmup_steps=max(1, round(0.05 * total_steps)), logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=1, fp16=True, max_length=384, report_to="none",
        gradient_checkpointing=True, seed=args.seed, data_seed=args.seed)
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=data["train"],
                         eval_dataset=data["validation"], processing_class=tok, peft_config=peft_config)
    for p in trainer.model.parameters():  # fp16 AMP's grad scaler needs fp32 trainable (LoRA) weights
        if p.requires_grad:
            p.data = p.data.float()
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    print("Final eval:", trainer.evaluate())
    # the trainer's epoch checkpoints (optimizer state ~2x the adapter) are only needed to resume a crashed run
    shutil.rmtree(sft_args.output_dir, ignore_errors=True)
    print(f"LoRA adapter saved to {args.output}")


if __name__ == "__main__":
    main()
