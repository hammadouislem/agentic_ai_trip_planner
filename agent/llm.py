"""Loads Qwen once (4-bit, optional LoRA adapter) and exposes chat generation for extract / plan nodes."""
import contextlib
from functools import lru_cache

from config import BASE_MODEL, LLM_BACKEND, LORA_DIR


def available():
    """True when the HF backend is selected and torch + a GPU are present."""
    if LLM_BACKEND != "hf":
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@lru_cache(maxsize=1)
def load():
    """Load tokenizer + 4-bit base model, wrapping it with the LoRA adapter if it was trained."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto",
                                                 dtype=torch.float16)  # T4 has no bf16; fp16 non-quantised layers
    if LORA_DIR.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(LORA_DIR))
    return tok, model.eval()


def has_adapter():
    """True when the loaded model carries the fine-tuned LoRA adapter."""
    return hasattr(load()[1], "disable_adapter")


def _adapter_ctx(model, use_adapter):
    """Context manager that switches the LoRA adapter off when the base model is wanted."""
    if use_adapter or not hasattr(model, "disable_adapter"):
        return contextlib.nullcontext()
    return model.disable_adapter()


def generate_batch(prompts, use_adapter=False, max_new_tokens=128, stop=None):
    """Greedy-generate a continuation for each raw prompt string (already chat-formatted)."""
    import torch
    tok, model = load()
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    kwargs = {"stop_strings": stop, "tokenizer": tok} if stop else {}
    with torch.no_grad(), _adapter_ctx(model, use_adapter):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, **kwargs)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    if stop:
        texts = [t.split(stop[0])[0] if stop[0] in t else t for t in texts]
    return texts


def chat_prompt(messages):
    """Apply the Qwen chat template and leave the assistant turn open."""
    return load()[0].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def chat(system, user, use_adapter=False, max_new_tokens=512, prefix="", stop=None):
    """One chat completion; `prefix` is text already written in the assistant turn (ReAct scratchpad)."""
    prompt = chat_prompt([{"role": "system", "content": system}, {"role": "user", "content": user}]) + prefix
    return generate_batch([prompt], use_adapter, max_new_tokens, stop)[0]


@lru_cache(maxsize=8)
def allowed_token_ids(allowed_chars):
    """Vocabulary ids whose decoded text uses only `allowed_chars` (plus EOS): the constrained-decoding mask."""
    tok = load()[0]
    ids = [i for i in range(len(tok)) if (t := tok.decode([i])) and set(t) <= set(allowed_chars)]
    return tuple(ids + [tok.eos_token_id] + ([tok.pad_token_id] if tok.pad_token_id is not None else []))


def generate_constrained(prompt, allowed_chars, max_new_tokens=96):
    """Greedy generation where every new token must decode to characters from `allowed_chars`.

    A token-level mask (a regular-language special case of guided generation, Willard & Louf 2023):
    the model cannot write names, prose or broken JSON, only the compact answer format the parser expects.
    """
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    tok, model = load()
    allowed = torch.tensor(allowed_token_ids(allowed_chars), device=model.device)

    class MaskProcessor(LogitsProcessor):
        """Set the logit of every disallowed token to -inf."""
        def __call__(self, input_ids, scores):
            """Keep only allowed ids."""
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            return scores + mask

    enc = tok([prompt], return_tensors="pt").to(model.device)
    with torch.no_grad(), _adapter_ctx(model, False):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList([MaskProcessor()]))
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
