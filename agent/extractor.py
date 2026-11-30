"""Node 1 component: free text -> preference JSON (LoRA LLM, with a keyword fallback when no GPU)."""
import re
import unicodedata
from typing import Any

from agent import llm
from agent.lexicon import CITY_ALIASES, EXTRA_KEYWORDS, city_names, GROUP_WORDS, INTEREST_WORDS, days_from_words
from config import CATEGORIES, EXTRACT_INSTRUCTION, GROUPS
from evaluation.metrics import parse_json

DEFAULTS = {"destination": "Algiers", "days": 3, "budget_dzd": 30000, "interests": ["culture"], "group": "solo"}


def _find_keywords(text, canon_list, vocab_tables):
    """Return canonical labels whose words (in any language) appear in the text."""
    low = text.lower()
    found = []
    for canon in canon_list:
        words = [t[canon] for t in vocab_tables] + EXTRA_KEYWORDS.get(canon, [])
        if any(w.lower() in low for w in words):
            found.append(canon)
    return found


def rule_extract(text):
    """Keyword/regex extractor used offline and as a safety net for invalid LLM output."""
    low = text.lower()
    city = find_city(text)
    budget = None
    m = re.search(r"(\d+(?:[ .,]\d{3})*)\s*k\b", low) or re.search(r"(\d{1,3}(?:[ .,]\d{3})+|\d{4,})", low)
    if m:
        budget = int(re.sub(r"\D", "", m.group(1))) * (1000 if m.group(0).strip().endswith("k") else 1)
    d = re.search(r"(\d{1,2})\s*-?\s*(?:days?|jours?|iyam|أيام|ايام|يوم)", low)
    days = int(d.group(1)) if d else days_from_words(text) or \
        next((int(n) for n in re.findall(r"\b(\d{1,2})\b", low)), None)
    interests = _find_keywords(text, CATEGORIES, INTEREST_WORDS.values())
    groups = _find_keywords(text, GROUPS, GROUP_WORDS.values())
    return {"destination": city, "days": days, "budget_dzd": budget,
            "interests": interests, "group": groups[0] if groups else None}


def to_int(value: Any, default: int) -> int:
    """Coerce LLM values like 3, '3', '3 days', '30 000', '30k' or 2.0 to int; `default` if no number."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).lower().replace(" ", " ").replace("\xa0", " ")
    m = re.search(r"\d{1,3}(?:[ .,]\d{3})+(?!\d)", text)  # "30 000", "30,000", "30.000" = thousands
    if m:
        number, end = float(re.sub(r"\D", "", m.group(0))), m.end()
    else:
        m = re.search(r"\d+(?:[.,]\d+)?", text)
        if not m:
            return default
        number, end = float(m.group(0).replace(",", ".")), m.end()
    if re.match(r"\s*k\b", text[end:]):  # "30k", "1.5 k" (not "km")
        number *= 1000
    return int(number)


def _fold(text: str) -> str:
    """Lower-case and strip Latin accents ('Béjaïa' -> 'bejaia'); Arabic letters are kept as they are."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))         .replace("’", "'")


def find_city(text: Any) -> str | None:
    """Canonical city mentioned in free text; the longest matching name wins ('el oued' over 'oued').

    Latin names must be whole words, so 'alger' does not fire inside 'algérie' nor 'oran' inside 'orange'.
    Arabic names may carry an attached prefix (بوهران, لقسنطينة), so they are matched as substrings.
    """
    low = _fold(text)
    best, best_len = None, 0
    for city in CITY_ALIASES:
        for name in city_names(city):
            name = _fold(name)
            latin = re.search(r"[a-z]", name) is not None
            hit = re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", low) if latin else name in low
            if hit and len(name) > best_len:
                best, best_len = city, len(name)
    return best


def canonical_city(value: Any) -> str | None:
    """Map 'alger', 'ALGIERS', 'وهران', 'wahran', 'Béjaïa'... to a catalogue city; None if unknown."""
    return find_city(value) if str(value or "").strip() else None


def clean(prefs: dict | None) -> dict:
    """Fill missing fields with defaults and coerce types so downstream nodes never crash."""
    out = dict(DEFAULTS)
    for k, v in (prefs or {}).items():
        if k in DEFAULTS and v not in (None, "", []):
            out[k] = v
    out["destination"] = canonical_city(out["destination"]) or DEFAULTS["destination"]
    out["days"] = max(1, min(to_int(out["days"], DEFAULTS["days"]), 10))
    out["budget_dzd"] = max(0, to_int(out["budget_dzd"], DEFAULTS["budget_dzd"]))
    interests = out["interests"] if isinstance(out["interests"], list) else [out["interests"]]
    out["interests"] = [i for i in (str(x).strip().lower() for x in interests) if i in CATEGORIES] \
        or DEFAULTS["interests"]
    group = str(out["group"]).strip().lower()
    out["group"] = group if group in GROUPS else "solo"
    return out


def llm_extract_batch(texts, use_adapter=True):
    """Raw LLM answers for a batch of requests (base model when use_adapter=False)."""
    prompts = [llm.chat_prompt([{"role": "system", "content": EXTRACT_INSTRUCTION},
                                {"role": "user", "content": t}]) for t in texts]
    return llm.generate_batch(prompts, use_adapter=use_adapter, max_new_tokens=96)


def extract(text):
    """Return (clean preferences, source) where source is 'lora', 'base', 'rule' or 'lora+rule'."""
    if not llm.available():
        return clean(rule_extract(text)), "rule"
    source = "lora" if llm.has_adapter() else "base"
    parsed = parse_json(llm_extract_batch([text])[0])
    if parsed is None:
        return clean(rule_extract(text)), source + "+rule"
    rule = rule_extract(text)
    merged = {k: parsed.get(k) if parsed.get(k) not in (None, "", []) else rule.get(k) for k in DEFAULTS}
    return clean(merged), source
