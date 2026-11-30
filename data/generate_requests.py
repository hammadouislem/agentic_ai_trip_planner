"""Generates multilingual synthetic trip requests with gold JSON and the 80/10/10 splits."""
import argparse
import csv
import json
import random
import re

from agent.lexicon import CITY_ALIASES, DAY_WORDS, GROUP_WORDS, INTEREST_WORDS, join_words
from config import CATEGORIES, CITIES, EXTRACT_INSTRUCTION, GROUPS, SPLITS

TEMPLATES = {
    "en": ["I want to visit {dest} for {days} days with a budget of {budget} DZD. I'm traveling {group} and I love {interests}.",
           "Planning a {days}-day trip to {dest} {group}. Budget around {budget} DA. Interested in {interests}.",
           "Can you plan {days} days in {dest}? I travel {group}, budget {budget} dinars, I like {interests}."],
    "fr": ["Je voudrais visiter {dest} pendant {days} jours avec un budget de {budget} DA. Je voyage {group} et j'aime {interests}.",
           "Voyage de {days} jours à {dest}, {group}, budget {budget} DZD. On s'intéresse à {interests}.",
           "Proposez-moi un séjour de {days} jours à {dest}. Budget : {budget} dinars. Je pars {group}, j'adore {interests}."],
    "ar": ["أريد زيارة {dest} لمدة {days} أيام بميزانية {budget} دينار. سأسافر {group} وأحب {interests}.",
           "رحلة إلى {dest} مدتها {days} أيام، الميزانية {budget} دج، {group}، مهتم ب{interests}.",
           "خطط لي رحلة {days} أيام في {dest}. ميزانيتي {budget} دينار وأسافر {group}. أحب {interests}."],
    "darija": ["Habit nrouh l {dest} {days} iyam, budget ta3i {budget} DA, rani {group} w nhab {interests}.",
               "Rani nkhamem nrouh {dest} {days} jours b {budget} da, {group}, nhab {interests}.",
               "{dest} {days} iyam, {budget} DA, {group}. Nhab {interests} bezzaf."],
}
LANG_WEIGHTS = {"en": 0.3, "fr": 0.3, "ar": 0.25, "darija": 0.15}


def format_budget(budget, lang, rng):
    """Render a budget the way people write it (30000, 30 000 or 30k)."""
    style = rng.random()
    if style < 0.2 and lang in ("en", "darija"):
        return f"{budget // 1000}k"
    if style < 0.4 and lang == "fr":
        return f"{budget:,}".replace(",", " ")
    return str(budget)


def make_example(rng):
    """Create one (request text, gold JSON) pair in a random language."""
    lang = rng.choices(list(LANG_WEIGHTS), weights=LANG_WEIGHTS.values())[0]
    city, group = rng.choice(CITIES), rng.choice(GROUPS)
    days = rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 7])
    budget = rng.randrange(10000, 150001, 5000)
    interests = rng.sample(CATEGORIES, rng.choice([1, 2, 2, 3]))
    text = rng.choice(TEMPLATES[lang]).format(
        dest=CITY_ALIASES[city][lang], days=days, budget=format_budget(budget, lang, rng),
        group=GROUP_WORDS[lang][group], interests=join_words([INTEREST_WORDS[lang][i] for i in interests], lang))
    if days in DAY_WORDS[lang] and rng.random() < 0.4:  # "two days", "يومين", "jouj iyam"...
        text = re.sub(rf"\b{days} (?:days|jours|أيام|iyam)", DAY_WORDS[lang][days], text, count=1)
    gold = {"destination": city, "days": days, "budget_dzd": budget, "interests": interests, "group": group}
    return {"instruction": EXTRACT_INSTRUCTION, "input": text, "output": json.dumps(gold, ensure_ascii=False), "lang": lang}


def generate(n, seed):
    """Generate n unique examples (deduplicated on the request text)."""
    rng, seen, rows = random.Random(seed), set(), []
    while len(rows) < n:
        ex = make_example(rng)
        if ex["input"] not in seen:
            seen.add(ex["input"])
            rows.append(ex)
    return rows


def save_splits(rows, seed):
    """Shuffle, split 80/10/10, save JSON files and a CSV of the test set for hand checking."""
    random.Random(seed).shuffle(rows)
    n_train, n_val = int(0.8 * len(rows)), int(0.1 * len(rows))
    splits = {"train": rows[:n_train], "val": rows[n_train:n_train + n_val], "test": rows[n_train + n_val:]}
    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, data in splits.items():
        with open(SPLITS / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
    with open(SPLITS / "test_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "lang", "input", "gold_output", "checked_ok", "comment"])
        for i, r in enumerate(splits["test"]):
            w.writerow([i, r["lang"], r["input"], r["output"], "", ""])
    return {k: len(v) for k, v in splits.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sizes = save_splits(generate(args.n, args.seed), args.seed)
    print(f"Saved splits to {SPLITS}: {sizes}. Hand-check data/splits/test_review.csv")
