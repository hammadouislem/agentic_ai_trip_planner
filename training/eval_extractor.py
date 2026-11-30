"""Compares the base model and the LoRA fine-tuned model on the extraction test set."""
import argparse
import json

from agent import llm
from agent.extractor import llm_extract_batch, rule_extract
from config import LORA_DIR, RESULTS, SPLITS
from evaluation.metrics import FIELDS, extraction_metrics


def normalise_row(r):
    """Accept both formats: generated splits (input, output JSON string) and the hard set (query, gold dict)."""
    if "input" in r:
        return r
    return {"input": r["query"], "output": json.dumps(r["gold"], ensure_ascii=False), "lang": r.get("lang", "mixed")}


def run(texts, use_adapter, batch_size):
    """Generate raw answers for all test texts in batches."""
    answers = []
    for i in range(0, len(texts), batch_size):
        answers += llm_extract_batch(texts[i:i + batch_size], use_adapter=use_adapter)
        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
    return answers


def per_language(answers, golds, langs):
    """Metrics broken down by request language."""
    out = {}
    for lang in sorted(set(langs)):
        idx = [i for i, l in enumerate(langs) if l == lang]
        out[lang] = extraction_metrics([answers[i] for i in idx], [golds[i] for i in idx])
    return out


def main():
    """Evaluate base, LoRA and the keyword baseline; save metrics and a few failure examples."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test examples")
    ap.add_argument("--test", default=str(SPLITS / "test.json"),
                    help="test file: rows with input/output/lang (splits) or query/gold/lang (hard set)")
    ap.add_argument("--out", default="extractor_metrics.json", help="file name in evaluation/results")
    ap.add_argument("--skip_base", action="store_true", help="only evaluate rules + LoRA (ablation runs)")
    args = ap.parse_args()
    with open(args.test, encoding="utf-8") as f:
        test = [normalise_row(r) for r in json.load(f)]
    test = test[:args.limit] if args.limit else test
    texts, langs = [t["input"] for t in test], [t["lang"] for t in test]
    golds = [json.loads(t["output"]) for t in test]

    systems = {"rule_keywords": [json.dumps(rule_extract(t)) for t in texts]}
    if not llm.available():
        print("No GPU / LLM_BACKEND != hf: only the keyword baseline is scored.")
    else:
        if not args.skip_base:
            print("Base model..."); systems["base"] = run(texts, False, args.batch_size)
        if llm.has_adapter():
            print("\nLoRA model..."); systems["lora"] = run(texts, True, args.batch_size)
        else:
            print(f"\nNo adapter found in {LORA_DIR} - run fine_tune_extractor.py first.")

    report = {name: {"overall": extraction_metrics(ans, golds), "per_language": per_language(ans, golds, langs)}
              for name, ans in systems.items()}
    report["examples"] = [{"input": texts[i], "gold": golds[i], **{n: a[i] for n, a in systems.items()}}
                          for i in range(min(15, len(texts)))]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cols = ["json_validity", "all_fields_accuracy", "macro_f1"] + [f"{f}_f1" for f in FIELDS]
    print("\n" + "system".ljust(15) + "".join(c[:14].rjust(15) for c in cols))
    for name in systems:
        print(name.ljust(15) + "".join(f"{report[name]['overall'][c]:15.3f}" for c in cols))


if __name__ == "__main__":
    main()
