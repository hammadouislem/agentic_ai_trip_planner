"""LoRA ablation (GPU, Colab T4): rank, target modules and training-set size, scored on BOTH test sets.

Each configuration trains its own adapter into training/ablation/<name>/ and is evaluated by
training/eval_extractor.py on the generated split (data/splits/test.json) and on the hand-written hard set
(evaluation/hard_requests.json). Runs are subprocesses because agent.llm caches the loaded adapter.

    python -m training.lora_ablation                  # all groups (~11 runs x ~10-20 min on a T4)
    python -m training.lora_ablation --group rank     # one group only
    python -m training.lora_ablation --report_only    # rebuild the table from finished runs

Output: evaluation/results/lora_ablation.md and lora_ablation.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from config import RESULTS, ROOT, TRAINING

BASE = {"r": 16, "target": "qv", "train_frac": 1.0, "seed": 42}
GROUPS = {  # one factor at a time around BASE
    "rank": [{"r": r} for r in (4, 8, 16, 32)],
    "target": [{"target": t} for t in ("qv", "attn", "all")],
    "data": [{"train_frac": f} for f in (0.1, 0.25, 0.5, 1.0)],
    "seed": [{"seed": s} for s in (1, 2)],  # with BASE (seed 42) gives 3 seeds of the default config
}
TEST_SETS = {"split": ROOT / "data" / "splits" / "test.json", "hard": ROOT / "evaluation" / "hard_requests.json"}
COLS = ["json_validity", "all_fields_accuracy", "macro_f1", "destination_f1", "days_f1", "budget_dzd_f1",
        "interests_f1", "group_f1"]


def name_of(cfg: dict) -> str:
    """Folder / row name of one configuration."""
    return f"r{cfg['r']}_{cfg['target']}_f{cfg['train_frac']}_s{cfg['seed']}"


def run(cmd: list[str], env: dict | None = None) -> None:
    """Run a module as a subprocess from the project root, failing loudly."""
    print("$", " ".join(cmd))
    subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, env={**os.environ, **(env or {})}, check=True)


def train_and_eval(cfg: dict, epochs: int) -> None:
    """Train one adapter (skipped if it exists) and evaluate it on every test set."""
    out = TRAINING / "ablation" / name_of(cfg)
    if not (out / "adapter_config.json").exists():
        run(["training.fine_tune_extractor", "--r", str(cfg["r"]), "--target", cfg["target"],
             "--train_frac", str(cfg["train_frac"]), "--seed", str(cfg["seed"]), "--epochs", str(epochs),
             "--output", str(out)])
    for test, path in TEST_SETS.items():
        result = RESULTS / f"lora_abl_{name_of(cfg)}_{test}.json"
        if not result.exists():
            run(["training.eval_extractor", "--test", str(path), "--out", result.name, "--skip_base"],
                env={"LORA_DIR": str(out)})


def report() -> None:
    """Collect finished runs into one markdown + JSON table (mean of the 3 seeds for the default config)."""
    rows = []
    for path in sorted(RESULTS.glob("lora_abl_*_*.json")):
        name, test = path.stem[len("lora_abl_"):].rsplit("_", 1)
        m = json.loads(path.read_text(encoding="utf-8"))
        for system in ("lora", "rule_keywords"):
            if system in m:
                rows.append({"config": name if system == "lora" else "keyword_rules", "test": test,
                             **{c: m[system]["overall"][c] for c in COLS}})
    seen, uniq = set(), []
    for r in rows:  # the rule baseline is the same in every file: keep it once per test set
        key = (r["config"], r["test"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    (RESULTS / "lora_ablation.json").write_text(json.dumps(uniq, indent=2), encoding="utf-8")
    md = ["# LoRA ablation (one factor at a time around r=16, q/v, 100% data)", ""]
    for test in TEST_SETS:
        md += [f"## Test set: {test}", "", "| config | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        md += [f"| {r['config']} | " + " | ".join(f"{r[c]:.3f}" for c in COLS) + " |"
               for r in uniq if r["test"] == test] + [""]
    (RESULTS / "lora_ablation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    """Run the selected ablation groups, then write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS), action="append", help="default: all groups")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        configs = [{**BASE, **change} for g in (args.group or GROUPS) for change in GROUPS[g]]
        for cfg in {name_of(c): c for c in configs}.values():  # deduplicate (BASE appears in several groups)
            train_and_eval(cfg, args.epochs)
    report()


if __name__ == "__main__":
    main()
