# Agentic AI trip planner for Algeria

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Qwen2.5 QLoRA](https://img.shields.io/badge/Qwen2.5--1.5B-QLoRA-7B61FF)
![MCP](https://img.shields.io/badge/MCP-FastMCP-0A7EA4)
![FastAPI + React](https://img.shields.io/badge/FastAPI%20%2B%20React-demo-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Free-text request (EN / FR / AR / Darija) -> validated day-by-day itinerary, re-planned when conditions change.

```
request ─► extract (LoRA Qwen) ─► recommend (two-tower) ─► retrieve (RAG/Chroma) ─► plan (ReAct + MCP tools)
                                                                                        │
                                              END ◄── no errors / 2 loops ── validate (Python) ◄── replan
```

## Results at a glance

Colab T4 run: Qwen2.5-1.5B-Instruct + LoRA, MCP tools on, 20 test requests. Full tables: [`evaluation/results_colab/system_report.md`](evaluation/results_colab/system_report.md).

| System | Constraints satisfied | Feasible plans | Grounding in sources | Latency (s) |
|---|---|---|---|---|
| **Full agent** (LoRA extractor + recommender + RAG + validator) | **1.00** | **1.00** | **0.94** | 6.9 |
| Plain LLM (same base model, no tools) | 0.10 | 0.00 | 0.53 | 29.3 |

* **Ablations.** Removing RAG drops grounding from 0.94 to 0.00 (paired bootstrap p < 0.001). Removing the recommender gives fewer stops per plan (−0.94, p = 0.017).
* **Re-planning** (21 events: rain, closed site, budget cut): only the affected day is rebuilt in 100% of cases, the event rule is respected 100% of the time, and 90% of the original stops are kept.
* **Extractor (LoRA ablation).** The fine-tuned extractor reaches ≥ 0.99 all-fields accuracy on the template test split. On 60 hand-written *hard* requests (typos, code-switching, missing fields) the best LoRA configurations score 0.78–0.79, below the keyword baseline (0.82). This is reported as a known limitation; see below.
* **Recommender (real Algerian users, DuksMaps, 5 seeds).** The two-tower model with full-softmax loss gets NDCG@10 0.148 ± 0.015. That beats content-cosine (+0.097, p < 0.001) and is on par with popularity (+0.009, p = 0.60).

## Layout (one file = one job, < 150 lines, every function documented)

| Folder | File | Job |
|---|---|---|
| root | `config.py` | paths, shared vocabulary, cost/time rules |
| `data/` | `sources/catalog_seed.json` | which real item (Wikidata / DuksMaps / OpenStreetMap) each place id points to; no values |
| | `fetch_sources.py` | downloads DuksMaps, Wikidata, Wikipedia summaries and OSM tags into `data/raw/` (cached) |
| | `build_catalog.py` | merges the raw sources into `attractions.json`, with the source of every field |
| | `build_docs.py` | checks the catalog, writes `data/docs/<id>.txt` (RAG knowledge base) from sourced text only |
| | `generate_requests.py` | 1,500 multilingual requests + gold JSON, 80/10/10 split, `test_review.csv` for hand checks |
| | `paraphrase_requests.py` | (GPU) rewrites requests with Qwen2.5-7B so they are less template-like |
| | `prepare_interactions.py` | Yelp -> `interactions.csv` / `items.csv` (restaurants, museums, landmarks, parks...) |
| `training/` | `fine_tune_extractor.py` | QLoRA fine-tuning of Qwen2.5-1.5B-Instruct (`--r`, `--target qv/attn/all`, `--train_frac`, `--seed`) |
| | `lora_ablation.py` | (GPU) rank / target modules / data size / seeds, each scored on the split and the hard set |
| | `eval_extractor.py` | base vs LoRA vs keyword baseline: JSON validity, field accuracy, F1 per field (`--test` any file) |
| | `features.py` | shared item format: category one-hot (5) + price level (1) + multilingual MiniLM embedding (384); `prototype_profile` for inference |
| | `two_tower.py`, `reco_data.py`, `train_recommender.py` | two-tower model; Yelp data/profiles/negatives, training + Recall@10/NDCG@10 vs popularity |
| | `train_reco_duksmaps.py` | two-tower on real Algerian likes: BCE vs full-softmax loss, 5 seeds, paired bootstrap vs popularity |
| | `score_algeria.py` | ranks the Algerian catalog for sample profiles (sanity check) |
| `agent/` | `tools.py`, `mcp_server.py`, `mcp_client.py` | get_weather (Open-Meteo), get_distance (haversine), get_attraction; FastMCP server + client |
| | `rag_kb.py` | Chroma index + `search(query, k=3)` |
| | `validator.py` | budget, opening hours, overlaps, <= 10 h per day, one area per day, unknown ids |
| | `extractor.py`, `recommender.py`, `planner.py`, `scheduler.py` | node components; planner `select` mode = LLM picks places under constrained decoding |
| | `replan.py` | `replan(plan, event)`: rain / closed site / budget cut, rebuilds only the affected day |
| | `graph.py` | LangGraph workflow (`run_agent`) |
| `app/` | `api.py` | FastAPI backend: `POST /api/plan`, `POST /api/replan`, `GET /api/health`; serves the React build |
| `web/` | `src/` (React + Vite) | Web demo: request in 4 languages, ablation switches, day-by-day plan, Leaflet map, event re-planning |
| `evaluation/` | `test_requests.json` | 20 hand-written requests with gold preferences (template-like) |
| | `hard_requests.json` | 60 free-form requests: typos, code-switching, centimes budgets, missing fields (gold `null`), out-of-list cities |
| | `run_eval.py`, `plan_metrics.py`, `plain_llm.py` | full system vs plain LLM + ablations, `plan_mode` counts, bootstrap CIs, paired tests |
| | `eval_replan.py` | re-planning: locality vs the days the event affects, event rule, emptied-day rate, stops kept |
| | `eval_reco_algeria.py` | tests the trained recommender on real Algerian users (DuksMaps reviews) vs popularity |
| `tests/` | `test_*.py` | pytest unit tests (offline, no network): extractor, metrics, validator, scheduler, replan, planner, recommender |

## Run on Colab / Kaggle (T4 GPU)

```bash
git clone <repo> && cd <repo>          # or upload the folder
pip install -r requirements.txt
cp .env.example .env                    # add KAGGLE_USERNAME / KAGGLE_KEY

# 1. Data (catalog from open sources, see "Data sources" below)
python -m data.fetch_sources            # downloads into data/raw/ once; delete a file there to refresh it
python -m data.build_catalog            # writes data/attractions.json
python -m data.build_docs
python -m data.generate_requests        # then hand-check data/splits/test_review.csv
python -m data.paraphrase_requests      # optional but recommended (see "Known limits")

# 2. Extractor (about 20 min on a T4)
python -m training.fine_tune_extractor --r 16 --alpha 32 --lr 2e-4 --epochs 2 --batch 4 --grad_accum 2
python -m training.eval_extractor
python -m training.eval_extractor --test evaluation/hard_requests.json --out extractor_hard_metrics.json
python -m training.lora_ablation          # optional, ~2-3 h

# 3. Recommender (real Algerian likes; CPU is enough, ~2 min)
python -m training.train_reco_duksmaps --save
#    or the original Yelp transfer setup:
kaggle datasets download -d yelp-dataset/yelp-dataset -p yelp --unzip
python -m data.prepare_interactions --yelp_dir yelp --city Philadelphia
python -m training.train_recommender --sweep    # 16 configs, best one picked on validation
python -m training.score_algeria

# 4. Agent, evaluation, demo
python -m agent.rag_kb                  # builds Chroma + test queries
python -m evaluation.run_eval           # writes evaluation/results/system_report.md
python -m evaluation.eval_replan
python -m evaluation.eval_reco_algeria  # real Algerian users; needs training/recommender.pth for the two-tower row
cd web && npm install && npm run build && cd ..   # builds web/dist (once, or after changing the UI)
uvicorn app.api:app --port 8501        # open http://localhost:8501 ; LLM_BACKEND=rule for an offline run
# UI development with hot reload: uvicorn as above, then `cd web && npm run dev` (http://localhost:5173)
python -m pytest tests -q               # unit tests
```

Always run scripts from the project root with `python -m ...` so the imports resolve.

## Offline mode (no GPU)

`LLM_BACKEND=rule` swaps the LLM for a keyword extractor and a scripted tool-using planner. The whole graph, the MCP tools, the validator, re-planning, the app and the evaluation scripts all run on a laptop. Results from this mode are **pipeline tests, not report numbers**. The scripted planner respects the constraints by construction, so offline the validator ablation shows no effect.

## Data sources

No value in the catalog is typed by hand. `data/attractions.json` is rebuilt from these sources, and each record's `sources` field names where every value came from:

| Source | License | Used for |
|---|---|---|
| [DuksMaps dataset](https://www.kaggle.com/datasets/aymenkhellaf/duksmaps-dataset) (Kaggle, collected from app.duksmaps.com) | MIT, as published by the uploader | places in the 9 wilayas, coordinates, Arabic/Darija descriptions, ratings, visitor reviews; real users for `eval_reco_algeria.py` |
| [Wikidata](https://www.wikidata.org) | CC0 | names, coordinates, short descriptions |
| [Wikipedia](https://www.wikipedia.org) page summaries | CC BY-SA 4.0 (attribute in the report) | description text used in the RAG fact sheets |
| [OpenStreetMap](https://www.openstreetmap.org) via Overpass | ODbL (attribute "© OpenStreetMap contributors") | opening hours and fees where mapped; real restaurants for the food entries |
| Yelp Open Dataset (Kaggle) | Yelp dataset terms | recommender training interactions (unchanged) |

What open data does **not** have, and how the code handles it:

- **Opening hours and admission prices** are missing for most places (OSM has opening hours for only about 25 attractions in all of Algeria). They are stored as `null`, never estimated. The validator skips the hours check or counts the price as 0 for those stops, and `validator.unverified(plan)` lists them. The app and `plan_metrics` (`unknown_price_share`, `unknown_hours_share`) report them too.
- **Visit duration and indoor/outdoor** exist in no source, so they come from a documented rule by place kind (`config.ASSUMED_VISIT_HOURS`, `config.INDOOR_KINDS`). These are modelling assumptions, not data.
- `category` (the 5 interests) is our own classification, from the seed file or from DuksMaps category and name rules in `build_catalog.py`.
- Seed places with no open-data record at all are dropped by `build_catalog.py`, which prints them.
- The previous hand-written files are kept in `data/legacy_handwritten/` for comparison only. No code reads them.

## Cost model used by the validator

Known cost = sum over stops of (`price_dzd` × group size) + km between consecutive stops × 20 DZD. Unknown prices count as 0, so this is a lower bound. The 20 DZD/km rate is an assumption. Group sizes: solo 1, couple 2, friends 3, family 4. Accommodation is assumed to be booked separately.

## Known limitations

- Because most prices and hours are unknown, "constraint satisfied" means "satisfied for the facts we have". Report `unknown_price_share` and `unknown_hours_share` next to it.
- The default embedder is now `paraphrase-multilingual-MiniLM-L12-v2` (DuksMaps text is Arabic/Darija). Recommender checkpoints record their embedder and warn on a mismatch; the Chroma index rebuilds when it changes.
- The template data is easy: the keyword baseline scores 100% on it. Report extraction on `evaluation/hard_requests.json` (keyword baseline: 0.823 all-fields accuracy). The hard set was written by one person after reading the rules: add requests written by others.
- `score` in the two-tower uses sigmoid(scale × cosine) with a learnable scale. Unit-length vectors cap a plain dot product at sigmoid(1) = 0.73.
- Open-Meteo only forecasts about 16 days ahead. Later dates return an error and the planner assumes no rain.

## Author

**Islem Hammadou**, M2 Artificial Intelligence (Deep Learning module), Yahia Fares University of Médéa.
[LinkedIn](https://www.linkedin.com/in/islem-hammadou) · [Hugging Face](https://huggingface.co/islemhu) · [Portfolio](https://portfolio-hammadou-islem.vercel.app)

## License

Code: MIT (see `LICENSE`). Data keeps the license of each source listed in *Data sources*.
