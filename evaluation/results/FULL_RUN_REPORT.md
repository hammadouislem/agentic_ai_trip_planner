# Full run report: open-data catalog rebuild and offline evaluation

**Run date:** 2026-11-18, 19:47 to 20:01 (log: `evaluation/results/full_run.log`)
**Mode:** offline (`LLM_BACKEND=rule`, no GPU), MCP tools on, live weather from Open-Meteo.

## 1. Summary

- The attraction catalog no longer contains any hand-typed values. It is rebuilt from four open sources: DuksMaps, Wikidata, Wikipedia and OpenStreetMap. Every field records where it came from.
- The catalog grew from **48 to 130 places**. All 48 original places were matched to a real record, and **82 real places** were added from the DuksMaps dataset.
- Open data has almost **no opening hours (4 of 130) and no admission prices (0 of 130)**. These are now stored as unknown instead of invented. The consequence: in this run the budget check only covers transport cost, and the hours check covers about 5% of planned stops.
- Every pipeline step ran without errors. All 20 test requests produced valid, feasible plans, and all 20 re-planning events were handled correctly.
- The GPU and training steps (LoRA extractor, LLM planner, two-tower training) **did not run** on this machine, so the LLM-based numbers in this report are not final report numbers.

## 2. What ran

| Step | Command | Result | Time |
|---|---|---|---|
| Fetch open sources | `python -m data.fetch_sources` | DuksMaps 366 places, Wikidata 34 items, Wikipedia 34 summaries, OSM 30 linked elements + 112 candidates | 719 s* |
| Build catalog | `python -m data.build_catalog` | 130 places (48 seed + 82 DuksMaps), 0 dropped | 1 s |
| Build RAG fact sheets | `python -m data.build_docs` | 130 sheets in `data/docs/` | <1 s |
| RAG smoke test | `python -m agent.rag_kb` | ran, using the lexical fallback (Chroma not installed) | 3 s |
| System evaluation | `python -m evaluation.run_eval` | 20 requests × 5 systems | 91 s |
| Re-planning test | `python -m evaluation.eval_replan` | 20 events | 17 s |
| Recommender on Algerian users | `python -m evaluation.eval_reco_algeria` | 201 users, 366 places | 8 s |

\* Almost all of this time was spent retrying overloaded public Overpass (OSM) servers. The result is cached in `data/raw/`, so later runs skip it.

## 3. The data

### 3.1 Sources used

| Source | License | What it provides |
|---|---|---|
| [DuksMaps dataset](https://www.kaggle.com/datasets/aymenkhellaf/duksmaps-dataset) (Kaggle, collected from app.duksmaps.com) | MIT (as published by the uploader) | 82 new places, coordinates, Arabic/Darija descriptions, ratings, 6,054 visitor reviews |
| [Wikidata](https://www.wikidata.org) | CC0 | names and coordinates for 34 of the 48 seed places |
| [Wikipedia](https://www.wikipedia.org) page summaries | CC BY-SA 4.0 | description text for those 34 places |
| [OpenStreetMap](https://www.openstreetmap.org) | ODbL | opening hours (4 places), the "fee charged" flag (1 place), real restaurants for the 6 food entries, 7 places Wikidata does not cover |

The licensing of DuksMaps is a judgment call. The uploader labels the dataset MIT, but it was collected from the DuksMaps app, and the reviews were written by app users. Cite the source in the report.

### 3.2 What the catalog contains now

| | Count |
|---|---|
| Places | 130 (Algiers 26, Oran 23, Tipaza 16, Tlemcen 14, Constantine 12, Batna 11, Sétif 11, Ghardaïa 9, Djanet 8) |
| Categories | nature 71, culture 28, history 15, architecture 10, food 6 |
| With sourced opening hours | **4** (Bardo Museum, Cirta Museum, Timgad, one Ghardaïa restaurant) |
| With a sourced price | **0** |
| Fee charged, amount unknown | 1 (Ahmed Zabana Museum) |
| With real visitor reviews | 93 |
| With no description at all | 42 (DuksMaps places with an empty description) |

Visit duration and indoor/outdoor are not in any source. They come from a documented rule by place kind (`config.ASSUMED_VISIT_HOURS`, `config.INDOOR_KINDS`) and are marked as assumptions in each record's `sources`.

### 3.3 What the rebuild corrected

Comparing the rebuilt coordinates against the old hand-written ones:

- Most hand-written coordinates were close (0.1–2 km).
- **Royal Mausoleum of Mauretania was 12.8 km off**, and **Imedghassen (Medracen) was 8.0 km off**.
- The 6 "food" entries were generic ideas, not places ("Traditional Chaoui restaurant"). They are now real restaurants from OpenStreetMap, for example *Abu Sultan* (Batna), *Le Romana* (Tipaza) and *El Bey Restaurant* (Oran).

### 3.4 Data problems found in this run

| Problem | Effect | Suggested fix |
|---|---|---|
| `ghardaia_folk_museum` matched the **Planétarium de Ghardaïa**, which OSM tags as a museum | wrong place under that id | require a name match in the seed `find` rule, or drop the entry |
| `djanet_crafts_centre` matched **Musée Tassili**: a real museum, but not a crafts centre | the id no longer describes the place | rename the id to `musee_tassili` |
| `el_atteuf_mosque` is linked to *Mausolée Sidi Brahim* (flagged in the seed's `match_note`) | approximate match | keep it flagged, or drop it |
| Tassili n'Ajjer's Wikidata point is the **centre of the national park**, 131 km from Djanet | outside the recommender's 80 km radius, so it is never offered | use the DuksMaps "Tadrart Rouge" / "Oasis Ihrir" entries as the access points |
| Some OSM names are bilingual with a `;` separator ("Restaurant El Zaïm;مطعم الزعيم") | messy display only | keep the part before `;` in `build_catalog.py` |
| DuksMaps text is Arabic/Darija, but the embedding model (MiniLM) is English-only | weak RAG and recommender features for 82 places | switch to `paraphrase-multilingual-MiniLM-L12-v2` (requires retraining the recommender) |
| The category balance shifted heavily to nature (71 of 130, mostly beaches) | nature-heavy plans | expected from DuksMaps; could cap beaches per day |

## 4. Results

### 4.1 Extraction (20 hand-written test requests)

Extraction was done by the **keyword extractor**, because no LLM is available offline.

| JSON validity | all-fields accuracy | macro F1 | interests F1 |
|---|---|---|---|
| 1.000 | 0.990 | 0.997 | 0.986 |

These numbers say more about the test set than about the extractor. The test requests are close to the templates the keyword rules were written for, which the README already notes.

### 4.2 Full system vs ablations vs plain baseline

| system | constraints satisfied | interest match | grounding | stops | unknown price share | unknown hours share |
|---|---|---|---|---|---|---|
| full system | 1.00 | **0.671** | 0.855 | 8.3 | 1.00 | 0.95 |
| no recommender | 1.00 | 0.478 | 0.884 | 8.25 | 1.00 | 0.96 |
| no RAG | 1.00 | 0.671 | **0.000** | 8.3 | 1.00 | 0.95 |
| no validator | 1.00 | 0.671 | 0.855 | 8.3 | 1.00 | 0.95 |
| plain baseline | **0.10** | 0.544 | 0.000 | 8.6 | 1.00 | 0.94 |

How to read the table:

- **"Constraints satisfied" means "satisfied for the facts we have."** No planned stop had a known price (unknown price share = 1.0), so the budget check effectively only checked transport cost. About 95% of stops had no known hours, so the hours check skipped them. Put these two columns next to the satisfaction rate in the report.
- **The recommender helps.** Interest match is 0.671 with it versus 0.478 with random ranking. This is the *heuristic* ranker, because no two-tower model is trained yet.
- **The grounding gap for RAG is partly built in.** Without RAG, notes are empty, so grounding is 0. With RAG, notes are copied from the fact sheets, so grounding is high by construction.
- **The validator ablation shows no effect, as expected offline.** The scripted planner already respects the rules, so no plan needed a replan (0 replan loops in 20 requests).
- **The plain baseline fails 90% of the time** (travel overlaps, more than 10 hours a day, more than 60 km within a day). Offline, this baseline is a naive script, not an LLM.
- Two requests (t07, t17) got one empty day each: there were not enough nearby places that fit the rules.
- The plans used 100 of the 130 places, 53 of them new DuksMaps places.

### 4.3 Re-planning (20 events: rain, closed site)

| events | only the affected day changed | event rule respected |
|---|---|---|
| 20 | 1.00 | 1.00 |

A known caveat: for "site closed" events, the locality check in `eval_replan.py` passes by construction (`allowed = set(touched)`). Only the rain events really test locality.

### 4.4 Recommender on real Algerian users (new test)

The test uses 201 DuksMaps users who liked at least 3 places, holds out one liked place per user, and ranks all 366 places.

| system | Recall@10 | NDCG@10 |
|---|---|---|
| popularity | **0.234** | 0.142 |
| random | 0.055 | 0.028 |
| content cosine / two-tower | not run (see section 5) | |

Popularity is a strong baseline on this data. The Yelp-trained two-tower has to beat **0.234** to show that the transfer to Algeria works.

### 4.5 RAG (lexical fallback)

Chroma and sentence-transformers are not installed here, so retrieval used word overlap. It answered "opening hours of Timgad" correctly, from OSM. It answered "where to eat seafood in Algiers" **badly**, returning Djemila and the Bardo Museum, because no fact sheet mentions seafood and word overlap cannot match meaning. Run it with Chroma before quoting any RAG results.

### 4.6 Live tools

- Weather came from Open-Meteo through the MCP server. For example, Algiers on 2026-11-20: 21.9 °C, no rain.
- All tool calls were valid (tool-call accuracy 1.0).

## 5. What did not run, and why

| Step | Why | Needed |
|---|---|---|
| LoRA fine-tuning, `eval_extractor`, LLM ReAct planner, LLM plain baseline | no GPU on this machine | Colab/Kaggle T4 |
| Yelp preparation + `train_recommender` | no Yelp data and no Kaggle credentials (`.env` missing) | Kaggle key, then the README step 3 |
| Two-tower and content rows in 4.4 | no `training/recommender.pth`; `sentence-transformers` not installed in `.venv` | `pip install sentence-transformers`, then train |
| Chroma RAG | `chromadb` not installed in `.venv` | `pip install chromadb` |
| `paraphrase_requests` | needs a GPU | optional |

## 6. Recommended next steps (in order)

1. **Run the GPU steps on Colab** (README steps 2–4). Then re-run `run_eval` and `eval_reco_algeria` for the real LLM and two-tower numbers.
2. **Fix the two wrong museum matches** (3.4) and re-run `build_catalog` and `build_docs`.
3. **Report the unknown-price and unknown-hours shares** with every constraint metric.
4. **Fix the bugs found in the earlier code review that are still open:**
   - `extractor.clean()` crashes on string numbers like `"3 days"`.
   - The destination city is not mapped to a known city.
   - The keyword `"mak"` matches "make".
   - Closed-site events can match the wrong place when two ids share a prefix (`timgad` / `timgad_museum`).
5. Consider a **multilingual embedding model** for the Arabic/Darija DuksMaps text.

## 7. Files changed or created in this work

| File | Change |
|---|---|
| `data/sources/catalog_seed.json` | new: links each of the 48 ids to a Wikidata, DuksMaps or OSM record (no values) |
| `data/fetch_sources.py` | new: downloads and caches the sources into `data/raw/` |
| `data/build_catalog.py` | new: builds `data/attractions.json` with per-field sources |
| `data/build_docs.py` | rewritten: fact sheets from sourced text only; deletes sheets of removed places |
| `data/attractions.json`, `data/docs/*.txt` | regenerated (130 places) |
| `data/legacy_handwritten/` | the old hand-written `attractions.json` and `place_notes.json`, kept for comparison; no code reads them |
| `config.py` | source paths, `ASSUMED_VISIT_HOURS`, `INDOOR_KINDS` |
| `agent/validator.py` | unknown hours and prices are skipped, not invented; new `unverified(plan)` |
| `agent/scheduler.py`, `agent/planner.py`, `agent/replan.py`, `training/features.py` | handle null price and hours |
| `agent/rag_kb.py` | rebuilds the Chroma index when the docs' content changes (stale-index bug fixed) |
| `app/app.py` | shows "unknown" values and lists the unchecked stops |
| `evaluation/plan_metrics.py`, `evaluation/run_eval.py` | new `unknown_price_share` and `unknown_hours_share` columns |
| `evaluation/eval_reco_algeria.py` | new: recommender test on real Algerian users |
| `README.md` | data sources, licenses and limits |

## 8. How to reproduce

```bash
export LLM_BACKEND=rule            # offline; omit on a GPU machine
python -m data.fetch_sources       # skips files already cached in data/raw/
python -m data.build_catalog
python -m data.build_docs
python -m evaluation.run_eval
python -m evaluation.eval_replan
python -m evaluation.eval_reco_algeria
```

## 9. Colab GPU run with the real models (2026-11-19, T4)

All the steps in section 5 have now run on Colab (`LLM_BACKEND=hf`). The output files are in `MyDrive/trip_planner_run/files/evaluation/results/`.

### 9.1 Extractor (150 test requests from the splits)

| system | all-fields acc. | ar | darija | en | fr |
|---|---|---|---|---|---|
| base Qwen2.5-1.5B | 0.803 | 0.686 | 0.459 | 0.995 | 0.929 |
| QLoRA (r=16, α=32, 2 epochs) | **0.995** | 1.000 | 0.970 | 1.000 | 1.000 |
| keyword rules | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- Fine-tuning fixes the base model's errors on Arabic and Darija. Examples: "qsentina" became "Santiago" and "stif" became "Stuttgart" without it.
- The keyword rules also score 1.0. This means the generated test requests are template-like. `RUN_PARAPHRASE=True` would make this test meaningful.

### 9.2 Recommender

- **Yelp sweep (16 configs):** the best setting is lr 1e-4, 20 epochs, batch 128, dim 32.
  - test Recall@10 = **0.132** and nDCG@10 = 0.079
  - popularity baseline: Recall@10 = 0.105 and nDCG@10 = 0.063
- **Real Algerian users (201 users, 366 items):**

  | system | Recall@10 | nDCG@10 |
  |---|---|---|
  | two-tower (Yelp-trained) | 0.020 | 0.010 |
  | content cosine | 0.050 | 0.026 |
  | random | 0.055 | 0.028 |
  | popularity | **0.229** | 0.138 |

  The Yelp model does not transfer to Algerian users: it does worse than random. Popularity, or training on the DuksMaps likes, is the better choice here.

### 9.3 Full system (20 requests)

| system | constraints met | ok_hours | grounding | tool-call acc. | latency (s) |
|---|---|---|---|---|---|
| full_system | 1.00 | 1.00 | 0.90 | 0.786 | 50.0 |
| no_recommender | 1.00 | 1.00 | 0.88 | 0.845 | 30.9 |
| no_rag | 1.00 | 1.00 | 0.00 | 0.953 | 23.7 |
| no_validator | 0.95 | 1.00 | 0.87 | 0.805 | 35.7 |
| plain_llm | **0.00** | 0.15 | 0.49 | – | 23.6 |

**Caveat:** in 79 of the 80 agent runs, `plan_mode` = `fallback`. The LLM ReAct loop returned no usable plan, so the scripted planner produced the itinerary. The constraint columns above therefore measure the scripted planner, not the LLM. Tool-call accuracy does measure the LLM's own calls.

Two planner bugs caused the failures. Both were found in this run.

1. **Wrong argument names.** The prompt had a single `get_distance` example, and the model copied `place_a`/`place_b` into every tool. This is fixed: the prompt now shows the real signature and one example per tool. This fix was in place for the run above.
2. **No final answer.** The model spent all 5 steps on `get_attraction` and never wrote a `Final Answer`. Each observation was a full 4.6 kB record. Fixed after the run:
   - Observations are compacted (4.6 kB → 0.24 kB).
   - The prompt allows at most 2 tool calls.
   - The model must answer when the step budget runs out.
   - Place names it writes are mapped back to ids.

   A replay on the T4 then produced a complete 2-day plan, but with names instead of ids, which led to the name mapping.

**Next:** re-run `run_eval` and `eval_replan` on Colab with the current `agent/planner.py`, and read `plan_mode`. To do this, delete `run_eval` and `eval_replan` from `done.json` first.

### 9.4 Re-planning

20 of 20 events (rain on day 2, a site closed) changed only the affected day and respected the rule.
