# System evaluation

Run: `{"date": "2026-11-21T14:43:13", "python": "3.13.16", "llm_backend": "hf", "planner_mode": "select", "base_model": "Qwen/Qwen2.5-1.5B-Instruct", "use_mcp": true, "lora": true, "recommender": true, "start_date": null, "n_requests": 20, "n_seeds_random": 5}`

## Extraction on the test requests

| metric | value |
|---|---|
| json_validity | 1.000 |
| destination_accuracy | 1.000 |
| destination_f1 | 1.000 |
| days_accuracy | 1.000 |
| days_f1 | 1.000 |
| budget_dzd_accuracy | 1.000 |
| budget_dzd_f1 | 1.000 |
| interests_accuracy | 1.000 |
| interests_f1 | 1.000 |
| group_accuracy | 1.000 |
| group_f1 | 1.000 |
| all_fields_accuracy | 1.000 |
| macro_f1 | 1.000 |

## Who wrote the plans (plan_mode counts)

`fallback` = the LLM produced no usable plan and the scripted planner wrote it; constraint metrics of those rows measure the scripted planner, not the LLM.

| system         |   llm_select |   plain_llm |
|:---------------|-------------:|------------:|
| full_system    |           20 |           0 |
| no_recommender |          100 |           0 |
| no_rag         |           20 |           0 |
| no_validator   |           20 |           0 |
| plain_llm      |            0 |          20 |

## Full system vs plain LLM and ablations (means over requests)

| system         |   constraint_satisfied |   feasible |   ok_budget |   ok_hours |   ok_daily_time |   ok_unknown_ids |   interest_match |   grounding |   tool_call_accuracy |   n_stops |   empty_days |   unknown_price_share |   unknown_hours_share |   latency_s |
|:---------------|-----------------------:|-----------:|------------:|-----------:|----------------:|-----------------:|-----------------:|------------:|---------------------:|----------:|-------------:|----------------------:|----------------------:|------------:|
| full_system    |                      1 |          1 |           1 |       1    |             1   |              1   |            0.539 |       0.949 |                    1 |      5.15 |         0.4  |                     1 |                 0.951 |       6.6   |
| no_recommender |                      1 |          1 |           1 |       1    |             1   |              1   |            0.521 |       0.95  |                    1 |      4.15 |         0.52 |                     1 |                 0.956 |       1.877 |
| no_rag         |                      1 |          1 |           1 |       1    |             1   |              1   |            0.595 |       0     |                    1 |      5.2  |         0.65 |                     1 |                 0.962 |       1.755 |
| no_validator   |                      1 |          1 |           1 |       1    |             1   |              1   |            0.539 |       0.949 |                    1 |      5.15 |         0.4  |                     1 |                 0.951 |       2.209 |
| plain_llm      |                      0 |          0 |           1 |       0.15 |             0.4 |              0.7 |            0.468 |       0.536 |                  nan |      9.75 |         0    |                     1 |                 0.954 |      24.399 |

## 95% bootstrap CIs over requests

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| full_system | 1.000 [1.000, 1.000] | 0.539 [0.411, 0.661] | 0.949 [0.904, 0.986] | 5.150 [4.250, 6.100] |
| no_recommender | 1.000 [1.000, 1.000] | 0.521 [0.401, 0.638] | 0.950 [0.923, 0.974] | 4.150 [3.720, 4.600] |
| no_rag | 1.000 [1.000, 1.000] | 0.595 [0.458, 0.727] | 0.000 [0.000, 0.000] | 5.200 [4.350, 6.050] |
| no_validator | 1.000 [1.000, 1.000] | 0.539 [0.411, 0.661] | 0.949 [0.904, 0.986] | 5.150 [4.250, 6.100] |
| plain_llm | 0.000 [0.000, 0.000] | 0.468 [0.339, 0.602] | 0.536 [0.378, 0.697] | 9.750 [8.000, 11.700] |

## Full system minus each system (paired bootstrap; p = two-sided)

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| no_recommender | +0.000 [+0.000, +0.000] p=1.000 | +0.018 [-0.090, +0.118] p=0.711 | -0.001 [-0.054, +0.047] p=0.977 | +1.000 [+0.290, +1.720] p=0.003 |
| no_rag | +0.000 [+0.000, +0.000] p=1.000 | -0.056 [-0.123, +0.000] p=0.052 | +0.949 [+0.904, +0.986] p=0.000 | -0.050 [-0.700, +0.550] p=0.947 |
| no_validator | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 |
| plain_llm | +1.000 [+1.000, +1.000] p=0.000 | +0.071 [-0.054, +0.200] p=0.287 | +0.413 [+0.241, +0.577] p=0.000 | -4.600 [-6.700, -2.750] p=0.000 |

## Example successes
- **t01** (llm_select, 0 replans): [{"id": "imedghassen", "start": "09:00", "note": "Madghacen practical info: opening hours not available in open data; admission price not available in open data; outdoor archaeological site, plan about 2.5 hours."}]
- **t02** (llm_select, 0 replans): [{"id": "sidi_mcid_bridge", "start": "09:00", "note": "Pont Sidi M'Cid (Constantine): Sidi M'Cid Bridge is a 164-metre-long (538 ft) suspension bridge across the Rhumel River in Constantine, Algeria. It was opened to traffic in April 1912 and until 1929 was the highest bridge in the world at 175 m (
- **t03** (llm_select, 0 replans): [{"id": "maqam_echahid", "start": "09:00", "note": "Martyrs Memorial practical info: opening hours not available in open data; admission price not available in open data; outdoor monument, plan about 0.75 hours."}, {"id": "miramar", "start": "10:15", "note": "Miramar practical info: opening hours no

## Example failures
- plain_llm **t01** (plain_llm, 0 replans): Day 1: Timgad (timgad) planned 08:00-10:30 but open 09:00 - 17:00. / Day 1: lambaesis starts at 10:00 but you can only arrive at 11:08 after timgad. / Day 2: ghoufi_balconies starts at 11:00 but you can only arrive at 14:01 after imedghassen. / Day 2: batna_chakhchoukha starts at 14:00 but you can only arrive at 15:50 after ghoufi_balconies. / Day 2: tasrift starts at 16:00 but you can only arrive at 17:49 after batna_chakhchoukha. / Day 2: el_gasaa starts at 17:00 but you can only arrive at 20:42 after tasrift. / Day 2: condorsi starts at 18:00 but you can only arrive at 19:55 after el_gasaa. / Day 2: parc_national_belezma starts at 09:00 but you can only arrive at 20:52 after condorsi. / Day 2: hammam_el_sokhna starts at 15:00 but you can only arrive at 15:32 after grotte_ifri_nsala. / Day 2: ['ghoufi_balconies', 'tasrift', 'hammam_el_sokhna'] are more than 60 km from imedghassen; keep one area per day. / Day 2: 20.8 h of visits + 12.0 h of travel exceeds 10 h; remove a stop.
- plain_llm **t02** (plain_llm, 0 replans): Day 3: imedghassen starts at 12:00 but you can only arrive at 13:40 after souika_constantine. / Day 3: djemila starts at 14:00 but you can only arrive at 17:31 after imedghassen. / Day 3: foret_chettaba starts at 16:00 but you can only arrive at 18:33 after djemila. / Day 3: parc_djbel_el_ouahch starts at 17:00 but you can only arrive at 19:11 after foret_chettaba. / Day 3: oued_el_rumel starts at 21:00 but you can only arrive at 21:23 after draa_naga. / Day 3: pont_mellah_slimane starts at 08:00 but you can only arrive at 23:02 after oued_el_rumel. / Day 3: ['imedghassen', 'djemila'] are more than 60 km from monument_morts_constantine; keep one area per day. / Day 3: 15.8 h of visits + 8.9 h of travel exceeds 10 h; remove a stop.
- plain_llm **t03** (plain_llm, 0 replans): Day 3: bardo_museum starts at 10:00 but you can only arrive at 10:35 after museum_moudjahid. / Day 4: el_hamdania starts at 08:00 but you can only arrive at 10:27 after djamaa_el_djazair. / Day 4: ['el_hamdania'] are more than 60 km from djamaa_el_djazair; keep one area per day.