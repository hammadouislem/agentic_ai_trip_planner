# System evaluation

Run: `{"date": "2026-11-30T22:25:13", "python": "3.13.16", "llm_backend": "hf", "planner_mode": "select", "base_model": "Qwen/Qwen2.5-1.5B-Instruct", "use_mcp": true, "lora": true, "recommender": true, "start_date": null, "n_requests": 20, "n_seeds_random": 5}`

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
| full_system    |                    1   |          1 |           1 |       1    |             1   |             1    |            0.519 |       0.941 |                    1 |      4.9  |         0.2  |                   1   |                 0.982 |       6.926 |
| no_recommender |                    1   |          1 |           1 |       1    |             1   |             1    |            0.458 |       0.944 |                    1 |      3.96 |         0.41 |                   1   |                 0.966 |       1.966 |
| no_rag         |                    1   |          1 |           1 |       1    |             1   |             1    |            0.562 |       0     |                    1 |      4.25 |         0.75 |                   1   |                 0.977 |       1.669 |
| no_validator   |                    1   |          1 |           1 |       1    |             1   |             1    |            0.519 |       0.941 |                    1 |      4.9  |         0.2  |                   1   |                 0.982 |       2.069 |
| plain_llm      |                    0.1 |          0 |           1 |       0.15 |             0.5 |             0.65 |            0.333 |       0.528 |                  nan |      9.15 |         0.35 |                   0.9 |                 0.85  |      29.305 |

## 95% bootstrap CIs over requests

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| full_system | 1.000 [1.000, 1.000] | 0.519 [0.390, 0.652] | 0.941 [0.882, 0.986] | 4.900 [4.000, 5.950] |
| no_recommender | 1.000 [1.000, 1.000] | 0.457 [0.310, 0.604] | 0.944 [0.922, 0.965] | 3.960 [3.610, 4.310] |
| no_rag | 1.000 [1.000, 1.000] | 0.562 [0.424, 0.701] | 0.000 [0.000, 0.000] | 4.250 [3.650, 4.900] |
| no_validator | 1.000 [1.000, 1.000] | 0.519 [0.390, 0.652] | 0.941 [0.882, 0.986] | 4.900 [4.000, 5.950] |
| plain_llm | 0.100 [0.000, 0.250] | 0.333 [0.212, 0.461] | 0.528 [0.355, 0.706] | 9.150 [6.500, 12.000] |

## Full system minus each system (paired bootstrap; p = two-sided)

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| no_recommender | +0.000 [+0.000, +0.000] p=1.000 | +0.062 [-0.060, +0.174] p=0.299 | -0.003 [-0.062, +0.048] p=0.950 | +0.940 [+0.170, +1.800] p=0.017 |
| no_rag | +0.000 [+0.000, +0.000] p=1.000 | -0.042 [-0.101, +0.013] p=0.137 | +0.941 [+0.882, +0.986] p=0.000 | +0.650 [-0.050, +1.500] p=0.087 |
| no_validator | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 |
| plain_llm | +0.900 [+0.750, +1.000] p=0.000 | +0.186 [+0.038, +0.349] p=0.012 | +0.413 [+0.228, +0.591] p=0.000 | -4.250 [-7.650, -1.100] p=0.007 |

## Example successes
- **t01** (llm_select, 0 replans): [{"id": "imedghassen", "start": "09:00", "note": "Madghacen practical info: opening hours not available in open data; admission price not available in open data; outdoor archaeological site, plan about 2.5 hours."}, {"id": "cascade_inoughissen", "start": "13:15", "note": "Cascade Inoughissen practic
- **t02** (llm_select, 0 replans): [{"id": "monument_morts_constantine", "start": "09:00", "note": "Monument aux morts de Constantine visitor rating: 5/5 from 10 DuksMaps reviews."}, {"id": "cirta_museum", "start": "10:00", "note": "Cirta National Museum practical info: opening hours Su-Th 08:30-16:30; Fr 10:00-12:00, 14:00-20:00; Sa
- **t03** (llm_select, 0 replans): [{"id": "bardo_museum", "start": "09:00", "note": "Bardo National Museum practical info: opening hours Mo-Sa 09:00-17:00 (OpenStreetMap); admission price not available in open data; indoor museum, plan about 1.5 hours."}, {"id": "museum_moudjahid", "start": "10:45", "note": ""}, {"id": "port_sidi_fr

## Example failures
- plain_llm **t01** (plain_llm, 0 replans): Day 1: Timgad (timgad) planned 08:00-10:30 but open 09:00 - 17:00. / Day 1: lambaesis starts at 10:00 but you can only arrive at 11:08 after timgad. / Day 2: unknown attraction id 'goufii_balconies' (use ids from the catalog). / Day 2: unknown attraction id 'canon_mchounech' (use ids from the catalog). / Day 2: unknown attraction id 'tasriff' (use ids from the catalog). / Day 2: lac_mort starts at 17:00 but you can only arrive at 18:07 after batna_chakhchoukha. / Day 2: el_kantra starts at 18:00 but you can only arrive at 20:20 after lac_mort. / Day 2: cascade_inoughissen starts at 20:00 but you can only arrive at 22:29 after el_kantra. / Day 2: el_gasaa starts at 21:00 but you can only arrive at 23:37 after cascade_inoughissen. / Day 2: condorsi starts at 22:00 but you can only arrive at 23:55 after el_gasaa. / Day 2: parc_national_belezma starts at 08:00 but you can only arrive at 24:52 after condorsi. / Day 2: parc_chilia starts at 12:00 but you can only arrive at 15:02 after grotte_ifri_nsala. / Day 2: grillades starts at 15:00 but you can only arrive at 19:04 after sommet_ras_keltoum. / Day 2: sebkha starts at 16:00 but you can only arrive at 17:27 after grillades. / Day 2: parc_d_attractions starts at 17:00 but you can only arrive at 18:51 after sebkha. / Day 2: mont_guerioune starts at 18:00 but you can only arrive at 20:50 after parc_d_attractions. / Day 2: hammam_el_sokhna starts at 19:00 but you can only arrive at 21:15 after mont_guerioune. / Day 2: ['lac_mort', 'el_kantra', 'mont_guerioune', 'hammam_el_sokhna'] are more than 60 km from imedghassen; keep one area per day. / Day 2: 34.8 h of visits + 18.3 h of travel exceeds 10 h; remove a stop.
- plain_llm **t02** (plain_llm, 0 replans): Day 3: sebkha starts at 11:00 but you can only arrive at 11:47 after monument_morts_constantine. / Day 3: ['sebkha'] are more than 60 km from monument_morts_constantine; keep one area per day.
- plain_llm **t03** (plain_llm, 0 replans): Day 1: ketchaoua_mosque starts at 09:30 but you can only arrive at 10:31 after casbah_algiers. / Day 3: bardo_museum starts at 10:00 but you can only arrive at 10:35 after museum_moudjahid. / Day 4: unknown attraction id 'port_sali' (use ids from the catalog).