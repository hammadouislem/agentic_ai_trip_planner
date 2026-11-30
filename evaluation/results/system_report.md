# System evaluation

Run: `{"date": "2026-11-21T13:45:02", "python": "3.14.7", "llm_backend": "rule", "planner_mode": "select", "base_model": "Qwen/Qwen2.5-1.5B-Instruct", "use_mcp": true, "lora": false, "recommender": true, "start_date": null, "n_requests": 20, "n_seeds_random": 5}`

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
| interests_accuracy | 0.950 |
| interests_f1 | 0.986 |
| group_accuracy | 1.000 |
| group_f1 | 1.000 |
| all_fields_accuracy | 0.990 |
| macro_f1 | 0.997 |

## Who wrote the plans (plan_mode counts)

`fallback` = the LLM produced no usable plan and the scripted planner wrote it; constraint metrics of those rows measure the scripted planner, not the LLM.

| system         |   naive_offline |   scripted |
|:---------------|----------------:|-----------:|
| full_system    |               0 |         20 |
| no_recommender |               0 |        100 |
| no_rag         |               0 |         20 |
| no_validator   |               0 |         20 |
| plain_llm      |              20 |          0 |

## Full system vs plain LLM and ablations (means over requests)

| system         |   constraint_satisfied |   feasible |   ok_budget |   ok_hours |   ok_daily_time |   ok_unknown_ids |   interest_match |   grounding |   tool_call_accuracy |   n_stops |   empty_days |   unknown_price_share |   unknown_hours_share |   latency_s |
|:---------------|-----------------------:|-----------:|------------:|-----------:|----------------:|-----------------:|-----------------:|------------:|---------------------:|----------:|-------------:|----------------------:|----------------------:|------------:|
| full_system    |                    1   |        1   |           1 |        1   |            1    |                1 |            0.49  |       0.896 |                    1 |      7.6  |         0.2  |                     1 |                 0.972 |       4.542 |
| no_recommender |                    1   |        1   |           1 |        1   |            1    |                1 |            0.459 |       0.902 |                    1 |      7.45 |         0.26 |                     1 |                 0.962 |       2.402 |
| no_rag         |                    1   |        1   |           1 |        1   |            1    |                1 |            0.49  |       0     |                    1 |      7.6  |         0.2  |                     1 |                 0.972 |       2.16  |
| no_validator   |                    1   |        1   |           1 |        1   |            1    |                1 |            0.49  |       0.896 |                    1 |      7.6  |         0.2  |                     1 |                 0.972 |       1.921 |
| plain_llm      |                    0.1 |        0.1 |           1 |        0.1 |            0.45 |                1 |            0.544 |       0     |                  nan |      8.6  |         0.1  |                     1 |                 0.942 |       0     |

## 95% bootstrap CIs over requests

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| full_system | 1.000 [1.000, 1.000] | 0.490 [0.362, 0.613] | 0.896 [0.849, 0.942] | 7.600 [6.650, 8.550] |
| no_recommender | 1.000 [1.000, 1.000] | 0.459 [0.337, 0.579] | 0.902 [0.861, 0.938] | 7.450 [6.550, 8.370] |
| no_rag | 1.000 [1.000, 1.000] | 0.490 [0.362, 0.613] | 0.000 [0.000, 0.000] | 7.600 [6.650, 8.550] |
| no_validator | 1.000 [1.000, 1.000] | 0.490 [0.362, 0.613] | 0.896 [0.849, 0.942] | 7.600 [6.650, 8.550] |
| plain_llm | 0.100 [0.000, 0.250] | 0.544 [0.461, 0.628] | 0.000 [0.000, 0.000] | 8.600 [7.250, 10.000] |

## Full system minus each system (paired bootstrap; p = two-sided)

| system | constraint_satisfied | interest_match | grounding | n_stops |
|---|---|---|---|---|
| no_recommender | +0.000 [+0.000, +0.000] p=1.000 | +0.031 [-0.017, +0.077] p=0.209 | -0.005 [-0.030, +0.019] p=0.684 | +0.150 [-0.220, +0.500] p=0.424 |
| no_rag | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.896 [+0.849, +0.942] p=0.000 | +0.000 [+0.000, +0.000] p=1.000 |
| no_validator | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 | +0.000 [+0.000, +0.000] p=1.000 |
| plain_llm | +0.900 [+0.750, +1.000] p=0.000 | -0.054 [-0.152, +0.039] p=0.251 | +0.896 [+0.849, +0.942] p=0.000 | -1.000 [-1.750, -0.250] p=0.014 |

## Example successes
- **t01** (scripted, 0 replans): [{"id": "condorsi", "start": "09:00", "note": "Condorsi (Batna): مكان عائلي للراحة و الاستجمام"}, {"id": "parc_national_belezma", "start": "12:00", "note": "Parc National Belezma (Batna): امشي مع البيست و تبع المابس و اسطالي وين يهوالك"}, {"id": "batna_chakhchoukha", "start": "14:15", "note": "Abu S
- **t02** (scripted, 0 replans): [{"id": "monument_morts_constantine", "start": "09:00", "note": "Monument aux morts de Constantine (Constantine): Le monument aux morts de Constantine a été réalisé en hommage aux enfants de la ville morts durant la Première Guerre mondiale (1914-1918)."}, {"id": "ahmed_bey_palace", "start": "10:00"
- **t03** (scripted, 0 replans): [{"id": "miramar", "start": "09:00", "note": "Miramar (Algiers): شاطئ الطفولة ♥️"}, {"id": "la_casrole", "start": "12:15", "note": "La Casrole (Algiers):"}, {"id": "port_sidi_fredj", "start": "16:00", "note": "Port Sidi Fredj (Algiers):"}]

## Example failures
- plain_llm **t01** (naive_offline, 0 replans): Day 1: timgad_museum starts at 11:00 but you can only arrive at 11:31 after timgad. / Day 2: ghoufi_balconies starts at 11:00 but you can only arrive at 14:01 after imedghassen. / Day 2: batna_chakhchoukha starts at 14:00 but you can only arrive at 15:50 after ghoufi_balconies. / Day 2: ['ghoufi_balconies'] are more than 60 km from imedghassen; keep one area per day. / Day 2: 6.8 h of visits + 4.3 h of travel exceeds 10 h; remove a stop.
- plain_llm **t02** (naive_offline, 0 replans): Day 3: djemila starts at 11:00 but you can only arrive at 14:31 after imedghassen. / Day 3: ['djemila', 'djemila_museum'] are more than 60 km from imedghassen; keep one area per day.
- plain_llm **t03** (naive_offline, 0 replans): Day 1: ketchaoua_mosque starts at 11:00 but you can only arrive at 11:31 after casbah_algiers. / Day 4: tipasa_ruins starts at 11:00 but you can only arrive at 12:11 after pecherie_algiers.