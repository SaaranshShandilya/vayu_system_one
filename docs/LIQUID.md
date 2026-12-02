# Liquid AI decision models (d1) in VayuChat

Branch `liquid` tries Liquid AI's d1 decision models as VayuChat's System One
router, online (Liquid's hosted API) and offline (open weights on llama.cpp).
It starts from the offline build (`docs/OFFLINE.md`); the router code works
unchanged for both Liquid and Perplexity because both speak the same
`/v1/systemone` protocol.

## Results, 30 Nov 2026

Router alone, on the 144 eval questions (`scripts/eval_decision_router.py`),
confidence threshold 0.7, city spellings normalised:

| Decision model | Where | Planned | Right | Median per question |
| --- | --- | ---: | ---: | ---: |
| Liquid d1.2-ultra | Liquid API | 101 | 101 | 0.6 s |
| Liquid d1.2 | Liquid API | 83 | 83 | 0.6 s |
| Liquid d1-2B, Q8_0 | this laptop (RTX 4060) | 34 | 32 | 0.8 s |
| Liquid d1-omni-600M, Q8_0 | this laptop | 3 | 2 | 0.5 s |
| *Perplexity pplx-decider-v1.3 (27B), 25 Nov* | *OpenRouter* | *114* | *114* | *0.9 s* |
| *Perplexity pplx-decider-flash-v1.3 (4.5B)* | *this laptop* | *90* | *88* | *4.6 s* |

At a lower threshold the hosted models stay exact (d1.2: 101/101 at 0.5;
d1.2-ultra: 104/104 at 0.6), but d1-2B does not (49/56 at 0.6), so keep 0.7
for it.

Full pipeline on the 105 practical questions (`scripts/run_practical_evals.py`):

| Pipeline | Right | Decider part | Language-model part | Decider spend |
| --- | ---: | --- | --- | ---: |
| Online: d1.2-ultra + Gemini 3.5 Flash-Lite | 92 | 73 planned, all right (2 are city spellings the scorer counts wrong) | 32: 21 right, 8 Gemini timeouts (free quota), 2 refused, 1 wrong | US$0.026 |
| Offline: d1-2B + Granite 4.2 3B | 60 | 31 planned: 27 right, 2 city spellings, 2 wrong | 74: 33 right, 26 refused, 15 wrong | none |
| *Offline: pplx-decider-flash + Granite 4.2 3B* | *81* | *71: 67 right* | *34: 14 right* | *none* |

Reading: Liquid's hosted d1.2-ultra is as accurate as Perplexity's 27B on the
questions it plans and nearly as broad. Liquid's open d1-2B is fast but plans
too few questions, so offline the Perplexity Flash model remains the better
router on an 8 GB GPU. d1-omni-600M is not suited to this task.

## Decision model only (no language model), 1 December 2026

`SYSTEM_ONE_ONLY=on` runs VayuChat with a Liquid decision model and nothing
else: `backend/system_one.py` plans every question (an analysis, a clarifying
question with options, or a refusal) and the answer is the verified result
template. No Gemini, no Granite, no language model of any kind.

What changed against the router above, each measured on the eval questions:

- **Short, contrastive function descriptions** (`TOOL_MENU`): d1-2B picked the
  right function for 103 of 144 questions with the full tool descriptions, 121
  with these, and the request is six times faster. A family-then-function
  hierarchy was worse (110).
- **d1-3B instead of d1-2B**: the same accuracy on the function choice but much
  better calibrated (100 of 114 right at confidence 0.8 or more, against 62 of
  68). Averaging the two models did not help.
- **Narrow yes/no facts plus code rules** in the same request: particular days
  go to `station_days`, the future to the CAMS functions, weather to the WRF
  functions; a foreign place, CO2, health data or an instruction to ignore the
  rules is refused or clarified. One broad "is this unsupported?" question was
  answered yes for 103 of 144 questions, so each fact is a concrete question.
- **Concrete yes/no questions in place of "..., or not stated" choices** for how
  days combine (total, peak, animation), share or count of days, and the kind
  of context factor; consistency rules for change filters and order.
- **Hard evidence narrows the choice**: functions the code cannot build from the
  question (one city for a several-city function) or that the app's plan check
  rejects (no map for a map question) drop out before the confidence is taken.
- **Compound questions** get one extra small request naming the first analysis
  ("Besides X, which other analysis..."): in one pass d1-3B mostly named the
  first analysis again.
- Forecast windows "this week" and "next N days", and a strict near-match for
  misspelt places ("Dehli").

Results (`scripts/eval_system_one.py`; right / asked or refused / wrong, where
"asked" means a clarifying question or refusal where an analysis was expected):

| Model | Tuning set (144) | Held-out set (52) | Median request |
| --- | --- | --- | ---: |
| d1-3B Q8_0 | 140 / 0 / 4 | **45 / 5 / 2** | 1.6 s |
| d1-2B Q8_0 | 120 / 11 / 13 | 41 / 7 / 4 | 0.5 s |

The tuning set is the 144 questions the rules were developed on; the held-out
set (`evals/system_one_holdout.py`) was written before any model saw it and
nothing was tuned on it, so 45 of 52 (87%) is the figure to quote. For
comparison, the online pipeline (d1.2-ultra + Gemini) got 92 of 105 practical
questions right (88%). Two held-out asks are the app's own plan check at work
(a wrong pollutant caught; "FY 2020-21" read as 2020 to 2023).

Run it with `D:\vayu_jev\offline_runtime\start-vayuchat-system-one.ps1`
(settings in `vayuchat-system-one.env`), or set `SYSTEM_ONE_ONLY=on`,
`DECISION_ROUTER_URL` and `DECISION_ROUTER_MODEL` with a llama.cpp server
started as below with `d1-3B-Q8_0.gguf` (2.9 GB, in
`offline_runtime\models\d1-3B\`, SHA256 checked). Score a model:

```sh
python scripts/eval_system_one.py --base-url http://127.0.0.1:8082 --model d1-3B
python scripts/eval_system_one.py --base-url http://127.0.0.1:8082 --model d1-3B --holdout
python scripts/eval_system_one.py --replay outputs/evals/system_one/d1-3B.json   # re-score, no requests
```

Limits: answers are templates (no narrative); a question needing two time
windows or a comparison the functions do not offer gets a clarifying question;
the held-out set is small, so add questions before trusting a change of a few
points.

## Running it

Hosted (online), with a key from console.liquid.ai in `.env` as
`LIQUID_API_KEY`, `LIQUID_FM_KEY` or `DECISION_ROUTER_API_KEY`:

```sh
DECISION_ROUTER=on
DECISION_ROUTER_URL=https://api.liquid.ai/decisions
DECISION_ROUTER_MODEL=d1.2-ultra        # or d1.2 (default for this URL)
```

The router counts what Liquid reports it charged (`spent_usd` in
`/api/keys`); the OpenRouter rule that turns the router off when a request
costs money applies only to OpenRouter. Offline mode refuses this URL.

Local (offline), llama.cpp b11960 or later:

```sh
llama-server -m d1-2B-Q8_0.gguf --port 8081 -ngl 99 -np 1 -c 8192 -b 8192 -ub 8192 --cache-ram 0
DECISION_ROUTER=on
DECISION_ROUTER_URL=http://127.0.0.1:8081
DECISION_ROUTER_MODEL=d1-2B
```

Score a model: `python scripts/eval_decision_router.py --base-url <url> --model <name> --all`.

## Licence

Liquid's open weights use the LFM Open License v1.0: commercial use is
licensed only for organisations under US$10 million annual revenue, with an
exception for non-profit and research use. Check it before any government
deployment. The hosted API is under Liquid's terms of service. Perplexity's
Decider is Apache 2.0.

## Files

- Models: `D:\vayu_jev\offline_runtime\models\liquid-d1\` (SHA256 checked
  against Hugging Face).
- Raw answers and reports: `outputs/evals/decisions/liquid-*.json`,
  `local-d1-*.json`, `outputs/evals/liquid-online-pipeline/`,
  `outputs/evals/liquid-offline-pipeline/`.
