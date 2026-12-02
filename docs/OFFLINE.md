# VayuChat on premises

This branch runs VayuChat with every model call on a server inside the
deployment. No question, result row or prompt is sent to Google, Anthropic,
OpenRouter or any other outside service.

It is the same pipeline as the hosted build, with each model replaced by an
open-weight one served on premises:

**Question → decision model (Perplexity's pplx-decider, System One) plans it
with typed decisions → if it is not confident, or the plan fails the plan
check, a language model plans it instead → VayuChat validates and runs
read-only DuckDB SQL → the language model words the answer from the verified
result.**

## What leaves the server: nothing

| Path | Hosted build | Offline build (`OFFLINE_MODE=on`) |
| --- | --- | --- |
| Decision model (System One) | pplx-decider-v1.3 via OpenRouter (optional) | pplx-decider (open weights) on llama.cpp's `/v1/systemone`, on the private network |
| Planning what the Decider leaves, and answer wording | Gemini API | OpenAI-compatible model server on the private network (vLLM, llama.cpp, Ollama, SGLang) |
| Station data refresh | OAQ every 6 h | Off; data is copied in (see *Data*) |
| Map tiles (browser) | Esri | None, or a self-hosted/government tile server |
| DuckDB extensions | May auto-download | Download disabled |
| Python packages | `requirements.txt` (includes `google-genai`) | `requirements-offline.txt` (no hosted-model SDK) |

The guarantee has three layers, so one mistake does not cause a leak:

1. **Network.** `docker-compose.offline.yml` puts the app and the model
   server on a Docker network with `internal: true`, which has no gateway to
   the internet. Only the nginx proxy is reachable from outside, and it
   forwards only to the app. A host firewall that denies egress gives the
   same result outside Docker.
2. **Startup check.** In offline mode the app refuses to start if
   `LOCAL_LLM_BASE_URL`, `DECISION_ROUTER_URL` or a basemap URL points
   anywhere other than a private address (loopback, RFC 1918, link-local) or a host listed in
   `OFFLINE_ALLOWED_HOSTS` (for example a state data-centre range).
3. **In-process guard.** A Python audit hook (`backend/egress.py`) raises
   `PermissionError` before any socket in the app process connects to a
   public address, whichever library opens it. The model client also ignores
   `HTTP(S)_PROXY` variables.

The browser's Content-Security-Policy allows images only from the app and
the configured tile server, and does not let other sites frame the app.

## Running it

On a machine with internet (once):

```sh
docker compose -f docker-compose.offline.yml build
docker save vayuchat-offline:latest | gzip > vayuchat-offline.tar.gz
docker pull vllm/vllm-openai:<pinned tag>      # or ghcr.io/ggml-org/llama.cpp:server
docker pull ghcr.io/ggml-org/llama.cpp:server-cuda-<pinned tag>   # the Decider (b12182 or later)
docker pull nginx:1.27-alpine
# Download the model weights you chose into ./models/, including the
# Decider GGUF, e.g. pplx-decider-flash-v1.3-Q4_K_M.gguf (3.6 GiB; check its
# SHA256 against the repository's SHA256SUMS)
```

On the server (no internet needed):

```sh
docker load < vayuchat-offline.tar.gz          # plus the model-server and nginx images
cp .env.offline.example .env.offline           # set APP_PASSWORD, MODEL_DIR or MODEL_FILE
docker compose -f docker-compose.offline.yml --env-file .env.offline --profile gpu up -d
#   --profile cpu for llama.cpp with a .gguf on a server without an NVIDIA GPU
```

Check it:

- `GET /api/session` returns `"offline": true`.
- `GET /api/keys` (after login) shows the `local_llm` model, call count and
  median latency, and `decision_router` with `"on_premises": true` and how
  often it planned or deferred.
- Every answer says which model planned it ("Planned by …"), and the
  analysis recipe says why a question was left to the language model.
- In the app container, `python -c "import socket; socket.create_connection(('8.8.8.8', 53), 2)"`
  must fail (the internal network has no route). In-process, the audit hook
  raises `PermissionError`.

vLLM sends anonymous usage statistics by default. The compose file switches
this off (`VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`), and the internal network
would block it anyway.

### Hardware, roughly

A turn makes three model calls: selecting functions (about 7k prompt
tokens), filling arguments (3–5k) and wording the answer (about 2k). Most of
each prompt is fixed instructions, which vLLM's prefix cache processes only
once.

- **Measured on an 8 GB laptop GPU (RTX 4060), 30 Nov 2026:** llama.cpp
  b12858 with pplx-decider-flash-v1.3 Q4_K_M (5.0 GB with its 8k batch) and
  Granite 4.2 3B Q4_K_M (2.7 GB) together use 7.8 GB. The local Decider
  matched Perplexity's reference answers on 27/27 questions with identical
  token counts. On the eval questions it planned 90 of 144 turns, 88 right
  (67/67 at confidence ≥ 0.9), at 4.6 s each. The full pipeline was right on
  81 of 105 turns: 67/71 planned by the Decider, but only 14/34 by the 3B model
  on the harder questions it defers (compound, follow-ups, clarifications),
  and 13 of those misses were stopped by the plan check. Turns took 4–20 s.
  The 3B model also wrote an unsupported causal sentence in one answer, so it
  is too small to word answers for inspection use: see *Next steps*.
- **Single 24 GB GPU (L4, A10, RTX 4090):** a 7–9B model at 16-bit, or a
  14B model at 8-bit or 4-bit (AWQ/GPTQ), with vLLM. A few seconds per turn
  and several users at once. This is the recommended pilot setup.
- **CPU only:** works with a 3–8B 4-bit GGUF in llama.cpp, but expect tens of
  seconds per turn, and more when users overlap. Good enough for a demo, not
  for a department.

## Configuration

| Variable | Meaning |
| --- | --- |
| `OFFLINE_MODE=on` | Forces `LLM_PROVIDER=local` and turns off every outbound feature |
| `LLM_PROVIDER` | `local` or `gemini` (the local service can be used without offline mode, e.g. for testing) |
| `LOCAL_LLM_BASE_URL` | Model server's `/v1` URL, e.g. `http://llm:8000/v1` |
| `LOCAL_LLM_MODEL` | Model name the server serves under |
| `LOCAL_LLM_ROUTING` | `two_stage` (default; best for 3–14B) or `single` |
| `LOCAL_LLM_EXTRA_BODY` | JSON merged into each request, e.g. `{"chat_template_kwargs": {"enable_thinking": false}}` |
| `LOCAL_LLM_TIMEOUT_SECONDS`, `LLM_TURN_BUDGET_SECONDS` | Per-call and per-turn limits |
| `NUMBER_GROUNDING` | On by default for local models (see below) |
| `DECISION_ROUTER=on`, `DECISION_ROUTER_URL` | The local Decider, e.g. `http://decider:8080`. Offline, the router runs only against a URL inside the deployment |
| `DECISION_ROUTER_MODEL` | Name for answers and logs (default `pplx-decider-flash-v1.3`) |
| `DECISION_ROUTER_MIN_CONFIDENCE` | Plans below this go to the language model (default 0.7) |
| `DECISION_ROUTER_TIMEOUT_SECONDS`, `DECISION_ROUTER_API_KEY` | Per-request limit (default 15 s locally); optional shared secret |
| `DECIDER_FILE`, `DECIDER_CONTEXT` | Compose only: the Decider GGUF under `./models`, and its context (8192) |
| `OFFLINE_ALLOWED_HOSTS` | Extra hosts, IPs or CIDRs treated as inside the deployment |
| `BASEMAP_TILE_URL`, `BASEMAP_LABEL_URL`, `BASEMAP_ATTRIBUTION` | Optional self-hosted map tiles |

## How the app keeps a small model accurate

VayuChat's design already suits small models. The model never writes SQL or
computes a number. It chooses one to three of 43 typed analysis functions
and fills in their arguments; the server validates the plan and runs fixed,
read-only queries. The local service adds these safeguards for 3–14B models
(`backend/local_llm.py`, `backend/grounding.py`):

1. **Constrained decoding.** Every call sends a JSON schema as
   `response_format`, and the server's grammar engine (xgrammar in vLLM,
   GBNF in llama.cpp) only lets the model produce a function that exists,
   with arguments of the right types and allowed values. Malformed tool calls,
   the most common failure in small models, can no longer happen.
2. **Two-stage routing.** Step 1 shows a menu of function descriptions
   (about 3.7k tokens instead of 13k of full schemas). The model lists the
   question's clauses, then picks one function per clause. Step 2 shows only
   the chosen functions' full schemas. A small model does much better choosing
   from a short, relevant prompt than from a long one.
3. **Validation and repair.** Pydantic and the existing question-to-plan
   check (`routing_alignment_issue`) reject a wrong plan. The model gets one
   repair attempt with the reason; after that the user gets a "please clarify"
   answer, never a guess.
4. **Number grounding.** Every number in the model's answer and key points
   must match a number in the verified result, allowing only for rounding or
   a fraction shown as a percentage. An answer with an invented number is
   replaced by the deterministic template summary, and such key points are
   dropped. A wrong figure in an inspection note is worse than plain wording.

### Next steps, in order of expected impact

Measure first. `scripts/run_practical_evals.py --live --provider local
--base-url http://127.0.0.1:8000/v1 --model <name>` runs the practical
question suite against any local model, with the same scoring used for
Gemini. Run it for each candidate model before choosing one, and set
acceptance gates before any field use, for example:

- at least 95% correct plans on in-scope questions;
- out-of-scope and ambiguous questions refused or clarified, never answered;
- zero answers with an ungrounded number.

Then, if a model falls short:

1. **Read places, dates and numbers in code.** `backend/question_slots.py`
   already extracts cities, states, periods and thresholds deterministically
   for the decision router. Passing these to the local model as fixed
   arguments (narrowing the schema's enums) leaves it only the choice of
   function and a few closed-set options, which is where small models are
   reliable.
2. **Few-shot examples from the eval corpus.** For each question, retrieve
   the 3–5 most similar solved questions (BM25 is enough; no embedding model
   needed) and include their correct plans in the select prompt.
3. **Fine-tune a small model on routing (LoRA).** Build question-to-plan
   pairs from the eval corpus plus generated paraphrases: templates × cities
   × pollutants × periods, in English, Hindi, Marathi and Hinglish. The plans
   are known by construction and checked by the same validators. Only
   synthetic questions are used, so no government data is involved. Of all
   these steps, this one is most likely to bring a 3–8B model up to a large
   general model's accuracy on this narrow task. Confirm it with the evals.
4. **Agreement before action.** For high-stakes use, sample two or three
   plans (or ask two different small models) and run the analysis only if
   they agree; otherwise ask the user to clarify.
5. **Template-only answers.** For formal inspection outputs, skip the
   model's wording and render the verified templates directly. The model then
   only routes, and every sentence is deterministic.

### Choosing a model

With weights running on the government's own servers, no data leaves,
whoever trained the model. Model origin can still matter for procurement and
policy, so the app accepts any OpenAI-compatible model and the choice is a
configuration setting. Evaluate a shortlist across:

- **Indian models:** BharatGen (Param), Sarvam's open-weight releases,
  Krutrim. Policy-friendly, and check how well they handle Marathi and Hindi.
- **Open-licence models from other countries:** Mistral/Ministral, IBM
  Granite and Microsoft Phi (permissive licences), and Meta Llama (custom
  licence with conditions).
- **Reference points:** Qwen (and DeepSeek distillations) are strong at
  structured output for their size. Some departments object to them because
  of their origin, so check before choosing one.

Check each model's current licence, and whether the server's chat template
supports the model, before shortlisting it.

## Portal integration (MahaNITI, MITRAGeoAI)

- **Model hosting.** If MahaNITI serves models through an OpenAI-compatible
  endpoint, point `LOCAL_LLM_BASE_URL` at it and add its host to
  `OFFLINE_ALLOWED_HOSTS`. No code change is needed.
- **Tools for MITRAGeoAI.** VayuChat's reusable assets are the 43 typed
  analysis functions with their validators and fixed queries
  (`backend/analysis_tools.py`, `tool_declarations()`). They can be exposed to
  another natural-language system as tools, which keeps the guarantee that
  the model never writes SQL.
- **Basemap.** Set `BASEMAP_TILE_URL` to the state GIS tile server.
- **To ask the portal teams:** their model-serving API (OpenAI-compatible or
  not), authentication (SSO/LDAP), where audit logs must be kept, and how
  datasets are delivered to hosted applications.

## Not yet covered

- **Data refresh.** OAQ, CAMS and FIRMS updates run on a connected machine
  (`scripts/sync_oaq.py`, `scripts/update_cams_forecast.py`,
  `scripts/update_firms.py`), and the `data/` folder is then copied in.
- **Identity and audit.** Login is one shared password. A government
  deployment will need per-user sign-in (SSO) and a log of who asked what.
