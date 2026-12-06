# The data

## The requests

The requests come from CLINC150 ([Larson et al., 2019](https://aclanthology.org/D19-1131/)),
from the `data_full.json` file in [clinc/oos-eval](https://github.com/clinc/oos-eval) at
commit [828f809](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de).
CLINC150 groups 150 intents into 10 domains, such as banking or travel. Each of our 10 agents
is one domain, and `domains.json` from the same commit says which intents belong to it. The
dataset also has requests that fit none of the 150 intents, which CLINC calls out-of-scope.
Those are our requests that fit no agent. CLINC150 uses the
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) license. We copied both files
unchanged into [clinc/](clinc/).

[prepare.py](../prepare.py) draws our sets from them with a fixed seed (20261206):

| file | what it holds |
|---|---|
| `items.jsonl` | 1,400 requests. `test`: 500 that fit an agent (50 per agent, from CLINC's test split) and 500 that fit none (from its out-of-scope test split). `val`: 200 that fit (20 per agent, from CLINC's validation split) and 200 that fit none. Fields: `id`, `split`, `text`, `gold` (the agent, or `none`) and `clinc_intent` (CLINC's intent, or `oos` for a request that fits none) |
| `examples.jsonl` | 1,500 labeled examples for the embedding router: 10 per intent, from CLINC's training split. Fields: `text`, `agent` and `clinc_intent`. No test or validation request is among them |
| `handcheck.json` | 56 no-fit test requests that we flagged by hand before the full run, because one of the 10 agents could arguably handle them. 10 are marked `fits` and 46 `near`. analyze.py reports the no-fit results with and without them |

## The raw calls

`raw/` holds every call of the full run, one JSON object per line, as run.py wrote them.
analyze.py reads them and writes `results/`. We did not edit anything in `raw/` by hand. The
routers ran on OpenAI's servers, and run.py called them from a Mac.

The `-test-` files hold the 4 test processes and the `-val-` file the validation process.
These 5 ran side by side from 19:06 UTC. The 4 `-none-` files hold the `llm_luna_none` run.
It started at 19:34 UTC, after the other arms had finished.

Each router first answered one warm-up request (`"item": "warmup"`), so that its first
counted call didn't pay for opening the connection. analyze.py leaves those lines out.

| field | what it holds |
|---|---|
| `item`, `split` | which request, from `items.jsonl` |
| `arm` | which router: `llm_luna`, `llm_luna_medium`, `llm_luna_none`, `llm_sol`, `dm_api` or `embed` |
| `pass`, `shard`, `seq` | which of the 2 passes, which of the 4 processes that ran side by side, and the call's place in that process |
| `started_utc` | when the call was sent |
| `choice` | the router's pick: one of the 10 agents, or `none` |
| `decided_s` | seconds from sending the call until the pick was known. For an LLM, that is when the first output item started: a transfer call, or a reply, which means none. For `llm_luna_none`, a `no_agent_fits` call also means none |
| `latency_s` | seconds from sending the call until the whole response had arrived |
| `probs` | `dm_api` only: the probability the Decisions API gave each option. The API rounds them to 2 decimals |
| `scores` | `embed` only: each agent's mean cosine similarity over its 3 nearest examples |
| `status`, `first_output`, `tool_calls`, `reply` | LLMs only: the response status, the first output item (a tool name, or `message`), every tool it called, and its reply text when it called no tool |
| `input_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens` | token counts from OpenAI's usage field |
| `cost_usd` | estimated cost of the call, from its token counts and the prices in routers.py |
| `request_id` | OpenAI's id for the call |
| `attempts` | how many tries the call took. run.py retries rate limits, server errors, dropped streams and answers with no pick, up to 4 times |
| `error`, `http_status` | in place of a pick, when every try failed. The Decisions API refused 3 requests (`test-0581`, `test-0586` and `val-0268`) in both passes, with an answer of type `refusal` instead of a pick. run.py retried each one 4 times in each pass, and the last try was still a refusal, so these lines show `attempts: 5`. analyze.py leaves errors out of every rate |
| `effort` | LLMs only: the reasoning effort sent with the call |
| `max_output_tokens` | the output limit. Every line records it, but run.py sent it only to the LLMs |
| `python`, `os` | the Python version and system that ran run.py |

# The banking test's data

The second test routes a bank's customer-service requests (design and reasons:
[docs/banking-design.md](../docs/banking-design.md)).

## The requests

The texts come from BANKING77 ([Casanueva et al., 2020](https://aclanthology.org/2020.nlp4convai-1.5/)),
the `banking_data/train.csv` and `test.csv` files in
[PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets),
last changed in commit [9d08145](https://github.com/PolyAI-LDN/task-specific-datasets/commit/9d081458ff52e53cf7e848f414e6e9344e4e6696).
BANKING77 uses the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. We
copied both files unchanged into [banking77/](banking77/).

Which 50 intents our 8 agents cover, and which 27 are held out, follows BANKING77-OOS
([Zhang et al., 2022](https://arxiv.org/abs/2106.04564)). That release has no license, so
we copied none of its files. The intent names are written out in
[prepare_banking.py](../prepare_banking.py). Off-topic requests are CLINC150 out-of-scope
test requests that the first test did not use, from [clinc/](clinc/). These 250 texts stay
under CC BY 3.0.

prepare_banking.py draws the sets with a fixed seed (20261206):

| file | what it holds |
|---|---|
| `banking/items.jsonl` | 1,409 requests. `test`: 500 that fit an agent (10 per covered intent, from test.csv), 351 on-topic requests that fit none (13 per held-out intent, from test.csv) and 150 off-topic. `val`: 200 that fit (4 per covered intent, from train.csv), 108 on-topic that fit none (4 per held-out intent) and 100 off-topic. Fields: `id`, `split`, `text`, `gold` (the agent, or `none`), `kind` (`fit`, `ontopic` or `offtopic`), `intent` (the BANKING77 intent, or `oos`), `flagged` (a held-out intent an agent could arguably take) and `high_stakes` |
| `banking/examples.jsonl` | 500 labeled examples for the embedding router: 10 per covered intent, from train.csv. Fields: `text`, `agent` and `intent`. No test or validation request is among them |

6 texts appear in both train.csv and test.csv. They stay out of validation and the examples.

## The raw calls

`banking/raw/` holds every call of the banking run, in the same format as the first test's
(see the table above), with 5 more fields. `dm_api_scope` rows also carry `probs`: the 8
agents' probabilities from the second question, which has no none option.

| field | what it holds |
|---|---|
| `suite` | `banking` |
| `confidence` | `dm_api` and `dm_api_scope`: the Decisions API's confidence field for the pick |
| `p_in_scope` | `dm_api_scope` only: the probability of yes on "does one of these agents handle the request?" Below 0.5, run.py's router says none |
| `agent_pick` | `dm_api_scope` only: the agent picked by the second question, or `null` when the API refused it |
| `pick_answer` | `dm_api_scope` only: `choice`, or `refusal` when the API refused the second question. A refusal there counts only when the first answer was yes |

With numpy 2.0.2 on macOS, the embedding router's matrix product prints "divide by zero",
"overflow" and "invalid value" warnings. They are false alarms from Apple's math library:
the scores match a float64 recompute to within 0.0000001.
