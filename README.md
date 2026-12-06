# decision-model-routing

[![check](https://github.com/netsatsawat/decision-model-routing/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/netsatsawat/decision-model-routing/actions/workflows/check.yml)

**Can a decision model pick the right agent in a multi-agent system? We routed 1,000
requests to 10 agents with OpenAI's Decisions API and with LLM triage agents built the way
the OpenAI Agents SDK builds them. On requests that fit an agent, the decision model found
the right one about as often as the triage agents on gpt-6-luna. The triage agent on
gpt-6.2-sol found it more often, 99% of the time against 96%. On requests that fit no
agent, the decision model said none 83% of the time, and the Sol triage agent 70%. Every
raw call is in this repo, and you can check every number below without an API key.**

This repo goes with my article
[*Can a Decision Model Pick the Right Agent?*](https://medium.com/p/4f350496b56e) on Medium.

In most agent frameworks, an LLM picks which agent gets a request. The [OpenAI Agents
SDK](https://openai.github.io/openai-agents-python/handoffs/) turns each agent into a tool
named `transfer_to_<agent>`, and a triage agent hands the request off by calling one. To
route a request to no agent, it has to call no tool at all. A decision model picks one
option from a list you give it and returns a probability for each option. OpenAI sells one
as the [Decisions API](https://developers.openai.com/api/docs/guides/decisions). It runs
gpt-6-luna, the same model as 3 of our 4 triage agents. For routing, the options are the
agents plus one more: none. So we wanted to know whether a decision model routes as well as
a triage agent, and whether it says none when no agent fits.

![The same request routed 2 ways. No agent can handle "what casino game has the best odds". The triage agent calls transfer_to_travel, so the travel agent gets it. The decision model gives none a probability of 0.98 and picks none.](docs/figures/route-arch.png)

The figure shows request `test-0507` from [data/items.jsonl](data/items.jsonl). The triage
agent in the figure is `llm_luna` from the table below. Every router saw each request
twice. The figure shows the first time. The second time, `llm_luna` called
`transfer_to_small_talk` and the decision model gave the same probabilities. All 4 calls are
in [data/raw/2026-12-05-190643-test-s3.jsonl](data/raw/2026-12-05-190643-test-s3.jsonl).

## How the test works

The requests come from CLINC150 ([Larson et al.,
2019](https://aclanthology.org/D19-1131/)), a public set of requests to a personal assistant.
It has 150 intents in 10 domains, such as banking, travel and small talk, and it also has
requests that fit none of them. We made each domain one agent and wrote its description from
the domain's 15 CLINC intents (`AGENTS` in [routers.py](routers.py)). The test set has 500
requests that fit one agent (50 per agent) and 500 that fit none. We drew them with
[prepare.py](prepare.py), and [data/README.md](data/README.md) has the details.

Every router sees the same 10 descriptions. We call each router an arm.

| arm | what it is |
|---|---|
| `llm_luna` | A triage agent on gpt-6-luna at low reasoning effort, built the way the Agents SDK builds one: one `transfer_to_<agent>` tool per agent, the SDK's tool descriptions and its prompt prefix. It routes to none by calling no tool and replying |
| `llm_luna_medium` | The same at medium effort, gpt-6-luna's default |
| `llm_sol` | The same on gpt-6.2-sol at low effort |
| `llm_luna_none` | `llm_luna` plus a `no_agent_fits` tool, an explicit way to say none. We added this arm while the main run was going, after its partial results showed `llm_luna` almost never said none. It ran after the main run |
| `dm_api` | The Decisions API on gpt-6-luna, with 11 options: the 10 agents and `none` |
| `embed` | We embed the request with text-embedding-3-small and score each agent by the mean cosine similarity of its 3 nearest labeled examples (10 per intent, from CLINC's training split). The agent with the top score gets the request |

analyze.py works out 3 more setups from those calls. It sets their cut-offs on 400 separate
validation requests:

- `embed_cut`: `embed`, but a top score below the cut-off means none.
- `dm_api->llm_sol`: when the decision model's top probability is below its cut-off, the pick
  goes to `llm_sol` for the same request and pass. Its wait adds both calls.
- `dm_api->llm_luna`: the same, with `llm_luna` in place of `llm_sol`. Its numbers are in
  [results/summary.md](results/summary.md).

Every arm routed every test request twice, in 2 passes with a fresh shuffle each. Within a
pass, each request went to the arms one after another in a shuffled order. This way the 5
arms of the main run met the same network conditions. We ran `llm_luna_none` on its own
after them, from 19:34 to 19:39 UTC. Its waits come from that later window. Every one of its
calls hit OpenAI's prompt cache, against half of the `llm_luna` calls. The cache made its
cost per 1,000 in summary.md lower.

## What we found

Every number here comes from [results/summary.json](results/summary.json). Rates count both
passes, and brackets hold 95% intervals.

| arm | right agent, on requests that fit | said none, on requests that fit no agent | said none, without the 56 flagged | median wait | 95th percentile wait |
|---|---|---|---|---|---|
| `dm_api` | 95.8% [94.0, 97.4] | 82.7% [79.3, 85.9] | 88.9% | 0.29 s | 0.38 s |
| `embed_cut` | 91.2% [88.6, 93.6] | 82.4% [79.0, 85.8] | 88.7% | 0.34 s | 0.41 s |
| `dm_api->llm_sol` | 98.3% [97.1, 99.3] | 74.5% [70.7, 78.0] | 81.5% | 0.30 s | 1.26 s |
| `llm_sol` | 98.6% [97.5, 99.5] | 70.2% [66.3, 74.3] | 76.8% | 0.77 s | 1.08 s |
| `llm_luna_medium` | 96.3% [94.7, 97.8] | 31.0% [27.6, 34.6] | 34.3% | 0.64 s | 1.26 s |
| `llm_luna_none` | 95.4% [93.7, 97.0] | 25.0% [21.6, 28.5] | 27.1% | 0.57 s | 0.75 s |
| `llm_luna` | 96.6% [95.0, 98.0] | 0.1% [0.0, 0.3] | 0.1% | 0.59 s | 0.80 s |
| `embed` | 96.6% [95.0, 98.2] | 0.0% | 0.0% | 0.34 s | 0.41 s |

`embed` has no cut-off, so it never says none. It shows how well the embeddings alone pick an
agent.

![The share of requests each router got right. On requests that fit an agent, every router is between 91% and 99%. On requests that fit no agent, the decision model said none to 83%, Sol to 70% and Luna at low effort to 0.1%.](docs/figures/route-results.png)

On the 500 requests that fit an agent, the decision model picked the right one 95.8% of the
time, about as often as Luna at 96.6% (exact McNemar test on pass 1, p = 0.52). Only Sol was
clearly ahead, at 98.6% (p = 0.004).

On the 500 requests that fit no agent, the routers split apart. The decision model said none
82.7% of the time, Sol 70.2% and Luna at medium effort 31.0%. Luna at low effort said none
once in 1,000 calls.

The triage agent has no tool for none. `llm_luna_none` has one, and it found the right agent
about as often as `llm_luna` (95.4% against 96.6%, p = 0.12). It said none 25.0% of the time,
up from 0.1%. The decision model, on the same gpt-6-luna, said none 82.7% of the time.

The embedding lookup with a cut-off said none as often as the decision model (82.4%, p = 1.0)
but found the right agent less often (91.2%, p = 0.003). It also needs labeled examples, 1,500
here, while the decision model and the triage agents need only the 10 agent descriptions.

The decision model's median wait was 0.29 s, against 0.59 s for Luna and 0.77 s for Sol,
measured from our client. It read about 713 input tokens per pick, against about 1,036 for
Luna and 1,166 for Sol. It also made the same pick in both passes for every request it
answered.

`dm_api->llm_sol` takes Sol's pick when the decision model is unsure, about 1 pick in 4. It
found the right agent 98.3% of the time. It said none 74.5% of the time, against 82.7% for
the decision model alone.

The Decisions API refused to pick for 2 test requests and 1 validation request. run.py
retried each one 4 times in each pass, and the API still refused. All 3 fit no agent.
analyze.py leaves them out of the rates.

## So what should you do?

If some requests to your system fit none of your agents, route with a decision model and give
it a none option. We count a wrong agent and a missed none as one mistake each. In our test,
the decision model made fewer mistakes than every Luna triage agent once about 1 request in 100
fit no agent. Against the Sol triage agent, that share was about 18 in 100 (95% interval 9 to
29), and against `dm_api->llm_sol` about 23 in 100. If every request fits an agent, Sol found
the right one most often, but each pick took more than twice as long as the decision
model's.

[Laskar et al. (2026)](https://arxiv.org/abs/2611.22949) found the opposite of our none
result on their contact-center intent task, which used synthetic requests: GPT-6 Luna caught
25.0% of no-intent requests through the Decisions API and 56.9% as a regular LLM. On their
document-selection task, the Decisions API said none more often, 60.0% against 47.8%. Test
both kinds of router on your own requests, with some that fit none of your agents in the
mix. Count a Decisions API refusal as none.

## What this test does not show

- One dataset of short, one-line requests in English. Real users write longer messages, and
  a triage step often reads the whole conversation.
- CLINC150 has been public since 2019, so these models may have seen it in training.
- 10 agents. Accuracy falls as the options grow. In [arXiv
  2610.00346](https://arxiv.org/abs/2610.00346), on CLINC150, the hosted decision model Jev
  fell from 99.0% with 5 options to 91.3% with 150, and the open model decider-2b from 99.5%
  to 86.0%.
- One wording of the agent descriptions and of the triage prompt.
- Our agent descriptions list each domain's 15 CLINC intents. Every router knew exactly what
  each agent covers.
- Only OpenAI's models. We did not run an open decision model such as Strands Decider here.
- Our waits include the network trip between our Mac and OpenAI's servers.

## What each number means

- `right agent`: for each request that fits an agent, the share of its 2 calls that picked that
  agent, averaged over the 500 requests.
- `said none`: the same over the 500 requests that fit no agent, for calls that picked none.
- `without the 56 flagged`: `said none` without the 56 requests in
  [data/handcheck.json](data/handcheck.json). We flagged them before the full run because one
  of the agents could arguably handle them.
- Brackets: 95% intervals from resampling the requests 2,000 times (seed 7), so the 2 calls
  for a request stay together.
- Waits: seconds from sending the call until the pick was known, over all calls. For an LLM,
  that is when its first output item began, a transfer call or a reply. For the decision
  model, when its response arrived. For the embedding lookup, when the embedding came back
  and the scores were worked out. In `dm_api->llm_sol`, a pick sent to Sol waits for both
  calls.
- Input tokens: the mean of OpenAI's `input_tokens` per call.
- p: exact McNemar test on pass 1, request by request.
- Break-even share: we count a wrong agent and a missed none as one mistake each. It is the share
  of requests that fit no agent above which the decision model makes fewer mistakes than
  another router, over the requests both answered. Its interval comes from resampling those
  requests 2,000 times (seed 7). We added it after the run.
- Cut-offs, set on the 400 validation requests only: 0.83 for the decision model, the lowest
  probability at which its accepted picks were right at least 95% of the time (95.3%, with
  74.9% of picks accepted), and a score of 0.4504 for the embedding lookup, the one with the
  best mean of the 2 validation rates.

## Where each part ran

All the routers ran on OpenAI's servers. run.py called them from a MacBook Pro (Mac17,2) with
an Apple M5 chip and 24 GB of memory, on macOS 26.7.3, with Python 3.12.13. Every call in
`data/raw/` was made on 5 December 2026 between 19:06 and 19:40 UTC. We added
`llm_luna_none` to run.py and routers.py while the main run was going. Since the full run
ended, the 2 files have changed only in comments and `--help` text.

## Check our numbers, free

You need Python 3.9 or later and nothing outside the standard library.

```bash
make check
```

This runs the tests with stand-ins for every API. Then it works out every number in
`results/` again from `data/raw/`, and it fails if any number changed. It calls no API. CI
runs the same check on Python 3.9 and 3.14.

## Run it yourself

The run calls OpenAI's API and costs money: about $6.80 for our full run, mostly for
gpt-6.2-sol. With `--max-cost`, each run.py process stops once its estimated spend reaches
that many dollars. The caps in `make run-api` add up to $9.90.

```bash
export OPENAI_API_KEY=...
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
make run-api
```

`make run-api` runs 5 processes side by side, 4 on the test set and 1 on the validation set.
When they finish, it runs the `llm_luna_none` arm in 4 more. Each process writes a file in
`out/runs/`. To see the numbers for your own files, pass them to analyze.py:

```bash
python3 analyze.py out/runs/*.jsonl --out out/results
```

To draw the sets again from CLINC150, run `make data`. It reads the 2 CLINC files in
`data/clinc/` and writes the same `items.jsonl` and `examples.jsonl`.

## Files

| path | what it holds |
|---|---|
| [routers.py](routers.py) | the routers, the agent descriptions and the prices |
| [run.py](run.py) | sends every request to every router and records each pick, its wait and its cost |
| [analyze.py](analyze.py) | turns the raw calls into `results/` |
| [prepare.py](prepare.py) | draws the request sets from CLINC150 |
| [data/](data/) | the CLINC150 files, our request sets, the hand check and the raw calls |
| [results/](results/) | `summary.json` and `summary.md`, made by analyze.py |
| [docs/figures/](docs/figures/) | the pictures in this README |
| [tests/](tests/) | tests for the routers, run.py's retry rules and the analysis |

## Credit and license

The requests come from CLINC150 by Larson et al. (2019), under the [CC BY
3.0](https://creativecommons.org/licenses/by/3.0/) license. We copied its 2 files unchanged
into `data/clinc/`. They and the request texts we drew from them, in `items.jsonl`,
`examples.jsonl` and `handcheck.json`, stay under CC BY 3.0. Our code, run data and results
are under the MIT license, see [LICENSE](LICENSE). To cite this repo, use the details in
[CITATION.cff](CITATION.cff).
