# decision-model-routing

The code, raw calls and results behind my article
[*A Decision Model Picks the Agent and Says How Sure It Is*](https://pub.towardsai.net/a-decision-model-picks-the-agent-and-says-how-sure-it-is-ebeba1ecdddb),
published in Towards AI.

In a multi-agent system, one step picks the agent for each request, and some requests fit no
agent at all. A triage agent is an LLM that reads each request and hands it to the agent that
fits. A decision model picks 1 option from a list you give it and returns a probability for
each option. I tested whether a decision model does this step better than a triage agent.

## The answer, from the bank test

I routed a bank's customer requests to 8 agents. The triage agent on GPT-6 Luna sent 96% of
the requests that fit an agent to the right one. Of the 91 urgent requests that no agent
covers, it sent 0 to a person. The decision model alone sent 52% of them to a person.

After the run, I applied a cut-off of 0.93 to the decision model's saved picks, so every pick
below 0.93 counts as sent to a person. With that, 95% of the urgent requests reach a person (95%
interval 89% to 99%), and so do 38% of the requests that fit an agent.

## One request: the stolen card

Request `b-test-0661` reads "Somebody has stolen my card, I need help please." No agent covers
a stolen card, so it should go to a person. The triage agent on GPT-6 Luna sent it to
`card_setup` in both passes.

![The triage agent sent the stolen card request to the card setup agent, which can't block a card. It should have gone to a person on the bank's team.](docs/figures/stolen-card-triage.png)

The decision model also picked `card_setup`, with a probability of 0.62 both times. 0.62 is
below the 0.93 cut-off, so with the cut-off, the request goes to a person.

![The decision model gives the card setup agent 0.62, none 0.21 and the account agent 0.11. My code sees that 0.62 is below the 0.93 cut-off and sends the request to a person.](docs/figures/stolen-card.png)

Its calls are in
[data/banking/raw/2026-12-06-152227-banking-test-s1.jsonl](data/banking/raw/2026-12-06-152227-banking-test-s1.jsonl).

## Check my numbers with no API key

You need git, make and Python 3.9 or later, with nothing outside the standard library.

```bash
git clone https://github.com/netsatsawat/decision-model-routing
cd decision-model-routing
make check
```

It runs the tests with stand-ins for every API, then works out every number in `results/`
again from the raw calls in `data/`. It took about 35 seconds on my Mac. A pass ends with:

```text
OK
python3 analyze.py --check
summary.json and summary.md in results/ match the raw runs.
python3 analyze_banking.py --check
summary.json and summary.md in banking/ match the raw runs.
```

If any number changed, the check fails. CI runs it on Python 3.9 and 3.14:
[![check](https://github.com/netsatsawat/decision-model-routing/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/netsatsawat/decision-model-routing/actions/workflows/check.yml)

## 2 ways to route a request

I built my triage agents the way the [OpenAI Agents
SDK](https://openai.github.io/openai-agents-python/handoffs/) does: an LLM hands a request off
by calling a tool named `transfer_to_<agent>`, and to route it to no agent, it calls no tool.
A decision model gets the agents plus one more option, none, and returns a probability for
each, so my code can see how sure each pick was. I used OpenAI's [Decisions
API](https://developers.openai.com/api/docs/guides/decisions), which runs GPT-6 Luna, the same
model as 3 of my 4 triage agents.

## The bank test

I wrote the design down before the run, in [docs/banking-design.md](docs/banking-design.md).
The requests come from BANKING77 ([Casanueva et al.,
2020](https://aclanthology.org/2020.nlp4convai-1.5/)). I grouped 50 of its 77 intents into 8
agents and left 27 that no agent covers, as BANKING77-OOS does ([Zhang et al.,
2022](https://arxiv.org/abs/2106.04564)).

The test set has 1,001 requests: 500 that fit an agent, 351 about banking that fit no agent
and 150 off-topic requests from CLINC150. 91 of the 351 are urgent, 13 each of 7 kinds, such
as a lost or stolen card. Every router saw each request twice. The middle 3 columns are the
500 requests that fit an agent.

| router | urgent requests that reached a person | right agent | to a person | wrong agent | median wait |
|---|---|---|---|---|---|
| Triage agent, GPT-6 Luna (`llm_luna`) | 0.0% | 96.0% | 0.0% | 4.0% | 0.63 s |
| Triage agent, GPT-6 Luna, none tool (`llm_luna_none`) | 9.3% | 95.3% | 0.9% | 3.8% | 0.63 s |
| Decision model (`dm_api`) | 51.6% | 93.6% | 4.8% | 1.6% | 0.32 s |
| Triage agent, GPT-6.2 Sol (`llm_sol`) | 69.2% | 97.1% | 0.8% | 2.1% | 0.82 s |
| Embedding lookup, cut-off (`embed_cut`) | 79.1% | 83.4% | 15.8% | 0.8% | 0.37 s |
| Decision model, below 0.93 to a person (`dm_api->person`) | 94.5% | 61.2% | 38.4% | 0.4% | 0.32 s |

Every number comes from [results/banking/summary.json](results/banking/summary.json). The
intervals, paired tests and other routers are in [summary.md](results/banking/summary.md).

I set the cut-off on the 408 validation requests (816 calls). 0.93 is the lowest probability
where the picks at or above it were right at least 95% of the time (96.0%, with 55.6% of picks
at or above it).

Between the 2 passes, the triage agent on GPT-6 Luna changed its pick on 43 of the 1,001
requests. The decision model made the same pick both times on all 1,000 requests it answered.
It refused 1 off-topic request in both passes.

An embedding lookup picks the agent without an LLM. It sends a request to the agent whose
labeled example requests are most like it, or to a person when even the closest match scores
below its cut-off. It needs labeled examples, 500 here. The decision model needs 1 sentence per
agent.

With its own cut-off, set on the validation requests, the lookup sent 79.1% of the urgent
requests to a person. After the run, I moved its cut-off so that it sent the same share of
validation requests that fit an agent to a person as the decision model does at 0.93. Then it
sent 96.7% of the urgent requests to a person, against 94.5% for the decision model. Exact
McNemar tests on pass 1 found no clear difference (p from 0.42 to 0.73).

## What I would do

My advice is to route with a decision model and send every pick below a cut-off to a person.
Your team gets more requests to handle, but almost every urgent request, like the stolen card,
reaches someone who can help. Set the cut-off on your own
validation requests. In my bank test, 0.93 got 95% of the urgent requests to a person. It also
sent 38% of the requests that fit an agent there. Check that share against your team's
capacity first.

Give the decision model a none option. OpenAI gives the same advice in its
[Decisions guide](https://developers.openai.com/api/docs/guides/decisions):

> Include a fallback option such as "other" when your categories don't cover every possible
> input.

## The first test (CLINC150)

Before the bank test, I routed 1,000 CLINC150 requests ([Larson et al.,
2019](https://aclanthology.org/D19-1131/)) to the 10 agents of a personal assistant. On the 500
that fit an agent, the decision model picked the right one 95.8% of the time, the triage agent
on GPT-6 Luna 96.6% and the one on GPT-6.2 Sol 98.6%. On the 500 that fit none, the
decision model said none 82.7% of the time, the triage agent on GPT-6.2 Sol 70.2% and the
one on GPT-6 Luna 0.1%. A topic guardrail would block most of those 500 before any router
saw them. In the bank test, most requests that fit no agent are about banking. Full results are in [results/summary.md](results/summary.md).

## What these tests don't show

- Short requests in English. Real users write longer messages.
- Public datasets, which these models may have seen in training.
- OpenAI models only.
- No agents actually ran. I measured where each request would go.

[Laskar et al. (2026)](https://arxiv.org/abs/2611.22949) found the opposite of my tests on a
contact-center intent task: GPT-6 Luna said none less often through the Decisions API than as
a regular LLM. Test both kinds of router on your own requests.

## Run it yourself

The runs call OpenAI's API. My first test cost about $6.80 and my bank test about $6.30. Each
run.py process stops once its estimated spend reaches `--max-cost` US dollars. The caps add up
to $9.90 in `make run-api` and $7.30 in `make run-banking`.

```bash
export OPENAI_API_KEY=...
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
make run-api        # the first test
make run-banking    # the bank test
python3 analyze.py out/runs/*.jsonl --out out/results
python3 analyze_banking.py out/runs/*-banking-*.jsonl --out out/results-banking
```

Each analyze script skips the other test's calls. Since the first test, I changed run.py and
routers.py only to add the bank test and to edit comments and help text. The first test still
sends OpenAI the same requests.

## Files and terms

| file | what it holds |
|---|---|
| [routers.py](routers.py) | the routers, agent descriptions and prices |
| [run.py](run.py) | sends each request to each router and records the pick, wait and cost |
| [analyze.py](analyze.py), [analyze_banking.py](analyze_banking.py) | turn the raw calls into `results/` and `results/banking/` |
| [prepare.py](prepare.py), [prepare_banking.py](prepare_banking.py) | draw the request sets (`make data`, `make data-banking`) |
| [docs/banking-design.md](docs/banking-design.md) | the bank test's design, written before the run |
| [data/](data/) | the datasets, my request sets and every raw call, with fields in [data/README.md](data/README.md) |

| term | in the code |
|---|---|
| first test, bank test | suite `clinc`, suite `banking` |
| triage agent | `llm_luna`, `llm_luna_medium`, `llm_luna_none`, `llm_sol` |
| decision model | `dm_api`. `dm_api_scope` adds a yes or no question |
| none tool | `llm_luna_none` also gets a `no_agent_fits` tool |
| urgent requests | `high_stakes` |
| to a person | `none` |
| 95% interval | from resampling the requests 2,000 times (seed 7) |

## Credit, license and citation

I copied the CLINC150 and BANKING77 files unchanged into `data/clinc/` and `data/banking77/`.
CLINC150 and the texts I drew from it (`data/items.jsonl`, `data/examples.jsonl`,
`data/handcheck.json` and the 250 off-topic requests in `data/banking/items.jsonl`) are under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). BANKING77 and its texts in
`data/banking/items.jsonl` and `data/banking/examples.jsonl` are under [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/). My code, run data and results are under
the [MIT license](LICENSE). To cite this repo, use [CITATION.cff](CITATION.cff).
