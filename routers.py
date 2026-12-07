"""Three kinds of router that send a user's request to one agent, or to none of them.

There are 2 sets of agents (suites). clinc, the first test, has the 10 agents of a personal
assistant. banking, the second test, has the 8 agents of a bank's customer service.

  llm_luna, llm_sol, llm_luna_medium, llm_luna_none
                     An LLM triage agent hands the request off by calling a transfer tool,
                     the way the OpenAI Agents SDK does it: one tool per agent, named
                     transfer_to_<agent>, with the SDK's own prompt prefix and tool
                     description. If it calls no tool, it routed the request to none.
                     gpt-6-luna and gpt-6.2-sol through the Responses API, at low
                     reasoning effort, and gpt-6-luna again at medium effort.
                     llm_luna_none, added after the first results, also gets a
                     no_agent_fits tool, an explicit way to say none.
  dm_api             OpenAI's Decisions API (gpt-6-luna) picks one option: the agents
                     plus "none". It returns a probability for every option.
  dm_api_scope       banking only. One Decisions API call with 2 questions: a yes or no
                     question, "does one of these agents handle the request?", and a pick
                     among the agents with no none option. My code says none when the
                     probability of yes is below 0.5, and takes the pick otherwise.
  embed              Embed the request and compare it with labeled example requests. The
                     agent whose 3 nearest examples are most similar wins. analyze.py
                     turns low scores into "none" with a cut-off set on validation data.

Within a suite, every router sees the same agent descriptions (AGENTS for clinc,
BANK_AGENTS for banking). The clients use only the standard library, except embed, which
needs numpy and imports it only when you build one.
"""
from __future__ import annotations

import http.client
import json
import time

API_HOST = "api.openai.com"
NONE = "none"

# What each agent handles, written from CLINC150's 15 intents per domain. Every router
# gets these words: the LLMs as tool descriptions, the decision models as option
# descriptions. The embedding router uses labeled example requests instead.
AGENTS = {
    "banking": (
        "Bank accounts: balances, recent transactions, spending history, transfers, paying "
        "bills, bill due dates and amounts, minimum payments, interest rates, routing "
        "numbers, ordering checks, PIN changes, frozen or blocked accounts, and reporting "
        "fraud."
    ),
    "credit_cards": (
        "Credit cards: applying for a new card and the application's status, credit limits "
        "and limit changes, credit scores and how to improve them, APR, rewards balances "
        "and redeeming rewards, declined cards, lost or damaged cards, how long a "
        "replacement takes, expiration dates, and foreign transaction fees."
    ),
    "kitchen_and_dining": (
        "Food and restaurants: recipes, meal ideas, ingredient lists and substitutes, "
        "cooking times, how long food keeps, calories and nutrition facts, restaurant "
        "suggestions and reviews, how busy a restaurant is, whether it takes reservations, "
        "and booking, confirming or canceling a reservation."
    ),
    "home": (
        "Home and organizing: playing music, naming the song that is playing, skipping "
        "songs, updating playlists, to-do lists, shopping lists, reminders, calendar "
        "events, ordering items online and checking an order's status, and smart home "
        "devices."
    ),
    "auto_and_commute": (
        "Cars and getting around: directions, distance, traffic, current location, booking "
        "a ride, fuel level, which fuel to use, fuel economy, tire pressure, changing a "
        "tire, jump-starting a car, oil changes, and car maintenance."
    ),
    "travel": (
        "Travel: booking flights, hotels and rental cars, flight status, lost luggage, "
        "carry-on rules, visas, vaccines, travel alerts, telling the bank about a trip, "
        "exchange rates, time zones, plug types, translating words, and trip ideas."
    ),
    "utility": (
        "Everyday tools: the time, the date, the weather, alarms, timers, phone calls, text "
        "messages, finding a phone, sharing a location, math, unit conversions, word "
        "definitions, spelling, flipping a coin, and rolling dice."
    ),
    "work": (
        "Work and pay: time off (balance, days used, requests and their status), meetings "
        "(scheduling and checking them), payday, direct deposit, income, taxes, W-2 forms, "
        "401k rollovers, insurance benefits and changes, and the next holiday."
    ),
    "small_talk": (
        "Small talk with the assistant: greetings, goodbyes, thanks, jokes, fun facts, the "
        "meaning of life, and questions about the assistant itself, such as its name, age, "
        "maker, employer, hobbies, pets, where it is from, whether it is a bot, and what "
        "it can do."
    ),
    "meta": (
        "The assistant's settings and short replies: changing the assistant's name, the "
        "user's name and changing it, language, accent, talking speed, volume, whisper "
        "mode, syncing a device, resetting settings, repeating the last answer, and "
        "replies such as yes, no, maybe and cancel."
    ),
}
NONE_DESCRIPTION = "No agent above handles this request."

# The banking suite: what each of a bank's 8 customer-service agents handles, written from
# the 50 BANKING77 intents they cover. No description names one of the 27 held-out intents
# (docs/banking-design.md).
BANK_AGENTS = {
    "card_setup": (
        "Setting up cards: activating a new card, a new card that has not arrived yet, "
        "linking a found card back to the app, ordering a physical card and what it costs, "
        "ordering extra cards, replacing a card that is about to expire, changing the PIN, "
        "Visa or Mastercard, and the limits on disposable cards."
    ),
    "card_payments": (
        "Card payments and the statement: fees charged on a card payment, card payments "
        "the customer doesn't recognise, the wrong exchange rate on a card payment, "
        "declined card payments, pending card payments, card payments that were reverted, "
        "transactions charged twice, extra charges on the statement, and direct debits the "
        "customer doesn't recognise."
    ),
    "cash_withdrawals": (
        "Cash withdrawals: fees for taking out cash, cash withdrawals the customer doesn't "
        "recognise, declined cash withdrawals, pending cash withdrawals, receiving the "
        "wrong amount of cash, and the wrong exchange rate on a cash withdrawal."
    ),
    "transfers": (
        "Bank transfers: a balance not updated after a bank transfer, a beneficiary that "
        "is not allowed, canceling a transfer, declined or failed transfers, pending "
        "transfers, transfer fees, a transfer the recipient has not received, and how long "
        "a transfer takes."
    ),
    "top_ups": (
        "Topping up the account: automatic top-ups, pending top-ups, failed top-ups, "
        "reverted top-ups, verifying a top-up, topping up with Apple Pay or Google Pay, "
        "which cards and currencies a top-up accepts, and a balance not updated after a "
        "cheque or cash deposit."
    ),
    "currencies": (
        "Currencies and countries: the fee for exchanging currencies, exchanging "
        "currencies in the app, which currencies the account can hold, and which "
        "countries the bank serves."
    ),
    "refunds": (
        "Refunds: asking for a refund for something bought, and a refund that has not "
        "shown up in the account."
    ),
    "account": (
        "The account and its details: changing personal details, why the bank checks "
        "identity, and what to do when the customer's phone is lost or stolen."
    ),
}
# Per suite: the agents, who the triage agent works for, and what it says when it hands
# a request to no agent. In customer service a request no agent covers goes to a person.
SUITES = {
    "clinc": {
        "agents": AGENTS, "role": "a personal assistant",
        "no_tool_reply": "you can't help with that", "cache": "decision-model-routing",
    },
    "banking": {
        "agents": BANK_AGENTS, "role": "a bank's customer-service assistant",
        "no_tool_reply": "a person from the team will pick up the request",
        "cache": "decision-model-routing-banking",
    },
}

# From the OpenAI Agents SDK, src/agents/extensions/handoff_prompt.py on main, read on
# 2026-12-06 (UTC+7), copied word for word.
RECOMMENDED_PROMPT_PREFIX = (
    "# System context\n"
    "You are part of a multi-agent system called the Agents SDK, designed to make agent "
    "coordination and execution easy. Agents uses two primary abstraction: **Agents** and "
    "**Handoffs**. An agent encompasses instructions and tools and can hand off a "
    "conversation to another agent when appropriate. "
    "Handoffs are achieved by calling a handoff function, generally named "
    "`transfer_to_<agent_name>`. Transfers between agents are handled seamlessly in the background;"
    " do not mention or draw attention to these transfers in your conversation with the user.\n"
)


def triage_instructions(suite: str = "clinc", none_tool: bool = False) -> str:
    """The triage agent's instructions: the SDK's prefix, then my own words."""
    s = SUITES[suite]
    head = (
        f"\nYou are the triage agent of {s['role']}. Hand the user's request off to the "
        "one agent that handles it, by calling that agent's transfer tool. Each tool's "
        "description says what its agent handles. If no agent handles the request, call "
    )
    if none_tool:
        return RECOMMENDED_PROMPT_PREFIX + head + f"{NONE_TOOL_NAME}."
    return RECOMMENDED_PROMPT_PREFIX + head + (
        f"no tool. Instead, reply in one short sentence that {s['no_tool_reply']}."
    )


# llm_luna_none, added after the first results: the same triage agent with an explicit
# way to say none, a tool of its own, the way the decision models get a none option.
NONE_TOOL_NAME = "no_agent_fits"
NONE_TOOL = {
    "type": "function", "name": NONE_TOOL_NAME, "strict": True,
    "description": "Call this when no agent handles the request.",
    "parameters": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
}
TRIAGE_INSTRUCTIONS = triage_instructions("clinc")
TRIAGE_INSTRUCTIONS_NONE = triage_instructions("clinc", none_tool=True)
QUESTION = (
    "Which agent should handle the user's request? Each option says what its agent "
    "handles. Pick none if no agent handles the request."
)
# dm_api_scope, banking only: a yes or no question first, then a pick with no none option,
# as Google's and TypeSafe's decision-model docs suggest: "pair the choice question with
# a yes/no scope check" (https://aistudio.google.com/docs/decisions-api#best-practices)
# and the Companion Noul pattern (https://docs.typesafe.ai/patterns/companion-noul). The
# yes or no question can't see the other question's options, so it lists the agents
# itself.
SCOPE_QUESTION = (
    "Does one of these agents handle the user's request? Each line names an agent and "
    "says what it handles."
)
PICK_QUESTION = (
    "Which agent should handle the user's request? Each option says what its agent handles."
)
SCOPE_YES = 0.5

# US dollars per million tokens, from OpenAI's pricing page and model pages, read on
# 2026-12-06 (UTC+7). Uncached input is priced at the cache-write rate, which is above the
# plain input rate, so cost estimates come out a little high, never low. Output includes
# reasoning tokens. The Decisions API does not charge for output.
PRICES = {
    "gpt-6-luna": {"input": 0.125, "cached": 0.01, "output": 0.50},
    "gpt-6.2-sol": {"input": 2.50, "cached": 0.10, "output": 10.00},
    "decisions": {"input": 0.125, "cached": 0.01, "output": 0.0},
    "text-embedding-3-small": {"input": 0.02, "cached": 0.02, "output": 0.0},
}
LLM_MODELS = {
    "llm_luna": "gpt-6-luna", "llm_sol": "gpt-6.2-sol", "llm_luna_medium": "gpt-6-luna",
    "llm_luna_none": "gpt-6-luna",
}
DECISION_MODEL = "gpt-6-luna"
EMBED_MODEL = "text-embedding-3-small"
# The main LLM arms run at low reasoning effort, the lowest level gpt-6.2-sol accepts.
# llm_luna_medium runs gpt-6-luna at medium, its documented default, as a check on how
# much the effort setting changes the wait and the picks.
EFFORT = {"llm_luna": "low", "llm_sol": "low", "llm_luna_medium": "medium", "llm_luna_none": "low"}
MAX_OUTPUT_TOKENS = 1024
TOP_K = 3


def tool_name(agent: str) -> str:
    return f"transfer_to_{agent}"


def handoff_tools(suite: str = "clinc") -> list:
    """One tool per agent, named and described the way the Agents SDK's handoff() does."""
    return [
        {
            "type": "function", "name": tool_name(name), "strict": True,
            "description": f"Handoff to the {name} agent to handle the request. {desc}",
            "parameters": {
                "type": "object", "additionalProperties": False, "properties": {},
                "required": [],
            },
        }
        for name, desc in SUITES[suite]["agents"].items()
    ]


def choices(suite: str = "clinc") -> dict:
    out = dict(SUITES[suite]["agents"])
    out[NONE] = NONE_DESCRIPTION
    return out


def cost(usage: dict, prices: dict) -> float:
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    fresh = (usage.get("input_tokens", 0) or 0) - cached
    return (
        fresh * prices["input"] + cached * prices["cached"]
        + (usage.get("output_tokens", 0) or 0) * prices["output"]
    ) / 1e6


class RouteError(RuntimeError):
    """No usable answer. `status` holds the HTTP status, if there was one."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


class _Client:
    """One HTTPS connection, reused for every call, as an SDK client would."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.conn = http.client.HTTPSConnection(API_HOST, timeout=60)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _send(self, path: str, payload: dict):
        """Send a request and return (response, t0). Reopen a dropped connection once."""
        body = json.dumps(payload).encode()
        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                self.conn.request("POST", path, body=body, headers=self._headers())
                return self.conn.getresponse(), t0
            except (OSError, http.client.HTTPException):
                self.conn.close()
                self.conn = http.client.HTTPSConnection(API_HOST, timeout=60)
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    @staticmethod
    def _check(resp) -> None:
        if resp.status != 200:
            detail = resp.read()[:400].decode("utf-8", "replace")
            retry = resp.getheader("retry-after")
            raise RouteError(
                f"HTTP {resp.status}: {detail}", resp.status,
                float(retry) if retry and retry.replace(".", "", 1).isdigit() else None,
            )

    def close(self) -> None:
        self.conn.close()


class LLMRouter(_Client):
    """A triage agent on the Responses API. The pick is known when the first output item
    starts: a transfer_to_<agent> call, or a message, which means none."""

    def __init__(self, api_key: str, arm: str, suite: str = "clinc"):
        super().__init__(api_key)
        self.name, self.model, self.suite = arm, LLM_MODELS[arm], suite
        self.agents = SUITES[suite]["agents"]
        self.tools = handoff_tools(suite)
        self.instructions = triage_instructions(suite)
        if arm == "llm_luna_none":
            self.tools = self.tools + [NONE_TOOL]
            self.instructions = triage_instructions(suite, none_tool=True)

    def payload(self, text: str) -> dict:
        return {
            "model": self.model, "instructions": self.instructions,
            "input": [{"role": "user", "content": text}],
            "tools": self.tools, "tool_choice": "auto", "parallel_tool_calls": False,
            "reasoning": {"effort": EFFORT[self.name]}, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False, "stream": True,
            "prompt_cache_key": f"{SUITES[self.suite]['cache']}-{self.model}",
        }

    def route(self, text: str) -> dict:
        resp, t0 = self._send("/v1/responses", self.payload(text))
        self._check(resp)
        decided_s, first_kind, final, data_lines = None, None, None, []
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
                continue
            if line or not data_lines:
                continue
            msg = json.loads("\n".join(data_lines))
            data_lines = []
            kind = msg.get("type", "")
            item = msg.get("item") or {}
            if (
                decided_s is None and kind == "response.output_item.added"
                and item.get("type") in ("function_call", "message")
            ):
                decided_s = time.perf_counter() - t0
                first_kind = item.get("name") if item.get("type") == "function_call" else "message"
            if kind in ("response.completed", "response.failed", "response.incomplete"):
                final = msg["response"]
            if kind == "error":
                raise RouteError(f"stream error: {str(msg)[:300]}")
        latency = time.perf_counter() - t0
        if final is None:
            raise RouteError("the stream ended without a final response")
        output = final.get("output") or []
        calls = [o.get("name") for o in output if o.get("type") == "function_call"]
        texts = [
            "".join(p.get("text", "") for p in (o.get("content") or []))
            for o in output if o.get("type") == "message"
        ]
        if calls and calls[0] == NONE_TOOL_NAME and self.name == "llm_luna_none":
            choice = NONE
        elif calls:
            name = calls[0]
            if not name.startswith("transfer_to_") or name[len("transfer_to_"):] not in self.agents:
                raise RouteError(f"unknown tool {name}")
            choice = name[len("transfer_to_"):]
        elif texts:
            choice = NONE
        else:
            raise RouteError(f"no tool call and no reply, status {final.get('status')}")
        usage = final.get("usage") or {}
        return {
            "choice": choice,
            "decided_s": round(decided_s if decided_s is not None else latency, 4),
            "latency_s": round(latency, 4), "status": final.get("status"),
            "first_output": first_kind, "tool_calls": calls,
            "reply": (texts[0][:200] if texts else None),
            "input_tokens": usage.get("input_tokens"),
            "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "cost_usd": round(cost(usage, PRICES[self.model]), 7),
            "request_id": resp.getheader("x-request-id"),
        }


class DecisionsRouter(_Client):
    """OpenAI's Decisions API: one choice question, the agents plus none."""

    name = "dm_api"

    def __init__(self, api_key: str, suite: str = "clinc"):
        super().__init__(api_key)
        self.suite = suite

    def payload(self, text: str) -> dict:
        return {
            "model": DECISION_MODEL, "input": [{"role": "user", "content": text}],
            "questions": [{
                "type": "choice", "name": "route", "instructions": QUESTION,
                "choices": [{"value": k, "description": v} for k, v in choices(self.suite).items()],
            }],
            "prompt_cache_key": f"{SUITES[self.suite]['cache']}-decisions",
        }

    def _answers(self, text: str):
        resp, t0 = self._send("/v1/decisions", self.payload(text))
        self._check(resp)
        raw = resp.read()
        latency = time.perf_counter() - t0
        data = json.loads(raw)
        return data, {a.get("name"): a for a in data.get("answers", [])}, latency, resp

    @staticmethod
    def _usage(data: dict, latency: float, resp) -> dict:
        usage = data.get("usage") or {}
        return {
            "decided_s": round(latency, 4), "latency_s": round(latency, 4),
            "input_tokens": usage.get("input_tokens"),
            "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
            "cost_usd": round(cost(usage, PRICES["decisions"]), 7),
            "request_id": resp.getheader("x-request-id"),
        }

    def route(self, text: str) -> dict:
        data, answers, latency, resp = self._answers(text)
        answer = answers.get("route")
        if not answer or answer.get("type") != "choice":
            raise RouteError(f"no choice in the answer: {str(answer)[:300]}")
        out = {
            "choice": answer["choice"],
            "probs": {p["value"]: round(p["probability"], 6) for p in answer["probabilities"]},
        }
        if self.suite != "clinc":
            out["confidence"] = answer.get("confidence")
        return {**out, **self._usage(data, latency, resp)}


class DecisionsScopeRouter(DecisionsRouter):
    """dm_api_scope: a yes or no question and a pick among the agents, in one call. The
    model answers both. My code turns a yes below SCOPE_YES into none."""

    name = "dm_api_scope"

    def payload(self, text: str) -> dict:
        agents = SUITES[self.suite]["agents"]
        listing = "\n".join(f"- {k}: {v}" for k, v in agents.items())
        return {
            "model": DECISION_MODEL, "input": [{"role": "user", "content": text}],
            "questions": [
                {"type": "predicate", "name": "in_scope",
                 "instructions": f"{SCOPE_QUESTION}\n{listing}"},
                {"type": "choice", "name": "route", "instructions": PICK_QUESTION,
                 "choices": [{"value": k, "description": v} for k, v in agents.items()]},
            ],
            "prompt_cache_key": f"{SUITES[self.suite]['cache']}-decisions-scope",
        }

    def route(self, text: str) -> dict:
        """A no makes the answer none, whatever the pick question returned. The API often
        refuses the pick when no agent fits. A yes needs a pick."""
        data, answers, latency, resp = self._answers(text)
        scope, answer = answers.get("in_scope"), answers.get("route")
        if not scope or scope.get("type") != "predicate":
            raise RouteError(f"no yes-or-no answer: {str(data.get('answers'))[:300]}")
        p_yes = round(scope["probability"], 6)
        picked = answer if answer and answer.get("type") == "choice" else None
        if p_yes >= SCOPE_YES and picked is None:
            raise RouteError(f"yes, but no choice in the answer: {str(data.get('answers'))[:300]}")
        return {
            "choice": picked["choice"] if p_yes >= SCOPE_YES else NONE,
            "p_in_scope": p_yes, "agent_pick": picked["choice"] if picked else None,
            "probs": (
                {p["value"]: round(p["probability"], 6) for p in picked["probabilities"]}
                if picked else {}
            ),
            "confidence": picked.get("confidence") if picked else None,
            "pick_answer": picked["type"] if picked else (answer or {}).get("type"),
            **self._usage(data, latency, resp),
        }


class EmbeddingRouter(_Client):
    """Embed the request and score each agent by the mean cosine similarity of its 3 most
    similar labeled examples. The top agent wins. The examples are embedded once and
    cached. That call is not part of any request's wait."""

    name = "embed"

    def __init__(self, api_key: str, examples: list, cache_path=None, suite: str = "clinc"):
        super().__init__(api_key)
        import numpy as np

        self.np = np
        self.agent_names = list(SUITES[suite]["agents"])
        self.agents = [e["agent"] for e in examples]
        vecs = None
        if cache_path is not None and cache_path.exists():
            cached = json.loads(cache_path.read_text())
            if cached.get("texts") == [e["text"] for e in examples] and cached.get("model") == EMBED_MODEL:
                vecs = np.array(cached["vectors"], dtype=np.float32)
        if vecs is None:
            vecs, self.setup_cost = [], 0.0
            for start in range(0, len(examples), 500):
                batch = [e["text"] for e in examples[start:start + 500]]
                out, _ = self._embed(batch)
                vecs += out["vectors"]
                self.setup_cost += out["cost"]
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps({
                    "model": EMBED_MODEL, "texts": [e["text"] for e in examples], "vectors": vecs,
                }))
            vecs = np.array(vecs, dtype=np.float32)
        else:
            self.setup_cost = 0.0
        self.matrix = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def _embed(self, texts: list):
        resp, t0 = self._send("/v1/embeddings", {"model": EMBED_MODEL, "input": texts})
        self._check(resp)
        data = json.loads(resp.read())
        latency = time.perf_counter() - t0
        vectors = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        usage = data.get("usage") or {}
        tokens = usage.get("prompt_tokens") or usage.get("total_tokens") or 0
        return {
            "vectors": vectors, "tokens": tokens,
            "cost": tokens * PRICES[EMBED_MODEL]["input"] / 1e6,
            "request_id": resp.getheader("x-request-id"),
        }, latency

    def scores(self, vector) -> dict:
        np = self.np
        v = np.asarray(vector, dtype=np.float32)
        sims = self.matrix @ (v / np.linalg.norm(v))
        out = {}
        for agent in self.agent_names:
            idx = [i for i, a in enumerate(self.agents) if a == agent]
            top = np.sort(sims[idx])[-TOP_K:]
            out[agent] = round(float(top.mean()), 6)
        return out

    def route(self, text: str) -> dict:
        t0 = time.perf_counter()
        out, api_s = self._embed([text])
        scores = self.scores(out["vectors"][0])
        latency = time.perf_counter() - t0
        best = max(scores, key=scores.get)
        return {
            "choice": best, "scores": scores, "decided_s": round(latency, 4),
            "latency_s": round(latency, 4), "api_s": round(api_s, 4),
            "input_tokens": out["tokens"], "cost_usd": round(out["cost"], 8),
            "request_id": out["request_id"],
        }
