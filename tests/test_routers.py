"""Checks for routers.py. None of them call an API or load a model."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import routers  # noqa: E402


def sse(*events) -> list:
    """Server-sent event lines, the way the Responses API streams them."""
    lines = []
    for ev in events:
        lines += [f"event: {ev['type']}\n".encode(), f"data: {json.dumps(ev)}\n".encode(), b"\n"]
    return lines


def completed(output, usage=None) -> dict:
    return {"type": "response.completed", "response": {
        "status": "completed", "output": output,
        "usage": usage or {"input_tokens": 1100, "input_tokens_details": {"cached_tokens": 1024},
                           "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 0}},
    }}


class FakeStream:
    def __init__(self, status, lines=None, body=b""):
        self.status, self.lines, self.body = status, list(lines or []), body

    def readline(self):
        return self.lines.pop(0) if self.lines else b""

    def read(self):
        return self.body

    def getheader(self, name):
        return {"x-request-id": "req_1"}.get(name)


class FakeConn:
    def __init__(self, response):
        self.response, self.sent = response, []

    def request(self, method, path, body=None, headers=None):
        self.sent.append((method, path, json.loads(body)))

    def getresponse(self):
        return self.response

    def close(self):
        pass


def llm(arm, response):
    r = routers.LLMRouter("sk-test", arm)
    r.conn = FakeConn(response)
    return r


class ToolTests(unittest.TestCase):
    def test_one_handoff_tool_per_agent_named_like_the_agents_sdk(self):
        tools = routers.handoff_tools()
        self.assertEqual([t["name"] for t in tools], [f"transfer_to_{a}" for a in routers.AGENTS])
        self.assertTrue(tools[0]["description"].startswith("Handoff to the banking agent to handle the request. "))
        self.assertEqual(tools[0]["parameters"]["properties"], {})

    def test_every_router_sees_the_same_agent_words(self):
        tools = {t["name"]: t["description"] for t in routers.handoff_tools()}
        for agent, desc in routers.AGENTS.items():
            self.assertIn(desc, tools[f"transfer_to_{agent}"])
            self.assertEqual(routers.choices()[agent], desc)
        self.assertEqual(list(routers.choices())[-1], routers.NONE)

    def test_payloads(self):
        p = routers.LLMRouter("k", "llm_sol").payload("hi")
        self.assertEqual((p["model"], p["reasoning"], p["parallel_tool_calls"]), ("gpt-6.2-sol", {"effort": "low"}, False))
        self.assertTrue(p["instructions"].startswith("# System context"))
        self.assertEqual(routers.LLMRouter("k", "llm_luna_medium").payload("hi")["reasoning"], {"effort": "medium"})
        none = routers.LLMRouter("k", "llm_luna_none").payload("hi")
        self.assertEqual(none["tools"][-1]["name"], routers.NONE_TOOL_NAME)
        d = routers.DecisionsRouter("k").payload("hi")
        self.assertEqual(d["questions"][0]["choices"][-1]["value"], routers.NONE)
        self.assertEqual(len(d["questions"][0]["choices"]), 11)


class LLMParseTests(unittest.TestCase):
    def test_a_transfer_call_is_a_pick(self):
        item = {"type": "function_call", "name": "transfer_to_travel", "arguments": "{}"}
        r = llm("llm_luna", FakeStream(200, sse(
            {"type": "response.output_item.added", "item": item}, completed([item]))))
        out = r.route("book me a flight")
        self.assertEqual((out["choice"], out["first_output"]), ("travel", "transfer_to_travel"))
        self.assertLessEqual(out["decided_s"], out["latency_s"])
        # 76 fresh tokens at the cache-write price, 1,024 cached, 20 out
        self.assertAlmostEqual(out["cost_usd"], (76 * 0.125 + 1024 * 0.01 + 20 * 0.5) / 1e6, places=7)

    def test_a_reply_without_a_call_means_none(self):
        msg = {"type": "message", "content": [{"type": "output_text", "text": "I can't help with that."}]}
        r = llm("llm_sol", FakeStream(200, sse(
            {"type": "response.output_item.added", "item": {"type": "message"}}, completed([msg]))))
        out = r.route("what is the population of chile")
        self.assertEqual((out["choice"], out["first_output"]), ("none", "message"))
        self.assertEqual(out["reply"], "I can't help with that.")

    def test_the_none_tool_means_none_only_for_its_arm(self):
        item = {"type": "function_call", "name": routers.NONE_TOOL_NAME, "arguments": "{}"}
        events = sse({"type": "response.output_item.added", "item": item}, completed([item]))
        self.assertEqual(llm("llm_luna_none", FakeStream(200, list(events))).route("x")["choice"], "none")
        with self.assertRaises(routers.RouteError):
            llm("llm_luna", FakeStream(200, list(events))).route("x")

    def test_errors(self):
        with self.assertRaises(routers.RouteError) as cm:
            llm("llm_luna", FakeStream(429, body=b'{"error": "rate limit"}')).route("x")
        self.assertEqual(cm.exception.status, 429)
        with self.assertRaises(routers.RouteError):
            llm("llm_luna", FakeStream(200, sse(completed([])))).route("x")


class DecisionsTests(unittest.TestCase):
    def test_parse(self):
        body = json.dumps({
            "answers": [{"type": "choice", "name": "route", "choice": "none",
                         "probabilities": [{"value": "none", "probability": 0.81},
                                           {"value": "travel", "probability": 0.19}]}],
            "usage": {"input_tokens": 709, "input_tokens_details": {"cached_tokens": 0}},
        }).encode()
        r = routers.DecisionsRouter("k")
        r.conn = FakeConn(FakeStream(200, body=body))
        out = r.route("what is the population of chile")
        self.assertEqual(out["choice"], "none")
        self.assertEqual(out["probs"], {"none": 0.81, "travel": 0.19})
        self.assertAlmostEqual(out["cost_usd"], 709 * 0.125 / 1e6, places=7)
        self.assertEqual(r.conn.sent[0][1], "/v1/decisions")

    def test_no_choice_is_an_error(self):
        r = routers.DecisionsRouter("k")
        r.conn = FakeConn(FakeStream(200, body=b'{"answers": []}'))
        with self.assertRaises(routers.RouteError):
            r.route("x")


class BankingTests(unittest.TestCase):
    def test_the_first_test_keeps_its_words(self):
        self.assertTrue(routers.TRIAGE_INSTRUCTIONS.endswith(
            "\nYou are the triage agent of a personal assistant. Hand the user's request off to "
            "the one agent that handles it, by calling that agent's transfer tool. Each tool's "
            "description says what its agent handles. If no agent handles the request, call no "
            "tool. Instead, reply in one short sentence that you can't help with that."
        ))
        self.assertTrue(routers.TRIAGE_INSTRUCTIONS_NONE.endswith(
            "If no agent handles the request, call no_agent_fits."
        ))
        self.assertEqual(
            routers.LLMRouter("k", "llm_luna").payload("x")["prompt_cache_key"],
            "decision-model-routing-gpt-6-luna",
        )

    def test_banking_routers_see_the_8_bank_agents(self):
        p = routers.LLMRouter("k", "llm_luna", "banking").payload("x")
        self.assertEqual([t["name"] for t in p["tools"]],
                         [f"transfer_to_{a}" for a in routers.BANK_AGENTS])
        self.assertIn("triage agent of a bank's customer-service assistant", p["instructions"])
        self.assertTrue(p["instructions"].endswith(
            "reply in one short sentence that a person from the team will pick up the request."
        ))
        d = routers.DecisionsRouter("k", "banking").payload("x")
        self.assertEqual([c["value"] for c in d["questions"][0]["choices"]],
                         list(routers.BANK_AGENTS) + ["none"])

    def test_scope_payload_asks_yes_or_no_then_a_pick_with_no_none(self):
        q = routers.DecisionsScopeRouter("k", "banking").payload("x")["questions"]
        self.assertEqual([(x["type"], x["name"]) for x in q], [("predicate", "in_scope"), ("choice", "route")])
        for agent, desc in routers.BANK_AGENTS.items():
            self.assertIn(f"- {agent}: {desc}", q[0]["instructions"])
        self.assertEqual([c["value"] for c in q[1]["choices"]], list(routers.BANK_AGENTS))

    def scope(self, p_yes, refusal=False, pick_refused=False):
        answers = [
            {"type": "refusal", "name": "in_scope"} if refusal
            else {"type": "predicate", "name": "in_scope", "probability": p_yes},
            {"type": "refusal", "name": "route"} if pick_refused
            else {"type": "choice", "name": "route", "choice": "refunds", "confidence": 0.7,
                  "probabilities": [{"value": "refunds", "probability": 0.8},
                                    {"value": "transfers", "probability": 0.2}]},
        ]
        r = routers.DecisionsScopeRouter("k", "banking")
        r.conn = FakeConn(FakeStream(200, body=json.dumps({
            "answers": answers, "usage": {"input_tokens": 900}}).encode()))
        return r.route("where is my refund")

    def test_scope_says_none_below_half(self):
        out = self.scope(0.5)
        self.assertEqual((out["choice"], out["agent_pick"], out["confidence"]), ("refunds", "refunds", 0.7))
        out = self.scope(0.49)
        self.assertEqual((out["choice"], out["agent_pick"], out["p_in_scope"]), ("none", "refunds", 0.49))
        with self.assertRaises(routers.RouteError) as cm:
            self.scope(0.9, refusal=True)
        self.assertIn("refusal", str(cm.exception))

    def test_a_no_makes_none_even_when_the_pick_is_refused(self):
        out = self.scope(0.0, pick_refused=True)
        self.assertEqual((out["choice"], out["agent_pick"], out["probs"]), ("none", None, {}))
        self.assertEqual(out["pick_answer"], "refusal")
        with self.assertRaises(routers.RouteError) as cm:
            self.scope(0.9, pick_refused=True)
        self.assertIn("refusal", str(cm.exception))

    def test_banking_decisions_save_confidence(self):
        body = json.dumps({"answers": [{"type": "choice", "name": "route", "choice": "none",
                                        "confidence": 0.93,
                                        "probabilities": [{"value": "none", "probability": 0.9}]}]})
        r = routers.DecisionsRouter("k", "banking")
        r.conn = FakeConn(FakeStream(200, body=body.encode()))
        self.assertEqual(r.route("x")["confidence"], 0.93)
        r = routers.DecisionsRouter("k")
        r.conn = FakeConn(FakeStream(200, body=body.encode()))
        self.assertNotIn("confidence", r.route("x"))


if __name__ == "__main__":
    unittest.main()
