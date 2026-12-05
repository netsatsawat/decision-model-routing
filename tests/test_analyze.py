"""Checks for analyze.py on small made-up calls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402

ITEMS = {
    "v1": {"gold": "travel"}, "v2": {"gold": "none"}, "v3": {"gold": "banking"},
    "t1": {"gold": "travel"}, "t2": {"gold": "none"},
}


def dm(item, choice, p, pss=1, wait=0.3, cost=0.0001):
    return {"item": item, "pass": pss, "choice": choice, "probs": {choice: p},
            "decided_s": wait, "cost_usd": cost}


class MathTests(unittest.TestCase):
    def test_quantile_interpolates(self):
        self.assertEqual(analyze.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(analyze.quantile([5], 0.95), 5)

    def test_mcnemar_exact(self):
        self.assertEqual(analyze.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(analyze.mcnemar_exact(0, 6), 2 / 64)
        self.assertAlmostEqual(analyze.mcnemar_exact(3, 3), 1.0)


class CutTests(unittest.TestCase):
    def test_pick_with_a_cut(self):
        self.assertEqual(analyze.pick(dm("v1", "travel", 0.7), 0.8), "unsure")
        self.assertEqual(analyze.pick(dm("v1", "travel", 0.9), 0.8), "travel")
        emb = {"choice": "travel", "scores": {"travel": 0.4}}
        self.assertEqual(analyze.pick(emb, 0.5, "embed"), "none")

    def test_decision_cut_is_the_lowest_that_reaches_the_target(self):
        rows = [dm("v1", "travel", 0.99)] * 60 + [dm("v2", "travel", 0.6)] * 10 + [dm("v3", "banking", 0.9)] * 40
        arm = analyze.Arm(rows)
        cut = analyze.fit_cut(arm, ITEMS, "dm")
        # At 0.6 or below, 10 wrong picks of 110 (91%). Above 0.6, all 100 accepted are right.
        self.assertEqual(cut["cut"], 0.61)
        self.assertEqual(cut["accepted_right"], 1.0)

    def test_fallback_takes_the_other_router_below_the_cut(self):
        d = analyze.Arm([dm("t1", "travel", 0.95), dm("t2", "travel", 0.5, wait=0.3)])
        f = analyze.Arm([dm("t1", "travel", 1.0, wait=0.8), dm("t2", "none", 1.0, wait=0.8, cost=0.003)])
        out = analyze.cascade(d, f, 0.9)
        self.assertEqual(out["t1"][0]["choice"], "travel")
        self.assertFalse(out["t1"][0]["escalated"])
        self.assertEqual(out["t2"][0]["choice"], "none")
        self.assertAlmostEqual(out["t2"][0]["decided_s"], 1.1)
        self.assertAlmostEqual(out["t2"][0]["cost_usd"], 0.0031)

    def test_rates_average_over_requests_and_passes(self):
        by_item = {"t1": [dm("t1", "travel", 1, 1), dm("t1", "none", 1, 2)], "t2": [dm("t2", "none", 1)]}
        fit = analyze.rates(by_item, ITEMS, ["t1"], analyze.pick)
        self.assertEqual(fit["right"]["rate"], 0.5)
        self.assertEqual(fit["said_none"]["rate"], 0.5)
        self.assertEqual(analyze.rates(by_item, ITEMS, ["t2"], analyze.pick)["caught"]["rate"], 1.0)

    def test_break_even_share(self):
        # On t1, a is right half the time and b always. On t2, only a says none.
        a = {
            "t1": [dm("t1", "travel", 1, 1), dm("t1", "none", 1, 2)],
            "t2": [dm("t2", "none", 1)]
        }
        b = {"t1": [dm("t1", "travel", 1)], "t2": [dm("t2", "travel", 1)]}
        out = analyze.break_even(a, b, ITEMS, ["t1"], ["t2"], analyze.pick, analyze.pick)
        self.assertAlmostEqual(out["share"], 0.5 / (0.5 + 1.0), places=6)
        # Flipped, the first router says none less often, so it makes fewer mistakes only
        # when under a third of requests fit none. No share exists above which it does
        # better, and break_even returns 1.
        flipped = analyze.break_even(
            b, a, ITEMS, ["t1"], ["t2"], analyze.pick, analyze.pick
        )
        self.assertEqual(flipped["share"], 1.0)


class FailedArmTests(unittest.TestCase):
    def test_an_arm_whose_calls_all_failed_is_counted_but_not_summarized(self):
        rows = [
            {"item": "test-0000", "split": "test", "arm": "dm_api", "pass": 1,
             "error": "HTTP 503", "http_status": 503, "attempts": 5},
            {"item": "test-0000", "split": "test", "arm": "llm_luna", "pass": 1,
             "choice": "auto_and_commute", "decided_s": 0.5, "cost_usd": 0.0001},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            res = analyze.analyze([str(path)])
        self.assertEqual(res["errors"]["dm_api/test"], 1)
        self.assertNotIn("dm_api", res["arms"])
        self.assertEqual(res["arms"]["llm_luna"]["fit"]["right"]["rate"], 1.0)
        self.assertIn("llm_luna", analyze.markdown(res))


if __name__ == "__main__":
    unittest.main()
