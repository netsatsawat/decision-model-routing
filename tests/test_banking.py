"""Checks for prepare_banking.py and analyze_banking.py on small made-up data. No API."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402
import analyze_banking  # noqa: E402
import prepare_banking as pb  # noqa: E402
import routers  # noqa: E402


class DesignTests(unittest.TestCase):
    def test_the_intent_lists_add_up(self):
        intent_agent = pb.check_design()
        self.assertEqual(len(intent_agent), 50)
        self.assertEqual((len(pb.FLAGGED), len(pb.NOT_FLAGGED), len(pb.HIGH_STAKES)), (21, 6, 7))
        self.assertEqual(list(pb.AGENT_INTENTS), list(routers.BANK_AGENTS))

    def test_build_draws_the_planned_counts_with_no_overlap(self):
        intent_agent = pb.check_design()
        intents = list(intent_agent) + pb.HELD_OUT
        train = [(f"train {i} {n}", i) for i in intents for n in range(30)]
        test = [(f"test {i} {n}", i) for i in intents for n in range(40)]
        train.append(("test card_arrival 0", "card_arrival"))   # a text in both splits
        oos = [f"off {n}" for n in range(500)]
        items, examples = pb.build(train, test, oos, intent_agent)
        kinds = {}
        for it in items:
            kinds[(it["split"], it["kind"])] = kinds.get((it["split"], it["kind"]), 0) + 1
        self.assertEqual(kinds, {
            ("test", "fit"): 500, ("test", "ontopic"): 351, ("test", "offtopic"): 150,
            ("val", "fit"): 200, ("val", "ontopic"): 108, ("val", "offtopic"): 100,
        })
        texts = [it["text"] for it in items]
        self.assertEqual(len(set(texts)), len(texts))
        self.assertFalse({e["text"] for e in examples} & set(texts))
        self.assertEqual(len(examples), 500)
        for it in items:
            self.assertEqual(it["gold"] == "none", it["kind"] != "fit")
            self.assertEqual(it["high_stakes"], it["intent"] in pb.HIGH_STAKES)


class AnalysisTests(unittest.TestCase):
    def test_scope_pick_probability(self):
        yes = {"choice": "refunds", "p_in_scope": 0.8, "probs": {"refunds": 0.5}}
        no = {"choice": "none", "p_in_scope": 0.3, "probs": {"refunds": 0.9}}
        self.assertAlmostEqual(analyze.prob(yes), 0.4)
        self.assertAlmostEqual(analyze.prob(no), 0.7)
        self.assertEqual(analyze.prob({"choice": "x", "probs": {"x": 0.6}}), 0.6)

    def test_below_the_cut_goes_to_a_person(self):
        answer = analyze_banking.to_person(0.8)
        self.assertEqual(answer({"choice": "refunds", "probs": {"refunds": 0.7}}), "none")
        self.assertEqual(answer({"choice": "refunds", "probs": {"refunds": 0.9}}), "refunds")
        self.assertEqual(answer({"choice": "none", "probs": {"none": 0.95}}), "none")

    def test_matched_cut_uses_the_decision_models_share(self):
        items = {f"v{i}": {"gold": "refunds" if i < 10 else "none"} for i in range(12)}
        # dm_api sends 4 of its 10 fitting calls to a person: 2 below the cut, 2 picked none
        dm = [{"item": f"v{i}", "pass": 1, "choice": "refunds", "probs": {"refunds": 0.99}}
              for i in range(6)]
        dm += [{"item": f"v{i}", "pass": 1, "choice": "refunds", "probs": {"refunds": 0.5}}
               for i in (6, 7)]
        dm += [{"item": f"v{i}", "pass": 1, "choice": "none", "probs": {"none": 0.9}}
               for i in (8, 9, 10, 11)]
        emb = [{"item": f"v{i}", "pass": 1, "choice": "refunds", "scores": {"refunds": i / 10}}
               for i in range(12)]
        cut, d = analyze_banking.matched_embed_cut(analyze.Arm(dm), analyze.Arm(emb), items, 0.9)
        self.assertEqual(d["dm_api_val_fit_to_person"], 0.4)
        self.assertEqual(cut, 0.4)
        self.assertEqual(d["embed_val_fit_to_person"], 0.4)
        self.assertEqual(d["val_fit_calls"], 10)


if __name__ == "__main__":
    unittest.main()
