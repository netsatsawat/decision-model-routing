"""Checks that analyze.py and analyze_banking.py each read only their own test's calls
when one set of run files holds both, as out/runs/ does after make run-api and
make run-banking. No API."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402
import analyze_banking  # noqa: E402

# Real ids from data/items.jsonl and data/banking/items.jsonl. The first test's raw lines
# have no "suite" field, the bank test's say "banking".
CLINC = [
    {"item": "test-0000", "split": "test", "arm": "llm_luna", "pass": 1,
     "choice": "auto_and_commute", "decided_s": 0.5, "cost_usd": 0.0001},
] + [
    {"item": "val-0132", "split": "val", "arm": "dm_api", "pass": 1,
     "choice": "small_talk", "probs": {"small_talk": 0.99}, "decided_s": 0.3,
     "cost_usd": 0.0001}
] * 60
BANK = [
    {"item": "b-test-0661", "split": "test", "suite": "banking", "arm": "llm_luna",
     "pass": 1, "choice": "card_setup", "decided_s": 0.6, "cost_usd": 0.0001},
] + [
    {"item": "b-val-0378", "split": "val", "suite": "banking", "arm": "dm_api", "pass": 1,
     "choice": "none", "probs": {"none": 0.99}, "decided_s": 0.3, "cost_usd": 0.0001}
] * 60


def write(folder: str, name: str, rows: list) -> str:
    path = Path(folder) / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


class MixedRunTests(unittest.TestCase):
    def test_analyze_skips_bank_test_calls(self):
        with tempfile.TemporaryDirectory() as d:
            res = analyze.analyze([write(d, "mixed.jsonl", CLINC + BANK)])
        self.assertEqual(res["data"]["raw_calls"], len(CLINC))
        self.assertEqual(res["cuts"]["dm_api"]["val_calls"], 60)
        self.assertEqual(res["arms"]["llm_luna"]["fit"]["right"]["rate"], 1.0)

    def test_analyze_banking_skips_first_test_calls(self):
        with tempfile.TemporaryDirectory() as d:
            res = analyze_banking.analyze([write(d, "mixed.jsonl", BANK + CLINC)])
        self.assertEqual(res["data"]["raw_calls"], len(BANK))
        self.assertEqual(res["cuts"]["dm_api"]["val_calls"], 60)
        self.assertEqual(res["arms"]["llm_luna"]["high_stakes"]["caught"]["rate"], 0.0)

    def test_files_with_only_the_other_tests_calls_stop_with_a_message(self):
        for main, rows in ((analyze.main, BANK), (analyze_banking.main, CLINC)):
            with self.subTest(main=main.__module__), tempfile.TemporaryDirectory() as d:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    out = str(Path(d) / "out")
                    code = main([write(d, "other.jsonl", rows), "--out", out])
                self.assertEqual(code, 2)
                self.assertIn("hold no", err.getvalue())
                self.assertFalse((Path(d) / "out").exists())


if __name__ == "__main__":
    unittest.main()
