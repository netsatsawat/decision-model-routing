"""Checks for run.py's rules on retrying a failed call. None of them call an API."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import routers  # noqa: E402
import run  # noqa: E402


class Failing:
    """A router whose first `times` calls fail with the same error."""

    def __init__(self, err, times=99):
        self.err, self.times, self.calls = err, times, 0

    def route(self, text):
        self.calls += 1
        if self.calls <= self.times:
            raise self.err
        return {"choice": "travel"}


class CallTests(unittest.TestCase):
    def test_a_bad_key_or_no_credit_stops_the_run(self):
        for err in (routers.RouteError("HTTP 401", 401),
                    routers.RouteError('HTTP 429: {"code": "insufficient_quota"}', 429)):
            with self.subTest(status=err.status), self.assertRaises(run.Stop):
                run.call(Failing(err), "x")

    def test_a_server_error_is_retried_then_recorded(self):
        with mock.patch.object(run.time, "sleep") as sleep:
            out = run.call(Failing(routers.RouteError("HTTP 503", 503)), "x")
        self.assertEqual((out["http_status"], out["attempts"]), (503, run.RETRIES + 1))
        self.assertEqual(sleep.call_count, run.RETRIES)

    def test_a_refusal_is_retried_then_recorded(self):
        err = routers.RouteError("no choice in the answer: {'type': 'refusal', 'name': 'route'}")
        with mock.patch.object(run.time, "sleep"):
            out = run.call(Failing(err), "x")
        self.assertEqual(out["attempts"], run.RETRIES + 1)
        self.assertIn("refusal", out["error"])

    def test_a_rate_limit_waits_as_told_and_then_succeeds(self):
        err = routers.RouteError("HTTP 429: rate limit", 429, retry_after=0.25)
        with mock.patch.object(run.time, "sleep") as sleep:
            out = run.call(Failing(err, times=1), "x")
        self.assertEqual(out, {"choice": "travel", "attempts": 2})
        sleep.assert_called_once_with(0.25)


class SuiteTests(unittest.TestCase):
    def test_the_scope_router_runs_only_on_banking(self):
        with self.assertRaises(ValueError):
            run.build("dm_api_scope", "k", "clinc")
        self.assertIsInstance(run.build("dm_api_scope", "k", "banking"), routers.DecisionsScopeRouter)

    def test_banking_items_load_from_their_own_folder(self):
        test = run.load_items("test", "banking")
        self.assertEqual(len(test), 1001)
        self.assertTrue(all(it["id"].startswith("b-test-") for it in test))


if __name__ == "__main__":
    unittest.main()
