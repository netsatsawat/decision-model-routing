"""Send every request to every router and record each pick, its wait and its cost.

    export OPENAI_API_KEY=...
    .venv/bin/python run.py --arms llm_luna llm_sol dm_api embed --split test \
        --passes 1 2 --shard 0 --shards 4 --max-cost 2.5

Each process takes every request whose position modulo --shards equals --shard. For each
request it calls the routers one after another, in a shuffled order, so every router is
timed under the same network conditions. Run the shards side by side to finish sooner.
Each pass shuffles the requests again with its own seed.

Before the counted calls, each router answers one warm-up request, which analyze.py
leaves out, so the first counted call does not pay for opening the connection. Every call
is one line in out/runs/<date>-<time>-<split>-s<shard>.jsonl (UTC). My runs are in
data/raw/.

--suite banking runs the second test, a bank's customer service (docs/banking-design.md),
on data/banking/. Its files are named out/runs/<date>-<time>-banking-<split>-s<shard>.jsonl,
and my runs are in data/banking/raw/.

The routers need only the standard library, except embed, which needs numpy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import routers

ROOT = Path(__file__).resolve().parent
ARMS = (
    "llm_luna", "llm_sol", "llm_luna_medium", "dm_api", "embed", "llm_luna_none", "dm_api_scope"
)
DATA = {"clinc": ROOT / "data", "banking": ROOT / "data" / "banking"}
# According to OpenAI's error-codes guide, a retry does not fix these 429 errors.
BILLING_429 = (
    "insufficient_quota", "credit_balance_exhausted",
    "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
)
RETRIES = 4
WARMUP_TEXT = "hello there"


class Stop(RuntimeError):
    """An error that every later call would repeat, such as a bad key or no credit."""


def load_items(split: str, suite: str = "clinc") -> list:
    with (DATA[suite] / "items.jsonl").open() as fh:
        rows = [json.loads(line) for line in fh]
    return [r for r in rows if r["split"] == split]


def build(arm: str, api_key: str, suite: str = "clinc"):
    if arm in routers.LLM_MODELS:
        return routers.LLMRouter(api_key, arm, suite)
    if arm == "dm_api":
        return routers.DecisionsRouter(api_key, suite)
    if arm == "dm_api_scope":
        if suite == "clinc":
            raise ValueError("dm_api_scope runs only with --suite banking")
        return routers.DecisionsScopeRouter(api_key, suite)
    if arm == "embed":
        examples = [json.loads(line) for line in (DATA[suite] / "examples.jsonl").open()]
        name = "example-embeddings.json" if suite == "clinc" else f"{suite}-example-embeddings.json"
        return routers.EmbeddingRouter(api_key, examples, ROOT / "out" / "cache" / name, suite)
    raise ValueError(arm)


def call(router, text: str) -> dict:
    """Route one request. Retry rate limits, server errors, dropped streams and answers
    with no pick, up to RETRIES times. Stop the run on an error every later call would
    repeat, and record any other error."""
    for attempt in range(1, RETRIES + 2):
        try:
            out = router.route(text)
            out["attempts"] = attempt
            return out
        except routers.RouteError as err:
            status, msg = err.status, str(err)
            if status in (400, 401, 403, 404) or (status == 429 and any(c in msg for c in BILLING_429)):
                raise Stop(msg) from err
            if attempt > RETRIES or not (status is None or status == 429 or status >= 500):
                return {"error": msg[:500], "http_status": status, "attempts": attempt}
            time.sleep(err.retry_after or min(2 ** attempt, 20))
        except (OSError, ValueError) as err:   # a dropped stream or a broken JSON line
            if attempt > RETRIES:
                return {"error": f"{type(err).__name__}: {err}"[:500], "attempts": attempt}
            time.sleep(min(2 ** attempt, 20))
    raise AssertionError("unreachable")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--arms", nargs="+", choices=ARMS,
        help="the routers to call (default: all that run on the suite)"
    )
    ap.add_argument(
        "--suite", choices=tuple(DATA), default="clinc",
        help="clinc, the first test, or banking, the second (default: clinc)"
    )
    ap.add_argument(
        "--split", choices=("test", "val"), default="test",
        help="the test or the validation requests (default: test)"
    )
    ap.add_argument(
        "--passes", nargs="+", type=int, default=[1],
        help="the passes to run, each with its own shuffle (default: 1)"
    )
    ap.add_argument(
        "--shard", type=int, default=0,
        help="which share of the requests this process takes, from 0 (default: 0)"
    )
    ap.add_argument(
        "--shards", type=int, default=1,
        help="how many processes share the requests (default: 1)"
    )
    ap.add_argument(
        "--limit", type=int,
        help="route only the first N requests of this shard in each pass, after that "
             "pass's shuffle, so each pass may route different requests"
    )
    ap.add_argument(
        "--max-cost", type=float, default=2.5,
        help="stop once this process's estimated spend reaches this many US dollars (default: 2.5)"
    )
    ap.add_argument(
        "--out", type=Path,
        help="the file to write (default: out/runs/<date>-<time>-<split>-s<shard>.jsonl)"
    )
    args = ap.parse_args(argv)
    if not 0 <= args.shard < args.shards:
        ap.error("--shard must be at least 0 and below --shards")
    if args.arms is None:
        args.arms = [a for a in ARMS if args.suite != "clinc" or a != "dm_api_scope"]
    if args.suite == "clinc" and "dm_api_scope" in args.arms:
        ap.error("dm_api_scope runs only with --suite banking")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("Set OPENAI_API_KEY first.", file=sys.stderr)
        return 2

    items = [
        it for n, it in enumerate(load_items(args.split, args.suite))
        if n % args.shards == args.shard
    ]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d-%H%M%S")
    tag = "" if args.suite == "clinc" else f"{args.suite}-"
    out = args.out or ROOT / "out" / "runs" / f"{stamp}-{tag}{args.split}-s{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "python": platform.python_version(), "os": platform.system(),
        "max_output_tokens": routers.MAX_OUTPUT_TOKENS,
    }
    spent, seq = 0.0, 0
    built = {}
    try:
        for arm in args.arms:
            built[arm] = build(arm, api_key, args.suite)
            spent += getattr(built[arm], "setup_cost", 0.0)
            warm = call(built[arm], WARMUP_TEXT)
            spent += warm.get("cost_usd", 0.0)
            with out.open("a") as fh:
                fh.write(json.dumps({
                    "item": "warmup", "arm": arm, "split": args.split, "suite": args.suite, **warm
                }) + "\n")
        for p in args.passes:
            order = list(items)
            random.Random(f"pass{p}-{args.split}-shard{args.shard}").shuffle(order)
            if args.limit:
                order = order[:args.limit]
            for it in order:
                if spent >= args.max_cost:
                    print(f"Stopped at the spending cap of ${args.max_cost:.2f}.", flush=True)
                    return 0
                arms = list(args.arms)
                random.Random(f"pass{p}-{it['id']}").shuffle(arms)
                for arm in arms:
                    seq += 1
                    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
                    res = call(built[arm], it["text"])
                    spent += res.get("cost_usd", 0.0) or 0.0
                    rec = {
                        "item": it["id"], "split": args.split, "suite": args.suite,
                        "arm": arm, "pass": p,
                        "shard": args.shard, "seq": seq, "started_utc": started, **res, **meta,
                    }
                    if arm in routers.EFFORT:
                        rec["effort"] = routers.EFFORT[arm]
                    with out.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if "error" in res:
                        print(f"  {it['id']} {arm}: {res['error'][:160]}", file=sys.stderr, flush=True)
                if seq % 200 < len(args.arms):
                    print(f"pass {p} shard {args.shard}: {seq} calls, ${spent:.3f}", flush=True)
    except Stop as err:
        print(f"This error would repeat on every call, so the run stops here: {err}", file=sys.stderr)
        return 1
    finally:
        for r in built.values():
            r.close()
    print(f"Wrote {out}. Spent about ${spent:.3f}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
