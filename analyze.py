"""Turn the raw router calls into the numbers in results/.

    python3 analyze.py                # read data/raw/*.jsonl, write results/
    python3 analyze.py --check        # recompute and compare with results/
    python3 analyze.py out/runs/x.jsonl --out /tmp/res   # your own runs

What it reports, decided before the full run (the 2 comparisons with llm_luna_none came
later, with that arm):

  - For requests that fit an agent: how often each router picked that agent, picked
    another agent, or said none. For requests that fit none: how often it said none.
    Both passes count. The 95% intervals come from resampling the requests (2,000 times),
    so a request's 2 passes stay together.
  - Wait per pick: when the router's answer was known. For the LLMs, that is when the
    first output item started (a transfer call, or a reply, which means none). Medians,
    95th percentiles and means, over both passes.
  - Cost per 1,000 picks, from the token counts and the prices in routers.py.
  - Exact McNemar tests on pass 1, request by request, for the comparisons that matter.
  - A cut-off for the decision model, set on the validation requests only: the lowest
    probability at which its accepted picks were right at least 95% of the time. In the 2
    fallback setups, a pick below the cut-off goes to gpt-6.2-sol (llm_sol) or to
    gpt-6-luna at low effort (llm_luna) for the same request and pass, and the wait adds
    both.
  - A cut-off for the embedding router, also set on validation: the score that gives the
    best mean of the 2 rates (right agent on requests that fit, none on requests that
    don't). Below it, the router says none.
  - The no-fit results again without the 56 requests I flagged before the full run as
    arguably covered by one agent (data/handcheck.json).

Added after the run: the break-even share. Count a wrong agent and a missed none as one
mistake each. Above this share of requests that fit no agent, the decision model makes
fewer mistakes than the other router. Its 95% interval comes from resampling the requests.

It needs only the standard library.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NONE = "none"
B = 2000
SEED = 7
TARGET = 0.95
ARMS = ("llm_luna", "llm_luna_medium", "llm_luna_none", "llm_sol", "dm_api", "embed")


def load(paths: list) -> list:
    rows = []
    for p in paths:
        with open(p) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r.get("item") != "warmup"]


def quantile(xs: list, q: float) -> float:
    """The q-quantile by linear interpolation between order statistics."""
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the 2 discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def rnd(x):
    """Round to 6 decimals, so that no rate sits on a rounding half when shown as a percent."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 6)


class Arm:
    """Every call of one router on one split, grouped by request."""

    def __init__(self, rows: list):
        self.by_item = defaultdict(list)
        self.errors = 0
        for r in rows:
            if "error" in r:
                self.errors += 1
                continue
            self.by_item[r["item"]].append(r)

    def calls(self, ids=None) -> list:
        ids = self.by_item.keys() if ids is None else ids
        return [c for i in ids for c in self.by_item.get(i, [])]


def prob(call: dict) -> float:
    """The probability of a decision model's pick. For dm_api, the probability of the
    chosen option. For dm_api_scope (banking), the chance of yes times the probability of
    the agent it picked, or the chance of no when the answer is none."""
    if "p_in_scope" in call:
        p = call["p_in_scope"]
        return 1 - p if call["choice"] == NONE else p * call["probs"].get(call["choice"], 0.0)
    return call["probs"].get(call["choice"], 0.0)


def pick(call: dict, cut: float | None = None, kind: str = "dm") -> str:
    """The router's answer, with an optional cut-off. For a decision model below the cut-off
    the answer is "unsure". For the embedding router below the cut-off it is none."""
    if cut is None:
        return call["choice"]
    if kind == "embed":
        return call["choice"] if call["scores"][call["choice"]] >= cut else NONE
    return call["choice"] if prob(call) >= cut else "unsure"


def rates(arm_calls: dict, items: dict, ids: list, answer) -> dict:
    """Per-request shares of each outcome, averaged over requests, with bootstrap intervals."""
    per = {}
    for i in ids:
        calls = arm_calls.get(i, [])
        if not calls:
            continue
        gold = items[i]["gold"]
        outs = [answer(c) for c in calls]
        n = len(outs)
        if gold == NONE:
            per[i] = {"caught": sum(o == NONE for o in outs) / n}
        else:
            per[i] = {
                "right": sum(o == gold for o in outs) / n,
                "said_none": sum(o == NONE for o in outs) / n,
                "wrong_agent": sum(o not in (gold, NONE) for o in outs) / n,
            }
    out = {}
    keys = sorted({k for v in per.values() for k in v})
    rng = random.Random(SEED)
    pool = list(per)
    for k in keys:
        vals = [per[i][k] for i in pool]
        est = sum(vals) / len(vals)
        boots = []
        for _ in range(B):
            s = [vals[rng.randrange(len(vals))] for _ in vals]
            boots.append(sum(s) / len(s))
        out[k] = {"rate": rnd(est), "lo": rnd(quantile(boots, 0.025)), "hi": rnd(quantile(boots, 0.975))}
    out["requests"] = len(pool)
    return out


def waits(values_by_item: dict) -> dict:
    items = [i for i in values_by_item if values_by_item[i]]
    allv = [v for i in items for v in values_by_item[i]]
    rng = random.Random(SEED)
    meds = []
    for _ in range(B // 2):
        s = [v for _ in items for v in values_by_item[items[rng.randrange(len(items))]]]
        meds.append(statistics.median(s))
    return {
        "median_s": rnd(statistics.median(allv)), "median_lo": rnd(quantile(meds, 0.025)),
        "median_hi": rnd(quantile(meds, 0.975)), "p95_s": rnd(quantile(allv, 0.95)),
        "mean_s": rnd(statistics.fmean(allv)), "calls": len(allv),
    }


def fit_cut(arm: Arm, items: dict, kind: str) -> dict:
    """Set a cut-off on validation calls."""
    calls = arm.calls()
    if not calls:
        return {}
    if kind == "dm":
        grid = [g / 100 for g in range(0, 101)]
        for t in grid:
            acc = [c for c in calls if prob(c) >= t]
            if len(acc) < 50:
                break
            right = sum(c["choice"] == items[c["item"]]["gold"] for c in acc) / len(acc)
            if right >= TARGET:
                return {
                    "cut": t, "accepted_share": rnd(len(acc) / len(calls)),
                    "accepted_right": rnd(right), "val_calls": len(calls),
                    "rule": f"lowest probability where accepted picks were right at least {TARGET:.0%} of the time",
                }
        return {"cut": None, "rule": "no cut-off reached the target", "val_calls": len(calls)}
    fit = [c for c in calls if items[c["item"]]["gold"] != NONE]
    nofit = [c for c in calls if items[c["item"]]["gold"] == NONE]
    if not fit or not nofit:
        return {
            "cut": None, "rule": "needs validation calls of both kinds",
            "val_calls": len(calls)
        }
    scores = sorted({c["scores"][c["choice"]] for c in calls})
    best = None
    for t in scores:
        fr = sum(pick(c, t, "embed") == items[c["item"]]["gold"] for c in fit) / len(fit)
        nc = sum(pick(c, t, "embed") == NONE for c in nofit) / len(nofit)
        bal = (fr + nc) / 2
        if best is None or bal > best["balanced"]:
            best = {"cut": t, "balanced": bal, "val_fit_right": fr, "val_nofit_caught": nc}
    best = {k: rnd(v) for k, v in best.items()}
    best["rule"] = "score with the best mean of the 2 validation rates"
    best["val_calls"] = len(calls)
    return best


def cascade(dm: Arm, fb: Arm, cut: float) -> dict:
    """Pair each decision model call with the fallback's call on the same request and pass."""
    fb_by = {(c["item"], c["pass"]): c for c in fb.calls()}
    out = defaultdict(list)
    for c in dm.calls():
        f = fb_by.get((c["item"], c["pass"]))
        if f is None:
            continue
        sure = prob(c) >= cut
        out[c["item"]].append({
            "item": c["item"], "pass": c["pass"],
            "choice": c["choice"] if sure else f["choice"], "escalated": not sure,
            "decided_s": c["decided_s"] + (0.0 if sure else f["decided_s"]),
            "cost_usd": c["cost_usd"] + (0.0 if sure else f["cost_usd"]),
        })
    return out


def summarize_arm(by_item: dict, items: dict, ids_fit, ids_none, flagged, answer) -> dict:
    fit = rates(by_item, items, ids_fit, answer)
    nofit = rates(by_item, items, ids_none, answer)
    clean = rates(by_item, items, [i for i in ids_none if i not in flagged], answer)
    calls = [c for i in ids_fit + ids_none for c in by_item.get(i, [])]
    w = waits({i: [c["decided_s"] for c in by_item.get(i, [])] for i in ids_fit + ids_none})
    passes = defaultdict(dict)
    for c in calls:
        passes[c["item"]][c["pass"]] = answer(c)
    both = [v for v in passes.values() if 1 in v and 2 in v]
    out = {
        "fit": fit, "nofit": nofit, "nofit_without_flagged": clean, "wait": w,
        "cost_per_1000_usd": rnd(1000 * statistics.fmean(c["cost_usd"] for c in calls)),
        "same_pick_both_passes": rnd(sum(v[1] == v[2] for v in both) / len(both)) if both else None,
        "calls": len(calls),
    }
    sent = Counter(answer(c) for i in ids_none for c in by_item.get(i, []))
    out["nofit_sent_to"] = dict(sent.most_common())
    if calls and "input_tokens" in calls[0]:
        out["mean_input_tokens"] = rnd(statistics.fmean(c.get("input_tokens") or 0 for c in calls))
    if calls and "reasoning_tokens" in calls[0]:
        out["mean_reasoning_tokens"] = rnd(statistics.fmean(c.get("reasoning_tokens") or 0 for c in calls))
        out["share_with_reasoning"] = rnd(sum(1 for c in calls if (c.get("reasoning_tokens") or 0) > 0) / len(calls))
    return out


def paired(a: dict, b: dict, items: dict, ids: list, ans_a, ans_b) -> dict:
    """Exact McNemar on pass 1: requests where only one of the 2 routers was right."""
    only_a = only_b = n = 0
    for i in ids:
        ca = [c for c in a.get(i, []) if c["pass"] == 1]
        cb = [c for c in b.get(i, []) if c["pass"] == 1]
        if not ca or not cb:
            continue
        n += 1
        ra = ans_a(ca[0]) == items[i]["gold"]
        rb = ans_b(cb[0]) == items[i]["gold"]
        only_a += ra and not rb
        only_b += rb and not ra
    return {"requests": n, "only_first_right": only_a, "only_second_right": only_b,
            "p_value": rnd(mcnemar_exact(only_a, only_b))}


def break_even(
    a: dict, b: dict, items: dict, ids_fit: list, ids_none: list, ans_a, ans_b
) -> dict:
    """The share of requests that fit no agent above which router a makes fewer mistakes
    than router b. A wrong answer on a request that fits an agent and a missed none count
    as one mistake each. 0 means a makes fewer at any share, and 1 means it makes no fewer
    even when no request fits an agent. It also returns 1 when a is right more often on
    requests that fit but says none less often, because a then makes fewer mistakes only
    below a share. Only requests that both routers answered count. The 95% interval comes
    from resampling them, the 2 kinds of request separately."""

    def right(by_item, i, answer):
        outs = [answer(c) for c in by_item[i]]
        return sum(o == items[i]["gold"] for o in outs) / len(outs)

    # How much more often b is right on requests that fit, and a on those that fit none.
    fit = [
        right(b, i, ans_b) - right(a, i, ans_a) for i in ids_fit if a.get(i) and b.get(i)
    ]
    nofit = [
        right(a, i, ans_a) - right(b, i, ans_b) for i in ids_none if a.get(i) and b.get(i)
    ]
    if not fit or not nofit:
        return {}

    def share(d_fit: float, d_nofit: float) -> float:
        if d_nofit <= 0:
            return 1.0
        d_fit = max(d_fit, 0.0)
        return d_fit / (d_fit + d_nofit)

    rng = random.Random(SEED)
    boots = []
    for _ in range(B):
        f = sum(fit[rng.randrange(len(fit))] for _ in fit) / len(fit)
        n = sum(nofit[rng.randrange(len(nofit))] for _ in nofit) / len(nofit)
        boots.append(share(f, n))
    est = share(sum(fit) / len(fit), sum(nofit) / len(nofit))
    lo, hi = quantile(boots, 0.025), quantile(boots, 0.975)
    return {
        "share": rnd(est), "lo": rnd(lo), "hi": rnd(hi),
        "fit_requests": len(fit), "nofit_requests": len(nofit)
    }


def analyze(paths: list) -> dict:
    with (ROOT / "data" / "items.jsonl").open() as fh:
        items = {json.loads(line)["id"]: json.loads(line) for line in fh}
    flagged = set(json.loads((ROOT / "data" / "handcheck.json").read_text())["flags"])
    # Only the first test's calls. Its raw lines have no "suite" field, and the bank
    # test's say "banking", so one folder of runs can hold both.
    rows = [r for r in load(paths) if r.get("suite", "clinc") == "clinc"]
    test_ids = [i for i, it in items.items() if it["split"] == "test"]
    ids_fit = [i for i in test_ids if items[i]["gold"] != NONE]
    ids_none = [i for i in test_ids if items[i]["gold"] == NONE]
    res = {
        "arms": {}, "cuts": {}, "fallback": {}, "paired": {}, "break_even": {},
        "errors": {}
    }
    arms = {}
    for split in ("test", "val"):
        for a in ARMS:
            sel = [r for r in rows if r["arm"] == a and r["split"] == split]
            if not sel:
                continue
            arm = Arm(sel)
            res["errors"][f"{a}/{split}"] = arm.errors
            if arm.by_item:  # an arm whose every call failed has nothing to summarize
                arms[(a, split)] = arm
    for (a, split), arm in arms.items():
        if split == "test":
            res["arms"][a] = summarize_arm(arm.by_item, items, ids_fit, ids_none, flagged, pick)
    if ("dm_api", "val") in arms:
        res["cuts"]["dm_api"] = fit_cut(arms[("dm_api", "val")], items, "dm")
    if ("embed", "val") in arms:
        cut = fit_cut(arms[("embed", "val")], items, "embed")
        res["cuts"]["embed"] = cut
        if ("embed", "test") in arms and cut.get("cut") is not None:
            res["arms"]["embed_cut"] = summarize_arm(
                arms[("embed", "test")].by_item, items, ids_fit, ids_none, flagged,
                lambda c: pick(c, cut["cut"], "embed"),
            )
    fallbacks = {}
    for a in ("dm_api",):
        cut = res["cuts"].get(a, {}).get("cut")
        for fb in ("llm_sol", "llm_luna"):
            if cut is None or (a, "test") not in arms or (fb, "test") not in arms:
                continue
            by_item = cascade(arms[(a, "test")], arms[(fb, "test")], cut)
            if not by_item:
                continue
            fallbacks[f"{a}->{fb}"] = by_item
            s = summarize_arm(by_item, items, ids_fit, ids_none, flagged, pick)
            esc = [c["escalated"] for v in by_item.values() for c in v]
            s["escalated_share"] = rnd(sum(esc) / len(esc))
            res["fallback"][f"{a}->{fb}"] = s

    def src(name):
        """The calls by request and the answer rule of a router or setup, or None."""
        if name == "embed_cut":
            cut = res["cuts"].get("embed", {}).get("cut")
            arm = arms.get(("embed", "test"))
            if cut is None or arm is None:
                return None
            return arm.by_item, (lambda c: pick(c, cut, "embed"))
        if name in fallbacks:
            return fallbacks[name], pick
        arm = arms.get((name, "test"))
        return None if arm is None else (arm.by_item, pick)

    comps = [("dm_api", "llm_luna"), ("dm_api", "llm_sol"), ("dm_api", "llm_luna_medium"),
             ("dm_api", "llm_luna_none"), ("llm_luna_none", "llm_luna"),
             ("llm_sol", "llm_luna"), ("embed_cut", "dm_api")]
    for a, b in comps:
        first, second = src(a), src(b)
        if first is None or second is None:
            continue
        res["paired"][f"{a} vs {b}"] = {
            "fit": paired(first[0], second[0], items, ids_fit, first[1], second[1]),
            "nofit": paired(first[0], second[0], items, ids_none, first[1], second[1]),
        }
    dm = src("dm_api")
    # Not embed_cut: dm_api was right more often on requests that fit, and the 2 said none
    # about as often, so there is no trade-off to place.
    for b in ("llm_luna", "llm_luna_medium", "llm_luna_none", "llm_sol",
              "dm_api->llm_sol", "dm_api->llm_luna"):
        other = src(b)
        if dm is None or other is None:
            continue
        res["break_even"][f"dm_api vs {b}"] = break_even(
            dm[0], other[0], items, ids_fit, ids_none, dm[1], other[1]
        )
    res["data"] = {
        "test_fit": len(ids_fit), "test_nofit": len(ids_none), "flagged_nofit": len(flagged),
        "raw_calls": len(rows), "files": [Path(p).name for p in paths],
        "spent_usd": rnd(sum(r.get("cost_usd") or 0 for r in rows)),
    }
    return res


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def p_text(x) -> str:
    """A p-value as stored, to 6 decimals, or a bound when it rounds to 0."""
    return "< 0.000001" if x == 0 else str(x)


def markdown(res: dict) -> str:
    lines = [
        "# Results", "",
        "Test set: {test_fit} requests that fit an agent and {test_nofit} that fit none, "
        "each routed twice. Rates count both passes. Brackets hold 95% intervals from "
        "resampling the requests.".format(**res["data"]), "",
        "| router | right agent (fit) | caught none (no-fit) | no-fit, without the {} flagged | median wait | p95 wait | cost per 1,000 |".format(res["data"]["flagged_nofit"]),
        "|---|---|---|---|---|---|---|",
    ]
    rows = list(res["arms"].items()) + list(res["fallback"].items())
    for name, a in rows:
        f, n, c, w = a["fit"].get("right", {}), a["nofit"].get("caught", {}), a["nofit_without_flagged"].get("caught", {}), a["wait"]
        lines.append(
            f"| {name} | {pct(f.get('rate'))} [{pct(f.get('lo'))}, {pct(f.get('hi'))}] "
            f"| {pct(n.get('rate'))} [{pct(n.get('lo'))}, {pct(n.get('hi'))}] "
            f"| {pct(c.get('rate'))} | {w['median_s']:.3f} s | {w['p95_s']:.3f} s "
            f"| ${a['cost_per_1000_usd']:.3f} |"
        )
    lines += ["", "## Cut-offs (set on validation requests only)", ""]
    for k, v in res["cuts"].items():
        lines.append(f"- {k}: {json.dumps(v)}")
    lines += ["", "## Paired tests on pass 1 (exact McNemar)", "",
              "| comparison | kind | requests | only first right | only second right | p |",
              "|---|---|---|---|---|---|"]
    for k, v in res["paired"].items():
        for kind in ("fit", "nofit"):
            p = v[kind]
            lines.append(
                f"| {k} | {kind} | {p['requests']} | {p['only_first_right']} "
                f"| {p['only_second_right']} | {p_text(p['p_value'])} |"
            )
    if res["break_even"]:
        lines += [
            "", "## Break-even share for the decision model (added after the run)", "",
            "We count a wrong agent and a missed none as one mistake each. Above this "
            "share of requests that fit no agent, dm_api makes fewer mistakes than the "
            "other router. 0% means it makes fewer at any share. Only requests both "
            "answered count. Brackets hold 95% intervals from resampling the "
            "requests.", "",
            "| comparison | break-even share | requests that fit | requests that fit none |",
            "|---|---|---|---|"
        ]
        for k, v in res["break_even"].items():
            lines.append(
                f"| {k} | {pct(v.get('share'))} [{pct(v.get('lo'))}, {pct(v.get('hi'))}] "
                f"| {v.get('fit_requests')} | {v.get('nofit_requests')} |"
            )
    lines += ["", "## Where requests that fit no agent went", ""]
    for name, a in rows:
        lines.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in a["nofit_sent_to"].items()))
    lines += ["", "## Other", ""]
    for name, a in rows:
        extra = {k: a.get(k) for k in ("same_pick_both_passes", "escalated_share", "mean_input_tokens",
                                       "mean_reasoning_tokens", "share_with_reasoning") if a.get(k) is not None}
        lines.append(f"- {name}: wrong agent on fit {pct(a['fit'].get('wrong_agent', {}).get('rate'))}, "
                     f"said none on fit {pct(a['fit'].get('said_none', {}).get('rate'))}, mean wait "
                     f"{a['wait']['mean_s']:.3f} s, " + ", ".join(f"{k} {v}" for k, v in extra.items()))
    lines += ["", f"Errors (calls with no answer after retries): {json.dumps(res['errors'])}",
              f"Raw calls: {res['data']['raw_calls']}. Estimated spend: ${res['data']['spent_usd']:.2f}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "paths", nargs="*",
        help="raw run files to read. Bank test lines in them are skipped "
             "(default: data/raw/*.jsonl)"
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results",
        help="the folder to write summary.json and summary.md to, or to compare with "
             "--check (default: results/)"
    )
    ap.add_argument(
        "--check", action="store_true",
        help="write nothing. Work out the numbers again and fail if summary.json or "
             "summary.md in --out differ"
    )
    args = ap.parse_args(argv)
    paths = args.paths or sorted(glob.glob(str(ROOT / "data" / "raw" / "*.jsonl")))
    if not paths:
        print("No raw runs found.", file=sys.stderr)
        return 2
    res = analyze(paths)
    if not res["data"]["raw_calls"]:
        print(
            "These files hold no first-test calls. For bank test runs, use "
            "analyze_banking.py.",
            file=sys.stderr
        )
        return 2
    text = json.dumps(res, indent=1, sort_keys=True) + "\n"
    if args.check:
        stale = [
            name for name, new in (("summary.json", text), ("summary.md", markdown(res)))
            if not (args.out / name).exists() or (args.out / name).read_text() != new
        ]
        if stale:
            print(
                f"{' and '.join(stale)} in {args.out.name}/ did not match the raw runs.",
                file=sys.stderr
            )
            return 1
        print(f"summary.json and summary.md in {args.out.name}/ match the raw runs.")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(text)
    (args.out / "summary.md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
