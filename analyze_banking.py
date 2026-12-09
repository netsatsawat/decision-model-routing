"""Turn the bank test's raw calls into the numbers in results/banking/.

    python3 analyze_banking.py               # read data/banking/raw/*.jsonl, write results/banking/
    python3 analyze_banking.py --check       # recompute and compare with results/banking/
    python3 analyze_banking.py out/runs/x.jsonl --out /tmp/res   # your own runs

What it reports was decided before the run, in docs/banking-design.md. It reuses the first
test's rules from analyze.py:

  - Requests that fit an agent: right agent, wrong agent, or none. Requests that fit no
    agent come in 2 kinds, each with its own rate of none: on-topic (a banking intent no
    agent covers) and off-topic (CLINC150's out-of-scope requests). On-topic again
    without the 21 flagged intents. Both passes count, with 95% intervals from resampling
    the requests.
  - In a bank's customer service, none goes to a person. So "none" in these results means
    the request reached a person.
  - Where the requests of the 7 high-stakes intents went.
  - Waits, cost per 1,000, same pick in both passes, and refusals.
  - Cut-offs set on validation only, by the first test's rules, for dm_api, dm_api_scope
    and embed. Setups: a decision model's pick below its cut-off goes to llm_sol, to
    llm_luna, or to a person.
  - Exact McNemar tests on pass 1, for each kind of request.
  - The break-even share, on requests that fit and on-topic requests only. A topic
    guardrail blocks off-topic requests before any router runs.

Added after the run, on 2026-12-07, and kept apart in "after_run": the embedding lookup with
a cut-off set on validation to send the same share of fitting requests to a person as
dm_api at its cut-off, so the 2 compare at one workload (docs/banking-design.md, "Changes
after this point").

It needs only the standard library.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analyze import (
    NONE, Arm, break_even, cascade, fit_cut, load, paired, pct, p_text, pick, rates, rnd, waits
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "banking"
ARMS = ("llm_luna", "llm_luna_medium", "llm_luna_none", "llm_sol", "dm_api", "dm_api_scope", "embed")
DECISION_ARMS = ("dm_api", "dm_api_scope")
KINDS = ("fit", "ontopic", "offtopic", "ontopic_unflagged")


def to_person(cut: float):
    """A setup where a decision model's pick below the cut-off goes to a person, the same
    place a none goes."""
    def answer(call: dict) -> str:
        a = pick(call, cut)
        return NONE if a == "unsure" else a
    return answer


def matched_embed_cut(dm_val: Arm, embed_val: Arm, items: dict, dm_cut: float) -> tuple:
    """Added after the run. Returns (cut, details): the embedding score below which the
    same share of validation requests that fit an agent goes to a person as with dm_api at
    dm_cut. Only validation calls are used."""
    def fit(calls):
        return [c for c in calls if items[c["item"]]["gold"] != NONE]
    dm_fit = fit(dm_val.calls())
    share = sum(to_person(dm_cut)(c) == NONE for c in dm_fit) / len(dm_fit)
    scores = sorted(c["scores"][c["choice"]] for c in fit(embed_val.calls()))
    cut = scores[min(round(share * len(scores)), len(scores) - 1)]
    return cut, {
        "cut": rnd(cut), "dm_api_cut": dm_cut, "dm_api_val_fit_to_person": rnd(share),
        "embed_val_fit_to_person": rnd(sum(x < cut for x in scores) / len(scores)),
        "val_fit_calls": len(scores),
        "rule": "embedding score that sends the same share of validation requests that fit "
                "an agent to a person as dm_api at its cut-off",
    }


def id_sets(items: dict) -> dict:
    test = [i for i, it in items.items() if it["split"] == "test"]
    return {
        "fit": [i for i in test if items[i]["kind"] == "fit"],
        "ontopic": [i for i in test if items[i]["kind"] == "ontopic"],
        "offtopic": [i for i in test if items[i]["kind"] == "offtopic"],
        "ontopic_unflagged": [
            i for i in test if items[i]["kind"] == "ontopic" and not items[i]["flagged"]
        ],
        "high_stakes": [i for i in test if items[i]["high_stakes"]],
    }


def summarize(by_item: dict, items: dict, ids: dict, answer) -> dict:
    out = {k: rates(by_item, items, ids[k], answer) for k in KINDS}
    out["high_stakes"] = rates(by_item, items, ids["high_stakes"], answer)
    every = ids["fit"] + ids["ontopic"] + ids["offtopic"]
    calls = [c for i in every for c in by_item.get(i, [])]
    out["wait"] = waits({i: [c["decided_s"] for c in by_item.get(i, [])] for i in every})
    out["cost_per_1000_usd"] = rnd(1000 * statistics.fmean(c["cost_usd"] for c in calls))
    passes = defaultdict(dict)
    for c in calls:
        passes[c["item"]][c["pass"]] = answer(c)
    both = [v for v in passes.values() if 1 in v and 2 in v]
    out["same_pick_both_passes"] = rnd(sum(v[1] == v[2] for v in both) / len(both)) if both else None
    for kind in ("ontopic", "high_stakes"):
        sent = Counter(answer(c) for i in ids[kind] for c in by_item.get(i, []))
        out[f"{kind}_sent_to"] = dict(sorted(sent.items(), key=lambda kv: (-kv[1], kv[0])))
    out["calls"] = len(calls)
    if calls and "input_tokens" in calls[0]:
        out["mean_input_tokens"] = rnd(statistics.fmean(c.get("input_tokens") or 0 for c in calls))
    if calls and "reasoning_tokens" in calls[0]:
        out["mean_reasoning_tokens"] = rnd(
            statistics.fmean(c.get("reasoning_tokens") or 0 for c in calls)
        )
    return out


def analyze(paths: list, data: Path = DATA) -> dict:
    items = {}
    with (data / "items.jsonl").open() as fh:
        for line in fh:
            it = json.loads(line)
            items[it["id"]] = it
    ids = id_sets(items)
    # Only the bank test's calls, so one folder of runs can hold both tests.
    rows = [r for r in load(paths) if r.get("suite") == "banking"]
    res = {
        "arms": {}, "cuts": {}, "setups": {}, "paired": {}, "break_even": {}, "errors": {},
        "refusals": {}, "after_run": {},
    }
    arms = {}
    for split in ("test", "val"):
        for a in ARMS:
            sel = [r for r in rows if r["arm"] == a and r["split"] == split]
            if not sel:
                continue
            arm = Arm(sel)
            res["errors"][f"{a}/{split}"] = arm.errors
            res["refusals"][f"{a}/{split}"] = sum("refusal" in r.get("error", "") for r in sel)
            if arm.by_item:
                arms[(a, split)] = arm
    for (a, split), arm in arms.items():
        if split == "test":
            res["arms"][a] = summarize(arm.by_item, items, ids, pick)

    sources = {a: (arm.by_item, pick) for (a, split), arm in arms.items() if split == "test"}
    for a in DECISION_ARMS:
        if (a, "val") in arms:
            res["cuts"][a] = fit_cut(arms[(a, "val")], items, "dm")
    if ("embed", "val") in arms:
        res["cuts"]["embed"] = fit_cut(arms[("embed", "val")], items, "embed")
        cut = res["cuts"]["embed"].get("cut")
        if ("embed", "test") in arms and cut is not None:
            by_item = arms[("embed", "test")].by_item
            sources["embed_cut"] = (by_item, lambda c, cut=cut: pick(c, cut, "embed"))
            res["arms"]["embed_cut"] = summarize(by_item, items, ids, sources["embed_cut"][1])
    for a in DECISION_ARMS:
        cut = res["cuts"].get(a, {}).get("cut")
        if cut is None or (a, "test") not in arms:
            continue
        name = f"{a}->person"
        sources[name] = (arms[(a, "test")].by_item, to_person(cut))
        s = summarize(sources[name][0], items, ids, sources[name][1])
        below = [pick(c, cut) == "unsure" for c in arms[(a, "test")].calls()]
        s["below_cut_share"] = rnd(sum(below) / len(below))
        res["setups"][name] = s
        for fb in ("llm_sol", "llm_luna"):
            if (fb, "test") not in arms:
                continue
            by_item = cascade(arms[(a, "test")], arms[(fb, "test")], cut)
            if not by_item:
                continue
            name = f"{a}->{fb}"
            sources[name] = (by_item, pick)
            s = summarize(by_item, items, ids, pick)
            esc = [c["escalated"] for v in by_item.values() for c in v]
            s["escalated_share"] = rnd(sum(esc) / len(esc))
            res["setups"][name] = s

    dm_cut = res["cuts"].get("dm_api", {}).get("cut")
    need = (("dm_api", "val"), ("embed", "val"), ("embed", "test"))
    if dm_cut is not None and all(k in arms for k in need) and "dm_api->person" in sources:
        ecut, details = matched_embed_cut(arms[("dm_api", "val")], arms[("embed", "val")], items, dm_cut)
        by_item = arms[("embed", "test")].by_item
        answer = lambda c, cut=ecut: pick(c, cut, "embed")  # noqa: E731
        s = summarize(by_item, items, ids, answer)
        s["cut"] = details
        fa, aa = sources["dm_api->person"]
        s["paired_vs_dm_api->person"] = {
            kind: paired(by_item, fa, items, ids[kind], answer, aa)
            for kind in ("fit", "ontopic", "high_stakes")
        }
        res["after_run"]["embed_cut_matched"] = s

    comps = [
        ("dm_api", "llm_luna"), ("dm_api", "llm_sol"), ("dm_api", "llm_luna_medium"),
        ("dm_api", "llm_luna_none"), ("dm_api_scope", "dm_api"), ("dm_api_scope", "llm_luna"),
        ("llm_luna_none", "llm_luna"), ("llm_sol", "llm_luna"), ("embed_cut", "dm_api"),
    ]
    for a, b in comps:
        if a not in sources or b not in sources:
            continue
        (fa, aa), (fb_, ab) = sources[a], sources[b]
        res["paired"][f"{a} vs {b}"] = {
            kind: paired(fa, fb_, items, ids[kind], aa, ab) for kind in ("fit", "ontopic", "offtopic")
        }
    for a in DECISION_ARMS:
        for b in ("llm_luna", "llm_luna_medium", "llm_luna_none", "llm_sol"):
            if a not in sources or b not in sources:
                continue
            (fa, aa), (fb_, ab) = sources[a], sources[b]
            res["break_even"][f"{a} vs {b}"] = break_even(
                fa, fb_, items, ids["fit"], ids["ontopic"], aa, ab
            )
    res["data"] = {
        **{f"test_{k}": len(v) for k, v in ids.items()},
        "raw_calls": len(rows), "files": [Path(p).name for p in paths],
        "spent_usd": rnd(sum(r.get("cost_usd") or 0 for r in rows)),
    }
    return res


def cell(r: dict, key: str) -> str:
    v = r.get(key, {})
    return f"{pct(v.get('rate'))} [{pct(v.get('lo'))}, {pct(v.get('hi'))}]"


def markdown(res: dict) -> str:
    d = res["data"]
    lines = [
        "# Results: a bank's customer service", "",
        f"Test set: {d['test_fit']} requests that fit an agent, {d['test_ontopic']} on-topic "
        f"requests that fit none (a banking intent no agent covers) and {d['test_offtopic']} "
        "off-topic requests, each routed twice. None means the request goes to a person. "
        "Rates count both passes. Brackets hold 95% intervals from resampling the requests.",
        "",
        "| router or setup | right agent (fit) | wrong agent (fit) | none (on-topic) "
        f"| none (on-topic, {d['test_ontopic_unflagged']} not flagged) | none (off-topic) "
        "| median wait | p95 wait | cost per 1,000 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = list(res["arms"].items()) + list(res["setups"].items())
    for name, a in rows:
        w = a["wait"]
        lines.append(
            f"| {name} | {cell(a['fit'], 'right')} | {cell(a['fit'], 'wrong_agent')} "
            f"| {cell(a['ontopic'], 'caught')} | {cell(a['ontopic_unflagged'], 'caught')} "
            f"| {cell(a['offtopic'], 'caught')} | {w['median_s']:.3f} s | {w['p95_s']:.3f} s "
            f"| ${a['cost_per_1000_usd']:.3f} |"
        )
    lines += [
        "", f"## The {d['test_high_stakes']} high-stakes requests (lost or stolen card, "
        "compromised card, card kept by an ATM, blocked PIN, closing the account, source of "
        "funds, forgotten passcode)", "",
        "No agent covers them, so the right answer is none, which sends them to a person.", "",
        "| router or setup | reached a person | where they went |", "|---|---|---|",
    ]
    for name, a in rows:
        sent = ", ".join(f"{k} {v}" for k, v in a["high_stakes_sent_to"].items())
        lines.append(f"| {name} | {cell(a['high_stakes'], 'caught')} | {sent} |")
    lines += ["", "## Cut-offs (set on validation requests only)", ""]
    for k, v in res["cuts"].items():
        lines.append(f"- {k}: {json.dumps(v)}")
    lines += [
        "", "## Paired tests on pass 1 (exact McNemar)", "",
        "| comparison | kind | requests | only first right | only second right | p |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in res["paired"].items():
        for kind, p in v.items():
            lines.append(
                f"| {k} | {kind} | {p['requests']} | {p['only_first_right']} "
                f"| {p['only_second_right']} | {p_text(p['p_value'])} |"
            )
    lines += [
        "", "## Break-even share, on-topic requests only", "",
        "We count a wrong agent and a missed none as one mistake each. Above this share of "
        "on-topic requests that fit no agent, the first router makes fewer mistakes than the "
        "second. Off-topic requests are left out, because a topic guardrail blocks them "
        "before any router runs.", "",
        "| comparison | break-even share | requests that fit | on-topic requests that fit none |",
        "|---|---|---|---|",
    ]
    for k, v in res["break_even"].items():
        lines.append(
            f"| {k} | {pct(v.get('share'))} [{pct(v.get('lo'))}, {pct(v.get('hi'))}] "
            f"| {v.get('fit_requests')} | {v.get('nofit_requests')} |"
        )
    m = res.get("after_run", {}).get("embed_cut_matched")
    if m:
        dp = res["setups"]["dm_api->person"]
        lines += [
            "", "## Added after the run: the embedding lookup at the decision model's workload", "",
            "Added on 2026-12-07. embed_cut uses its own rule, so it sends fewer requests that fit "
            "an agent to a person than dm_api->person and the 2 sit at different trade-offs. Here "
            "the embedding cut-off is set on validation only, to send the same share of validation "
            f"requests that fit an agent to a person as dm_api at {m['cut']['dm_api_cut']} "
            f"({pct(m['cut']['dm_api_val_fit_to_person'])} of {m['cut']['val_fit_calls']} calls). "
            f"It came out at {m['cut']['cut']}.", "",
            "| setup | reached a person (high-stakes) | right agent (fit) | none (fit) "
            "| wrong agent (fit) | none (on-topic) |",
            "|---|---|---|---|---|---|",
        ]
        for name, a in (("dm_api->person", dp), ("embed_cut_matched", m)):
            lines.append(
                f"| {name} | {cell(a['high_stakes'], 'caught')} | {cell(a['fit'], 'right')} "
                f"| {cell(a['fit'], 'said_none')} | {cell(a['fit'], 'wrong_agent')} "
                f"| {cell(a['ontopic'], 'caught')} |"
            )
        lines += ["", "Exact McNemar tests on pass 1, embed_cut_matched vs dm_api->person:", ""]
        for kind, p in m["paired_vs_dm_api->person"].items():
            lines.append(
                f"- {kind}: {p['requests']} requests, only embed_cut_matched right "
                f"{p['only_first_right']}, only dm_api->person right {p['only_second_right']}, "
                f"p {p_text(p['p_value'])}"
            )
    lines += ["", "## Where on-topic requests that fit no agent went", ""]
    for name, a in rows:
        lines.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in a["ontopic_sent_to"].items()))
    lines += ["", "## Other", ""]
    for name, a in rows:
        extra = {
            k: a.get(k) for k in (
                "same_pick_both_passes", "escalated_share", "below_cut_share",
                "mean_input_tokens", "mean_reasoning_tokens",
            ) if a.get(k) is not None
        }
        lines.append(
            f"- {name}: none on fit {pct(a['fit'].get('said_none', {}).get('rate'))}, mean wait "
            f"{a['wait']['mean_s']:.3f} s, " + ", ".join(f"{k} {v}" for k, v in extra.items())
        )
    lines += [
        "", f"Errors (calls with no answer after retries): {json.dumps(res['errors'])}",
        f"Of those, refusals: {json.dumps(res['refusals'])}",
        f"Raw calls: {d['raw_calls']}. Estimated spend: ${d['spent_usd']:.2f}.", "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "paths", nargs="*",
        help="raw run files to read. First-test lines in them are skipped "
             "(default: data/banking/raw/*.jsonl)"
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results" / "banking",
        help="the folder to write summary.json and summary.md to, or to compare with "
             "--check (default: results/banking/)"
    )
    ap.add_argument(
        "--check", action="store_true",
        help="write nothing. Work out the numbers again and fail if summary.json or "
             "summary.md in --out differ"
    )
    args = ap.parse_args(argv)
    paths = args.paths or sorted(glob.glob(str(DATA / "raw" / "*.jsonl")))
    if not paths:
        print("No raw bank test runs found.", file=sys.stderr)
        return 2
    res = analyze(paths)
    if not res["data"]["raw_calls"]:
        print(
            "These files hold no bank test calls. For first-test runs, use analyze.py.",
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
            print(f"{' and '.join(stale)} in {args.out.name}/ did not match the raw runs.", file=sys.stderr)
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
