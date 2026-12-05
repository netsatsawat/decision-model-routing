"""Build the test and validation requests from CLINC150, with a fixed seed.

CLINC150 (Larson et al., 2019) holds requests to a personal assistant. Each in-scope
request has one of 150 intents, and the 150 intents fall into 10 domains of 15 each. Its
out-of-scope requests fit none of the 150 intents. Here each domain is one agent, so an
in-scope request belongs to the agent of its domain, and an out-of-scope request belongs
to no agent.

    python3 -I prepare.py data/clinc/data_full.json data/clinc/domains.json data/

It writes data/items.jsonl (the requests we route) and data/examples.jsonl (the labeled
requests the embedding router compares against). Get the 2 input files from
https://github.com/clinc/oos-eval at commit 828f809 (see data/README.md). Run it with -I,
because it reads downloaded files. It needs only the standard library.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20261206
TEST_PER_AGENT, VAL_PER_AGENT = 50, 20
TEST_NO_FIT = 500
EXAMPLES_PER_INTENT = 10
NONE = "none"


def load(full_path: Path, domains_path: Path):
    data = json.loads(full_path.read_text())
    domains = json.loads(domains_path.read_text())
    intent_agent = {}
    for agent, intents in domains.items():
        for intent in intents:
            if intent in intent_agent:
                raise ValueError(f"{intent} is in 2 domains")
            intent_agent[intent] = agent
    if len(domains) != 10 or len(intent_agent) != 150:
        raise ValueError("expected 10 domains of 15 intents each")
    for split in ("train", "val", "test", "oos_train", "oos_val", "oos_test"):
        for row in data[split]:
            if not (isinstance(row, list) and len(row) == 2 and all(isinstance(x, str) for x in row)):
                raise ValueError(f"unexpected row in {split}: {row!r:.80}")
            if row[1] != "oos" and row[1] not in intent_agent:
                raise ValueError(f"unknown intent {row[1]} in {split}")
    return data, list(domains), intent_agent


def per_agent(rows: list, intent_agent: dict, n: int, rng: random.Random) -> list:
    """n requests per agent, drawn at random from the agent's in-scope requests."""
    by_agent = defaultdict(list)
    for text, intent in rows:
        by_agent[intent_agent[intent]].append((text, intent))
    picked = []
    for agent in sorted(by_agent):
        picked += [(t, i, agent) for t, i in rng.sample(by_agent[agent], n)]
    return picked


def build(data: dict, intent_agent: dict) -> tuple[list, list]:
    rng = random.Random(SEED)
    items = []

    def add(split: str, rows: list) -> None:
        for n, (text, intent, agent) in enumerate(rows):
            items.append({
                "id": f"{split}-{n:04d}", "split": split, "text": text.strip(),
                "gold": agent, "clinc_intent": intent,
            })

    test_fit = per_agent(data["test"], intent_agent, TEST_PER_AGENT, rng)
    test_none = [(t, "oos", NONE) for t, _ in rng.sample(data["oos_test"], TEST_NO_FIT)]
    add("test", test_fit + test_none)
    val_fit = per_agent(data["val"], intent_agent, VAL_PER_AGENT, rng)
    # CLINC's validation split has only 100 out-of-scope requests. Its training split's 100
    # are the only others outside the test split, so the validation set takes both.
    val_none = [(t, "oos", NONE) for t, _ in data["oos_val"] + data["oos_train"]]
    add("val", val_fit + val_none)

    by_intent = defaultdict(list)
    for text, intent in data["train"]:
        by_intent[intent].append(text)
    examples = []
    for intent in sorted(by_intent):
        for text in rng.sample(by_intent[intent], EXAMPLES_PER_INTENT):
            examples.append({"text": text.strip(), "agent": intent_agent[intent], "clinc_intent": intent})
    return items, examples


def main(argv: list) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    full_path, domains_path, out_dir = (Path(a) for a in argv)
    data, agents, intent_agent = load(full_path, domains_path)
    items, examples = build(data, intent_agent)
    texts = [i["text"] for i in items]
    if len(set(texts)) != len(texts):
        print("note: some request texts repeat across splits", file=sys.stderr)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    with (out_dir / "examples.jsonl").open("w") as fh:
        for ex in examples:
            fh.write(json.dumps(ex) + "\n")
    counts = defaultdict(int)
    for it in items:
        counts[(it["split"], it["gold"] == NONE)] += 1
    print(
        f"agents: {', '.join(agents)}\n"
        f"test: {counts[('test', False)]} fit an agent, {counts[('test', True)]} fit none\n"
        f"val: {counts[('val', False)]} fit an agent, {counts[('val', True)]} fit none\n"
        f"examples for the embedding router: {len(examples)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
