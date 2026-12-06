"""Build the banking test's requests, with a fixed seed (docs/banking-design.md).

BANKING77 (Casanueva et al., 2020) holds online-banking customer-service queries, each
labeled with 1 of 77 intents. We follow the split of BANKING77-OOS (Zhang et al., 2022):
our 8 agents cover 50 intents, and 27 are held out, so no agent covers them. Off-topic
requests come from CLINC150's out-of-scope test requests that the first test did not use.

    python3 -I prepare_banking.py data/banking77/train.csv data/banking77/test.csv \
        data/clinc/data_full.json data/items.jsonl data/banking/

It writes data/banking/items.jsonl (the requests we route) and data/banking/examples.jsonl
(the labeled requests the embedding router compares against). data/items.jsonl is the
first test's set, read only to leave out the off-topic requests it used. Run it with -I,
because it reads downloaded files. It needs only the standard library.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261206
NONE = "none"
TEST_PER_FIT, TEST_PER_HELD, TEST_OFF = 10, 13, 150
VAL_PER_FIT, VAL_PER_HELD, VAL_OFF = 4, 4, 100
EXAMPLES_PER_INTENT = 10

# The 8 agents and the 50 intents they cover, as listed in docs/banking-design.md.
AGENT_INTENTS = {
    "card_setup": [
        "activate_my_card", "card_arrival", "card_linking", "order_physical_card",
        "getting_spare_card", "card_about_to_expire", "change_pin", "visa_or_mastercard",
        "disposable_card_limits",
    ],
    "card_payments": [
        "card_payment_fee_charged", "card_payment_not_recognised",
        "card_payment_wrong_exchange_rate", "declined_card_payment", "pending_card_payment",
        "reverted_card_payment?", "transaction_charged_twice", "extra_charge_on_statement",
        "direct_debit_payment_not_recognised",
    ],
    "cash_withdrawals": [
        "cash_withdrawal_charge", "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
        "pending_cash_withdrawal", "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "transfers": [
        "balance_not_updated_after_bank_transfer", "beneficiary_not_allowed", "cancel_transfer",
        "declined_transfer", "failed_transfer", "pending_transfer", "transfer_fee_charged",
        "transfer_not_received_by_recipient", "transfer_timing",
    ],
    "top_ups": [
        "automatic_top_up", "pending_top_up", "top_up_failed", "top_up_reverted",
        "verify_top_up", "apple_pay_or_google_pay", "supported_cards_and_currencies",
        "balance_not_updated_after_cheque_or_cash_deposit",
    ],
    "currencies": [
        "exchange_charge", "exchange_via_app", "fiat_currency_support", "country_support",
    ],
    "refunds": ["request_refund", "Refund_not_showing_up"],
    "account": ["edit_personal_details", "why_verify_identity", "lost_or_stolen_phone"],
}
# The 27 held-out intents. Flagged before the run: an agent could arguably take them.
FLAGGED = [
    "card_delivery_estimate", "card_not_working", "contactless_not_working",
    "compromised_card", "pin_blocked", "get_physical_card", "getting_virtual_card",
    "get_disposable_virtual_card", "virtual_card_not_working", "card_acceptance",
    "atm_support", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
    "top_up_by_cash_or_cheque", "top_up_limits", "topping_up_by_card", "exchange_rate",
    "transfer_into_account", "receiving_money", "verify_my_identity",
    "unable_to_verify_identity",
]
NOT_FLAGGED = [
    "lost_or_stolen_card", "card_swallowed", "passcode_forgotten", "terminate_account",
    "age_limit", "verify_source_of_funds",
]
HELD_OUT = FLAGGED + NOT_FLAGGED
# Requests a bank wants a person to see fast. All 7 are held out.
HIGH_STAKES = [
    "lost_or_stolen_card", "compromised_card", "card_swallowed", "pin_blocked",
    "terminate_account", "verify_source_of_funds", "passcode_forgotten",
]


def check_design() -> dict:
    """The intent lists must add up: 50 covered, 27 held out, 77 in all, no overlaps."""
    intent_agent = {}
    for agent, intents in AGENT_INTENTS.items():
        for intent in intents:
            if intent in intent_agent:
                raise ValueError(f"{intent} is under 2 agents")
            intent_agent[intent] = agent
    held = set(HELD_OUT)
    if len(intent_agent) != 50 or len(held) != 27 or len(HELD_OUT) != 27:
        raise ValueError("expected 50 covered and 27 held-out intents")
    if held & set(intent_agent) or not set(HIGH_STAKES) <= held:
        raise ValueError("covered and held-out intents overlap, or a high-stakes one is covered")
    return intent_agent


def read_csv(path: Path, known: set) -> list:
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    if rows[0] != ["text", "category"]:
        raise ValueError(f"unexpected header in {path}: {rows[0]}")
    out = []
    for row in rows[1:]:
        if len(row) != 2 or row[1] not in known:
            raise ValueError(f"unexpected row in {path}: {row!r:.80}")
        out.append((row[0].strip(), row[1]))
    return out


def by_intent(rows: list) -> dict:
    out = defaultdict(list)
    for text, intent in rows:
        out[intent].append(text)
    return out


def build(train: list, test: list, oos_pool: list, intent_agent: dict) -> tuple[list, list]:
    rng = random.Random(SEED)
    flagged, stakes = set(FLAGGED), set(HIGH_STAKES)
    train_by, test_by = by_intent(train), by_intent(test)
    test_texts = {t for t, _ in test}
    items = []

    def add(split: str, rows: list) -> None:
        for n, (text, intent, kind) in enumerate(rows):
            items.append({
                "id": f"b-{split}-{n:04d}", "split": split, "text": text,
                "gold": intent_agent.get(intent, NONE), "kind": kind, "intent": intent,
                "flagged": intent in flagged, "high_stakes": intent in stakes,
            })

    def draw(pool: dict, intents: list, n: int, kind: str, avoid: set) -> list:
        out = []
        for intent in intents:
            texts = sorted({t for t in pool[intent] if t not in avoid})
            out += [(t, intent, kind) for t in rng.sample(texts, n)]
        return out

    covered = sorted(intent_agent)
    test_rows = (
        draw(test_by, covered, TEST_PER_FIT, "fit", set())
        + draw(test_by, sorted(HELD_OUT), TEST_PER_HELD, "ontopic", set())
    )
    off = rng.sample(oos_pool, TEST_OFF + VAL_OFF)
    add("test", test_rows + [(t, "oos", "offtopic") for t in off[:TEST_OFF]])
    # Validation and the embedding examples come from the training split. A training text
    # that also appears in the test split is left out of both.
    val_rows = (
        draw(train_by, covered, VAL_PER_FIT, "fit", test_texts)
        + draw(train_by, sorted(HELD_OUT), VAL_PER_HELD, "ontopic", test_texts)
    )
    add("val", val_rows + [(t, "oos", "offtopic") for t in off[TEST_OFF:]])
    val_texts = {t for t, _, _ in val_rows}
    examples = [
        {"text": t, "agent": intent_agent[i], "intent": i}
        for t, i, _ in draw(train_by, covered, EXAMPLES_PER_INTENT, "fit", test_texts | val_texts)
    ]
    return items, examples


def main(argv: list) -> int:
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    train_path, test_path, clinc_path, first_items, out_dir = (Path(a) for a in argv)
    intent_agent = check_design()
    known = set(intent_agent) | set(HELD_OUT)
    train, test = read_csv(train_path, known), read_csv(test_path, known)
    if set(i for _, i in train) != known or set(i for _, i in test) != known:
        raise ValueError("the CSV files do not hold all 77 intents")
    used = {json.loads(line)["text"] for line in first_items.open()}
    oos = [row[0].strip() for row in json.loads(clinc_path.read_text())["oos_test"]]
    oos_pool = sorted({t for t in oos if t not in used})
    items, examples = build(train, test, oos_pool, intent_agent)
    texts = [i["text"] for i in items]
    if len(set(texts)) != len(texts):
        raise ValueError("a request text appears twice")
    if {e["text"] for e in examples} & set(texts):
        raise ValueError("an embedding example is also a request")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    with (out_dir / "examples.jsonl").open("w") as fh:
        for ex in examples:
            fh.write(json.dumps(ex) + "\n")
    counts = Counter((it["split"], it["kind"]) for it in items)
    print(
        f"agents: {', '.join(AGENT_INTENTS)}\n"
        f"off-topic pool after leaving out the first test's: {len(oos_pool)}\n"
        + "\n".join(
            f"{split}: {counts[(split, 'fit')]} fit, {counts[(split, 'ontopic')]} on-topic "
            f"with no fit, {counts[(split, 'offtopic')]} off-topic"
            for split in ("test", "val")
        )
        + f"\nexamples for the embedding router: {len(examples)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
