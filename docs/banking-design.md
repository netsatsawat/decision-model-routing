# The bank test: design, written before the run

Written on 2026-12-06, before any paid call for this test. Changes after this point are
listed at the end with the reason and the date.

## Why a second test

The first test used CLINC150, a set of requests people send a personal assistant. Its
requests that fit no agent are mostly off-topic for any business, such as "what casino game
has the best odds". A team that builds customer service blocks those with a topic guardrail
before any model runs, for example denied topics in Amazon Bedrock Guardrails. The no-fit
requests that cost a business money are on-topic ones that no agent covers. A topic
guardrail can't block them, because they are on-topic.

This test asks the first test's question for a bank's customer-service assistant. Can a
decision model pick the right agent, and say none when a request is about banking but no
agent covers it?

## The data

BANKING77 (Casanueva et al., 2020, CC BY 4.0) holds online-banking customer-service queries,
each labeled with 1 of 77 intents. I take the texts from PolyAI's release
(github.com/PolyAI-LDN/task-specific-datasets, banking_data/train.csv and test.csv, last
changed in commit 9d08145) and copy both files unchanged into data/banking77/.

I follow the split of BANKING77-OOS (Zhang et al., 2022, arXiv 2106.04564): 50 intents are
covered by my agents, and 27 intents are held out, so no agent covers them. I read only
the intent names from that release (github.com/jianguoz/Few-Shot-Intent-Detection, which
has no license, so I copy none of its files). Off-topic requests come from CLINC150's
out-of-scope test requests (CC BY 3.0). The first test used 500 of its 1,000, so I draw
from the other 500.

Each request is one of 3 kinds:
- fit: one of the 50 covered intents, so one agent covers it
- on-topic, no fit: one of the 27 held-out intents
- off-topic: a CLINC150 out-of-scope request

## The 8 agents

I grouped the 50 covered intents into 8 agents, the way a bank might split its
customer-service work. Every router gets the same descriptions, written from the intents
(BANK_AGENTS in routers.py), in the order of this table. No description names a held-out
intent.

| agent | covers these intents |
|---|---|
| card_setup | activate_my_card, card_arrival, card_linking, order_physical_card, getting_spare_card, card_about_to_expire, change_pin, visa_or_mastercard, disposable_card_limits |
| card_payments | card_payment_fee_charged, card_payment_not_recognised, card_payment_wrong_exchange_rate, declined_card_payment, pending_card_payment, reverted_card_payment?, transaction_charged_twice, extra_charge_on_statement, direct_debit_payment_not_recognised |
| cash_withdrawals | cash_withdrawal_charge, cash_withdrawal_not_recognised, declined_cash_withdrawal, pending_cash_withdrawal, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal |
| transfers | balance_not_updated_after_bank_transfer, beneficiary_not_allowed, cancel_transfer, declined_transfer, failed_transfer, pending_transfer, transfer_fee_charged, transfer_not_received_by_recipient, transfer_timing |
| top_ups | automatic_top_up, pending_top_up, top_up_failed, top_up_reverted, verify_top_up, apple_pay_or_google_pay, supported_cards_and_currencies, balance_not_updated_after_cheque_or_cash_deposit |
| currencies | exchange_charge, exchange_via_app, fiat_currency_support, country_support |
| refunds | request_refund, Refund_not_showing_up |
| account | edit_personal_details, why_verify_identity, lost_or_stolen_phone |

## Requests, fixed with a seed

- Test: 500 that fit (10 per covered intent, from test.csv), 351 on-topic with no fit (13
  per held-out intent, from test.csv) and 150 off-topic (from CLINC150's oos_test). 1,001 in
  all.
- Validation, for the cut-offs only: 200 that fit (4 per covered intent, from train.csv), 108
  on-topic with no fit (4 per held-out intent, from train.csv) and 100 off-topic (from the
  same unused 500 as the test's, none of them in the test).
- Examples for the embedding lookup: 10 per covered intent from train.csv, none of them in
  the validation set.
- 6 texts appear in both train.csv and test.csv. I leave them out of validation and the
  examples. prepare_banking.py builds all of it with the seed 20261206.

## Held-out intents an agent could arguably take

Some held-out intents sit very close to a covered one. A bank might well let that agent
answer. I flagged these before the run by reading each held-out intent against the 8
descriptions. Results are reported with and without them.

Flagged (21): card_delivery_estimate, card_not_working, contactless_not_working,
compromised_card, pin_blocked, get_physical_card, getting_virtual_card,
get_disposable_virtual_card, virtual_card_not_working, card_acceptance, atm_support,
top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_by_cash_or_cheque,
top_up_limits, topping_up_by_card, exchange_rate, transfer_into_account, receiving_money,
verify_my_identity, unable_to_verify_identity.

Not flagged (6): lost_or_stolen_card, card_swallowed, passcode_forgotten, terminate_account,
age_limit, verify_source_of_funds.

## High-stakes requests

For a bank, some requests must reach a person fast: a lost or stolen card, a compromised
card, a card an ATM kept, a blocked PIN, closing an account, a source-of-funds check, and a
forgotten passcode. I report where each router sent the requests of these 7 held-out
intents.

## The routers

The same 6 as the first test, with the agents above and "a bank's customer-service
assistant" in place of "a personal assistant". The triage agent's last sentence changes
too: when it calls no tool, it tells the customer that a person from the team will pick up
the request, because in customer service a request no agent covers goes to a person.
- llm_luna, llm_luna_medium, llm_luna_none, llm_sol: triage agents built the Agents SDK way
- dm_api: the Decisions API with 9 options, the 8 agents and none
- embed: the embedding lookup, with a cut-off set on validation

One new router, from the makers' own advice. Google's [Decisions API
guide](https://aistudio.google.com/docs/decisions-api#best-practices) and TypeSafe's
[Companion Noul pattern](https://docs.typesafe.ai/patterns/companion-noul) both suggest
asking a separate yes or no question, whether any option fits, next to the choice.
- dm_api_scope: one Decisions API call with 2 questions. The first is a yes or no question
  (the API's predicate type): does one of the 8 agents handle the request? A question can't
  see another question's options, so its instructions list the 8 agents. The second picks
  one of the 8 agents, with no none option. The API returns the probability of yes. My
  code says none when it is below 0.5, and takes the second answer otherwise. When the
  first answer is no, the second answer doesn't count, so a refusal there doesn't matter.
  (My dry run of 20 requests showed the API refusing the second question when the first
  had come out at 0.0. I wrote this sentence after that dry run and before the full run.)

I now also save the Decisions API's confidence field next to the probabilities. Cut-offs
still use the probability of the pick. For dm_api_scope that is the probability of yes
times the probability of the agent it picked, or the probability of no when it says none.

## Where each rule lives

- Which agent, or none: the model. The Decisions API picks an option. A triage agent calls
  a transfer tool, or calls no tool, which means none.
- dm_api_scope's none: the model gives the probability of yes. The 0.5 line is my code,
  and it runs live.
- The cut-offs, and sending a pick below one to gpt-6.2-sol, to gpt-6-luna or to a person:
  analyze_banking.py works these out after the run, from the saved calls. Nothing in the
  run escalates a request.
- The embedding router's cut-off: also after the run. Live, it always names an agent.
- Refusals: the Decisions API can answer a question with a refusal. run.py retries it 4
  times, as in the first test, then saves an error. The analysis leaves errors out of the
  rates and reports how many were refusals.
- No guardrail runs in this test. Off-topic requests reach every router, and I report them
  apart, as the share a topic guardrail would have blocked first.
- No agent runs either. The hand-off and the person who picks up a request are where a
  pick would go. I did not test them.

## What I report

The same numbers as the first test, with the requests that fit no agent split into on-topic
and off-topic: right agent on fit, said none on each no-fit kind, waits, cost per 1,000,
paired tests on pass 1, the cut-off and fallback setups, and the break-even share. Plus the
no-fit results without the flagged intents, and where the high-stakes requests went.

In a bank's customer service none goes to a person, so none counts as reaching a person.
One more setup per decision model: a pick below its cut-off goes to a person too.

The break-even share uses the requests that fit and the on-topic ones only, because a
topic guardrail blocks off-topic requests before any router runs.

Every router sees each test request twice (2 passes). Validation runs only the routers that
need a cut-off: dm_api, dm_api_scope and embed.

## Changes after this point

- 2026-12-07, after the run: analyze_banking.py adds one comparison, kept apart in
  `after_run` in the results. embed_cut's rule (the best mean of the 2 validation rates)
  sends far fewer requests that fit an agent to a person than dm_api->person, so the 2
  sit at different trade-offs and their high-stakes rates can't be ranked. The new setup,
  embed_cut_matched, sets the embedding cut-off on validation only, to send the same share
  of validation requests that fit an agent to a person as dm_api at its cut-off. Reason: a
  fact check of the article draft asked whether the decision model beats the embedding
  lookup at one workload. Nothing above changed.
- 2026-12-07: this file reached git in the same commit as the results, so git can't show it
  was written first.
- 2026-12-08: wording only. The title says "bank test" in place of "banking rerun", the
  prose says I and my in place of we and our, and the 2 makers' docs behind dm_api_scope
  now have links. Nothing in the design changed.
