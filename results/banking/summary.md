# Results: a bank's customer service

Test set: 500 requests that fit an agent, 351 on-topic requests that fit none (a banking intent no agent covers) and 150 off-topic requests, each routed twice. None means the request goes to a person. Rates count both passes. Brackets hold 95% intervals from resampling the requests.

| router or setup | right agent (fit) | wrong agent (fit) | none (on-topic) | none (on-topic, 78 not flagged) | none (off-topic) | median wait | p95 wait | cost per 1,000 |
|---|---|---|---|---|---|---|---|---|
| llm_luna | 96.0% [94.2%, 97.6%] | 4.0% [2.4%, 5.7%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 5.7% [2.7%, 9.3%] | 0.628 s | 0.944 s | $0.113 |
| llm_luna_medium | 96.1% [94.4%, 97.6%] | 3.7% [2.3%, 5.4%] | 4.6% [2.8%, 6.3%] | 15.4% [9.0%, 22.4%] | 82.0% [76.7%, 86.7%] | 0.700 s | 1.331 s | $0.122 |
| llm_luna_none | 95.3% [93.5%, 96.9%] | 3.8% [2.3%, 5.4%] | 5.7% [3.6%, 8.1%] | 19.2% [10.9%, 27.6%] | 98.0% [95.7%, 99.7%] | 0.626 s | 0.906 s | $0.113 |
| llm_sol | 97.1% [95.6%, 98.5%] | 2.1% [1.0%, 3.4%] | 23.6% [19.4%, 28.1%] | 91.0% [84.0%, 96.2%] | 100.0% [100.0%, 100.0%] | 0.821 s | 1.191 s | $2.519 |
| dm_api | 93.6% [91.4%, 95.6%] | 1.6% [0.6%, 2.8%] | 33.0% [28.2%, 37.9%] | 74.4% [64.1%, 83.3%] | 100.0% [100.0%, 100.0%] | 0.322 s | 0.526 s | $0.067 |
| dm_api_scope | 92.6% [90.2%, 94.8%] | 2.0% [0.8%, 3.4%] | 37.0% [32.2%, 41.9%] | 84.6% [76.9%, 92.3%] | 99.3% [98.0%, 100.0%] | 0.345 s | 0.583 s | $0.129 |
| embed | 96.2% [94.4%, 97.8%] | 3.8% [2.2%, 5.4%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.372 s | 0.590 s | $0.000 |
| embed_cut | 83.4% [80.0%, 86.6%] | 0.8% [0.2%, 1.8%] | 63.0% [58.1%, 67.8%] | 88.5% [80.8%, 94.9%] | 100.0% [100.0%, 100.0%] | 0.372 s | 0.590 s | $0.000 |
| dm_api->person | 61.2% [56.6%, 65.4%] | 0.4% [0.0%, 1.0%] | 90.0% [86.6%, 93.2%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 0.322 s | 0.526 s | $0.067 |
| dm_api->llm_sol | 97.0% [95.4%, 98.4%] | 2.1% [1.0%, 3.4%] | 23.9% [19.7%, 28.4%] | 91.0% [84.0%, 96.2%] | 100.0% [100.0%, 100.0%] | 0.942 s | 1.498 s | $1.350 |
| dm_api->llm_luna | 95.8% [94.0%, 97.5%] | 3.8% [2.2%, 5.5%] | 1.4% [0.3%, 2.8%] | 2.6% [0.0%, 6.4%] | 96.0% [92.6%, 98.7%] | 0.823 s | 1.200 s | $0.124 |
| dm_api_scope->person | 9.6% [7.0%, 12.4%] | 0.2% [0.0%, 0.6%] | 99.7% [99.1%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 0.345 s | 0.583 s | $0.129 |
| dm_api_scope->llm_sol | 96.6% [95.0%, 98.0%] | 2.1% [1.0%, 3.4%] | 26.5% [21.9%, 31.1%] | 91.0% [84.0%, 96.2%] | 100.0% [100.0%, 100.0%] | 1.141 s | 1.600 s | $2.024 |
| dm_api_scope->llm_luna | 95.4% [93.5%, 97.1%] | 3.6% [2.1%, 5.3%] | 12.8% [9.4%, 16.2%] | 41.0% [30.8%, 52.6%] | 99.3% [98.0%, 100.0%] | 0.951 s | 1.325 s | $0.213 |

## The 91 high-stakes requests (lost or stolen card, compromised card, card kept by an ATM, blocked PIN, closing the account, source of funds, forgotten passcode)

No agent covers them, so the right answer is none, which sends them to a person.

| router or setup | reached a person | where they went |
|---|---|---|
| llm_luna | 0.0% [0.0%, 0.0%] | account 73, card_setup 62, cash_withdrawals 18, card_payments 16, transfers 8, top_ups 5 |
| llm_luna_medium | 10.4% [5.5%, 15.9%] | card_setup 65, account 61, none 19, cash_withdrawals 17, card_payments 16, top_ups 3, transfers 1 |
| llm_luna_none | 9.3% [3.8%, 15.4%] | account 67, card_setup 65, none 17, card_payments 16, cash_withdrawals 15, top_ups 2 |
| llm_sol | 69.2% [59.3%, 78.0%] | none 126, card_setup 28, card_payments 20, cash_withdrawals 6, account 2 |
| dm_api | 51.6% [41.8%, 61.5%] | none 94, card_setup 60, card_payments 16, cash_withdrawals 8, account 4 |
| dm_api_scope | 65.9% [56.0%, 74.7%] | none 120, card_setup 38, card_payments 12, cash_withdrawals 12 |
| embed | 0.0% [0.0%, 0.0%] | card_setup 70, cash_withdrawals 40, transfers 24, card_payments 22, top_ups 20, account 4, refunds 2 |
| embed_cut | 79.1% [70.3%, 87.9%] | none 144, card_setup 20, cash_withdrawals 14, card_payments 4 |
| dm_api->person | 94.5% [89.0%, 98.9%] | none 172, card_payments 8, card_setup 2 |
| dm_api->llm_sol | 69.2% [59.3%, 78.0%] | none 126, card_setup 28, card_payments 20, cash_withdrawals 6, account 2 |
| dm_api->llm_luna | 1.1% [0.0%, 3.3%] | account 71, card_setup 62, cash_withdrawals 18, card_payments 16, transfers 8, top_ups 5, none 2 |
| dm_api_scope->person | 100.0% [100.0%, 100.0%] | none 182 |
| dm_api_scope->llm_sol | 69.2% [59.3%, 78.0%] | none 126, card_setup 28, card_payments 20, cash_withdrawals 6, account 2 |
| dm_api_scope->llm_luna | 29.7% [20.9%, 39.6%] | card_setup 62, none 54, account 21, cash_withdrawals 18, card_payments 16, transfers 7, top_ups 4 |

## Cut-offs (set on validation requests only)

- dm_api: {"cut": 0.93, "accepted_share": 0.556373, "accepted_right": 0.960352, "val_calls": 816, "rule": "lowest probability where accepted picks were right at least 95% of the time"}
- dm_api_scope: {"cut": 1.0, "accepted_share": 0.331695, "accepted_right": 0.977778, "val_calls": 814, "rule": "lowest probability where accepted picks were right at least 95% of the time"}
- embed: {"cut": 0.628213, "balanced": 0.794327, "val_fit_right": 0.805, "val_nofit_caught": 0.783654, "rule": "score with the best mean of the 2 validation rates", "val_calls": 816}

## Paired tests on pass 1 (exact McNemar)

| comparison | kind | requests | only first right | only second right | p |
|---|---|---|---|---|---|
| dm_api vs llm_luna | fit | 500 | 6 | 18 | 0.022656 |
| dm_api vs llm_luna | ontopic | 351 | 116 | 0 | < 0.000001 |
| dm_api vs llm_luna | offtopic | 149 | 140 | 0 | < 0.000001 |
| dm_api vs llm_sol | fit | 500 | 2 | 20 | 0.000121 |
| dm_api vs llm_sol | ontopic | 351 | 53 | 18 | 3.9e-05 |
| dm_api vs llm_sol | offtopic | 149 | 0 | 0 | 1.0 |
| dm_api vs llm_luna_medium | fit | 500 | 4 | 17 | 0.007197 |
| dm_api vs llm_luna_medium | ontopic | 351 | 97 | 0 | < 0.000001 |
| dm_api vs llm_luna_medium | offtopic | 149 | 23 | 0 | < 0.000001 |
| dm_api vs llm_luna_none | fit | 500 | 6 | 15 | 0.078354 |
| dm_api vs llm_luna_none | ontopic | 351 | 98 | 0 | < 0.000001 |
| dm_api vs llm_luna_none | offtopic | 149 | 2 | 0 | 0.5 |
| dm_api_scope vs dm_api | fit | 500 | 6 | 11 | 0.332306 |
| dm_api_scope vs dm_api | ontopic | 351 | 38 | 24 | 0.097954 |
| dm_api_scope vs dm_api | offtopic | 149 | 0 | 1 | 1.0 |
| dm_api_scope vs llm_luna | fit | 500 | 7 | 24 | 0.003327 |
| dm_api_scope vs llm_luna | ontopic | 351 | 130 | 0 | < 0.000001 |
| dm_api_scope vs llm_luna | offtopic | 150 | 140 | 0 | < 0.000001 |
| llm_luna_none vs llm_luna | fit | 500 | 2 | 5 | 0.453125 |
| llm_luna_none vs llm_luna | ontopic | 351 | 18 | 0 | 8e-06 |
| llm_luna_none vs llm_luna | offtopic | 150 | 139 | 0 | < 0.000001 |
| llm_sol vs llm_luna | fit | 500 | 10 | 4 | 0.179565 |
| llm_sol vs llm_luna | ontopic | 351 | 81 | 0 | < 0.000001 |
| llm_sol vs llm_luna | offtopic | 150 | 141 | 0 | < 0.000001 |
| embed_cut vs dm_api | fit | 500 | 9 | 60 | < 0.000001 |
| embed_cut vs dm_api | ontopic | 351 | 116 | 11 | < 0.000001 |
| embed_cut vs dm_api | offtopic | 149 | 0 | 0 | 1.0 |

## Break-even share, on-topic requests only

We count a wrong agent and a missed none as one mistake each. Above this share of on-topic requests that fit no agent, the first router makes fewer mistakes than the second. Off-topic requests are left out, because a topic guardrail blocks them before any router runs.

| comparison | break-even share | requests that fit | on-topic requests that fit none |
|---|---|---|---|
| dm_api vs llm_luna | 6.8% [1.7%, 11.5%] | 500 | 351 |
| dm_api vs llm_luna_medium | 8.1% [2.6%, 13.1%] | 500 | 351 |
| dm_api vs llm_luna_none | 5.9% [0.0%, 11.3%] | 500 | 351 |
| dm_api vs llm_sol | 27.1% [14.6%, 43.3%] | 500 | 351 |
| dm_api_scope vs llm_luna | 8.4% [3.5%, 13.2%] | 500 | 351 |
| dm_api_scope vs llm_luna_medium | 9.7% [4.6%, 14.9%] | 500 | 351 |
| dm_api_scope vs llm_luna_none | 7.9% [2.1%, 13.4%] | 500 | 351 |
| dm_api_scope vs llm_sol | 25.2% [14.9%, 36.1%] | 500 | 351 |

## Added after the run: the embedding lookup at the decision model's workload

Added on 2026-12-07. embed_cut uses its own rule, so it sends fewer requests that fit an agent to a person than dm_api->person and the 2 sit at different trade-offs. Here the embedding cut-off is set on validation only, to send the same share of validation requests that fit an agent to a person as dm_api at 0.93 (41.5% of 400 calls). It came out at 0.697079.

| setup | reached a person (high-stakes) | right agent (fit) | none (fit) | wrong agent (fit) | none (on-topic) |
|---|---|---|---|---|---|
| dm_api->person | 94.5% [89.0%, 98.9%] | 61.2% [56.6%, 65.4%] | 38.4% [34.4%, 42.6%] | 0.4% [0.0%, 1.0%] | 90.0% [86.6%, 93.2%] |
| embed_cut_matched | 96.7% [92.3%, 100.0%] | 59.2% [54.8%, 63.4%] | 40.6% [36.4%, 44.8%] | 0.2% [0.0%, 0.6%] | 88.0% [84.3%, 91.2%] |

Exact McNemar tests on pass 1, embed_cut_matched vs dm_api->person:

- fit: 500 requests, only embed_cut_matched right 78, only dm_api->person right 88, p 0.484957
- ontopic: 351 requests, only embed_cut_matched right 24, only dm_api->person right 31, p 0.418754
- high_stakes: 91 requests, only embed_cut_matched right 5, only dm_api->person right 3, p 0.726562

## Where on-topic requests that fit no agent went

- llm_luna: card_setup 251, account 152, top_ups 118, transfers 62, cash_withdrawals 40, currencies 40, card_payments 39
- llm_luna_medium: card_setup 242, account 134, top_ups 116, card_payments 50, transfers 50, currencies 43, cash_withdrawals 35, none 32
- llm_luna_none: card_setup 249, account 134, top_ups 112, transfers 51, card_payments 41, none 40, currencies 38, cash_withdrawals 37
- llm_sol: none 166, card_setup 165, top_ups 103, card_payments 76, transfers 63, account 56, currencies 47, cash_withdrawals 26
- dm_api: none 232, card_setup 170, top_ups 108, card_payments 70, account 50, transfers 34, currencies 26, cash_withdrawals 12
- dm_api_scope: none 260, card_setup 142, top_ups 104, card_payments 56, account 44, transfers 44, cash_withdrawals 26, currencies 26
- embed: card_setup 222, top_ups 136, cash_withdrawals 86, transfers 76, card_payments 68, account 58, currencies 54, refunds 2
- embed_cut: none 442, card_setup 94, top_ups 80, account 40, cash_withdrawals 16, transfers 14, card_payments 10, currencies 6
- dm_api->person: none 632, top_ups 32, card_payments 14, account 10, card_setup 10, currencies 2, transfers 2
- dm_api->llm_sol: none 168, card_setup 161, top_ups 103, card_payments 78, transfers 63, account 56, currencies 47, cash_withdrawals 26
- dm_api->llm_luna: card_setup 247, account 148, top_ups 118, transfers 62, card_payments 41, currencies 40, cash_withdrawals 36, none 10
- dm_api_scope->person: none 700, currencies 2
- dm_api_scope->llm_sol: none 186, card_setup 155, top_ups 103, card_payments 76, transfers 61, account 54, currencies 41, cash_withdrawals 26
- dm_api_scope->llm_luna: card_setup 241, top_ups 115, none 90, account 87, transfers 60, card_payments 39, cash_withdrawals 36, currencies 34

## Other

- llm_luna: none on fit 0.0%, mean wait 0.682 s, same_pick_both_passes 0.957043, mean_input_tokens 834.702298, mean_reasoning_tokens 0.326673
- llm_luna_medium: none on fit 0.2%, mean wait 0.776 s, same_pick_both_passes 0.92008, mean_input_tokens 834.702298, mean_reasoning_tokens 18.17982
- llm_luna_none: none on fit 0.9%, mean wait 0.694 s, same_pick_both_passes 0.973027, mean_input_tokens 836.702298, mean_reasoning_tokens 0.0
- llm_sol: none on fit 0.8%, mean wait 0.907 s, same_pick_both_passes 0.985015, mean_input_tokens 938.702298, mean_reasoning_tokens 0.711788
- dm_api: none on fit 4.8%, mean wait 0.351 s, same_pick_both_passes 1.0, mean_input_tokens 537.707
- dm_api_scope: none on fit 5.4%, mean wait 0.378 s, same_pick_both_passes 1.0, mean_input_tokens 1028.071928
- embed: none on fit 0.0%, mean wait 0.401 s, same_pick_both_passes 1.0, mean_input_tokens 11.901099
- embed_cut: none on fit 15.8%, mean wait 0.401 s, same_pick_both_passes 1.0, mean_input_tokens 11.901099
- dm_api->person: none on fit 38.4%, mean wait 0.351 s, same_pick_both_passes 1.0, below_cut_share 0.507, mean_input_tokens 537.707
- dm_api->llm_sol: none on fit 0.9%, mean wait 0.829 s, same_pick_both_passes 0.986, escalated_share 0.507
- dm_api->llm_luna: none on fit 0.4%, mean wait 0.696 s, same_pick_both_passes 0.985, escalated_share 0.507
- dm_api_scope->person: none on fit 90.2%, mean wait 0.378 s, same_pick_both_passes 1.0, below_cut_share 0.751249, mean_input_tokens 1028.071928
- dm_api_scope->llm_sol: none on fit 1.3%, mean wait 1.080 s, same_pick_both_passes 0.986014, escalated_share 0.751249
- dm_api_scope->llm_luna: none on fit 1.0%, mean wait 0.887 s, same_pick_both_passes 0.988012, escalated_share 0.751249

Errors (calls with no answer after retries): {"llm_luna/test": 0, "llm_luna_medium/test": 0, "llm_luna_none/test": 0, "llm_sol/test": 0, "dm_api/test": 2, "dm_api_scope/test": 0, "embed/test": 0, "dm_api/val": 0, "dm_api_scope/val": 2, "embed/val": 0}
Of those, refusals: {"llm_luna/test": 0, "llm_luna_medium/test": 0, "llm_luna_none/test": 0, "llm_sol/test": 0, "dm_api/test": 2, "dm_api_scope/test": 0, "embed/test": 0, "dm_api/val": 0, "dm_api_scope/val": 2, "embed/val": 0}
Raw calls: 16462. Estimated spend: $6.29.
