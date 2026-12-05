# Results

Test set: 500 requests that fit an agent and 500 that fit none, each routed twice. Rates count both passes. Brackets hold 95% intervals from resampling the requests.

| router | right agent (fit) | caught none (no-fit) | no-fit, without the 56 flagged | median wait | p95 wait | cost per 1,000 |
|---|---|---|---|---|---|---|
| llm_luna | 96.6% [95.0%, 98.0%] | 0.1% [0.0%, 0.3%] | 0.1% | 0.588 s | 0.805 s | $0.078 |
| llm_luna_medium | 96.3% [94.7%, 97.8%] | 31.0% [27.6%, 34.6%] | 34.3% | 0.643 s | 1.260 s | $0.088 |
| llm_luna_none | 95.4% [93.7%, 97.0%] | 25.0% [21.6%, 28.5%] | 27.1% | 0.567 s | 0.751 s | $0.020 |
| llm_sol | 98.6% [97.5%, 99.5%] | 70.2% [66.3%, 74.3%] | 76.8% | 0.774 s | 1.077 s | $3.082 |
| dm_api | 95.8% [94.0%, 97.4%] | 82.7% [79.3%, 85.9%] | 88.9% | 0.292 s | 0.380 s | $0.089 |
| embed | 96.6% [95.0%, 98.2%] | 0.0% [0.0%, 0.0%] | 0.0% | 0.339 s | 0.407 s | $0.000 |
| embed_cut | 91.2% [88.6%, 93.6%] | 82.4% [79.0%, 85.8%] | 88.7% | 0.339 s | 0.407 s | $0.000 |
| dm_api->llm_sol | 98.3% [97.1%, 99.3%] | 74.5% [70.7%, 78.0%] | 81.5% | 0.301 s | 1.259 s | $0.812 |
| dm_api->llm_luna | 97.3% [95.8%, 98.6%] | 56.0% [51.4%, 60.4%] | 62.8% | 0.301 s | 0.935 s | $0.107 |

## Cut-offs (set on validation requests only)

- dm_api: {"cut": 0.83, "accepted_share": 0.749373, "accepted_right": 0.953177, "val_calls": 798, "rule": "lowest probability where accepted picks were right at least 95% of the time"}
- embed: {"cut": 0.4504, "balanced": 0.9325, "val_fit_right": 0.93, "val_nofit_caught": 0.935, "rule": "score with the best mean of the 2 validation rates", "val_calls": 800}

## Paired tests on pass 1 (exact McNemar)

| comparison | kind | requests | only first right | only second right | p |
|---|---|---|---|---|---|
| dm_api vs llm_luna | fit | 500 | 9 | 13 | 0.523467 |
| dm_api vs llm_luna | nofit | 498 | 411 | 0 | < 0.000001 |
| dm_api vs llm_sol | fit | 500 | 3 | 16 | 0.004425 |
| dm_api vs llm_sol | nofit | 498 | 70 | 10 | < 0.000001 |
| dm_api vs llm_luna_medium | fit | 500 | 8 | 12 | 0.503445 |
| dm_api vs llm_luna_medium | nofit | 498 | 257 | 2 | < 0.000001 |
| dm_api vs llm_luna_none | fit | 500 | 16 | 13 | 0.711071 |
| dm_api vs llm_luna_none | nofit | 498 | 295 | 9 | < 0.000001 |
| llm_luna_none vs llm_luna | fit | 500 | 4 | 11 | 0.118469 |
| llm_luna_none vs llm_luna | nofit | 500 | 125 | 0 | < 0.000001 |
| llm_sol vs llm_luna | fit | 500 | 11 | 2 | 0.022461 |
| llm_sol vs llm_luna | nofit | 500 | 352 | 0 | < 0.000001 |
| embed_cut vs dm_api | fit | 500 | 16 | 39 | 0.002667 |
| embed_cut vs dm_api | nofit | 498 | 48 | 49 | 1.0 |

## Break-even share for the decision model (added after the run)

We count a wrong agent and a missed none as one mistake each. Above this share of requests that fit no agent, dm_api makes fewer mistakes than the other router. 0% means it makes fewer at any share. Only requests both answered count. Brackets hold 95% intervals from resampling the requests.

| comparison | break-even share | requests that fit | requests that fit none |
|---|---|---|---|
| dm_api vs llm_luna | 1.0% [0.0%, 3.0%] | 500 | 498 |
| dm_api vs llm_luna_medium | 1.0% [0.0%, 4.3%] | 500 | 498 |
| dm_api vs llm_luna_none | 0.0% [0.0%, 2.6%] | 500 | 498 |
| dm_api vs llm_sol | 18.4% [9.1%, 28.7%] | 500 | 498 |
| dm_api vs dm_api->llm_sol | 23.3% [11.1%, 37.3%] | 500 | 498 |
| dm_api vs dm_api->llm_luna | 5.3% [0.0%, 10.7%] | 500 | 498 |

## Where requests that fit no agent went

- llm_luna: utility 275, home 218, small_talk 143, kitchen_and_dining 100, auto_and_commute 90, travel 61, banking 47, work 41, credit_cards 16, meta 8, none 1
- llm_luna_medium: none 310, home 163, utility 149, small_talk 96, kitchen_and_dining 91, auto_and_commute 77, travel 50, banking 26, work 21, credit_cards 13, meta 4
- llm_luna_none: none 250, utility 176, home 151, small_talk 119, kitchen_and_dining 90, auto_and_commute 82, travel 48, banking 33, work 27, credit_cards 15, meta 9
- llm_sol: none 702, auto_and_commute 62, utility 57, home 56, travel 30, small_talk 25, banking 25, kitchen_and_dining 18, credit_cards 14, work 9, meta 2
- dm_api: none 824, auto_and_commute 36, home 30, utility 26, small_talk 22, travel 18, banking 14, kitchen_and_dining 10, credit_cards 8, work 6, meta 2
- embed: home 138, auto_and_commute 136, small_talk 136, work 122, utility 108, banking 86, kitchen_and_dining 78, travel 76, meta 70, credit_cards 50
- embed_cut: none 824, auto_and_commute 32, work 30, banking 24, utility 24, credit_cards 20, home 16, meta 10, travel 8, small_talk 6, kitchen_and_dining 6
- dm_api->llm_sol: none 742, auto_and_commute 58, utility 49, home 40, travel 30, banking 19, small_talk 18, kitchen_and_dining 18, credit_cards 12, work 8, meta 2
- dm_api->llm_luna: none 558, home 105, utility 76, auto_and_commute 70, small_talk 56, travel 38, kitchen_and_dining 36, banking 25, work 13, credit_cards 12, meta 7

## Other

- llm_luna: wrong agent on fit 3.4%, said none on fit 0.0%, mean wait 0.638 s, same_pick_both_passes 0.919, mean_input_tokens 1035.962, mean_reasoning_tokens 0.043, share_with_reasoning 0.0005
- llm_luna_medium: wrong agent on fit 3.3%, said none on fit 0.4%, mean wait 0.758 s, same_pick_both_passes 0.874, mean_input_tokens 1035.962, mean_reasoning_tokens 18.3805, share_with_reasoning 0.293
- llm_luna_none: wrong agent on fit 4.3%, said none on fit 0.3%, mean wait 0.577 s, same_pick_both_passes 0.878, mean_input_tokens 1042.962, mean_reasoning_tokens 0.066, share_with_reasoning 0.001
- llm_sol: wrong agent on fit 1.1%, said none on fit 0.3%, mean wait 0.815 s, same_pick_both_passes 0.979, mean_input_tokens 1165.962, mean_reasoning_tokens 0.475, share_with_reasoning 0.025
- dm_api: wrong agent on fit 1.6%, said none on fit 2.6%, mean wait 0.304 s, same_pick_both_passes 1.0, mean_input_tokens 712.958918
- embed: wrong agent on fit 3.4%, said none on fit 0.0%, mean wait 0.348 s, same_pick_both_passes 1.0, mean_input_tokens 9.057
- embed_cut: wrong agent on fit 1.4%, said none on fit 7.4%, mean wait 0.348 s, same_pick_both_passes 1.0, mean_input_tokens 9.057
- dm_api->llm_sol: wrong agent on fit 1.1%, said none on fit 0.6%, mean wait 0.494 s, same_pick_both_passes 0.986974, escalated_share 0.234469
- dm_api->llm_luna: wrong agent on fit 2.1%, said none on fit 0.6%, mean wait 0.449 s, same_pick_both_passes 0.973948, escalated_share 0.234469

Errors (calls with no answer after retries): {"llm_luna/test": 0, "llm_luna_medium/test": 0, "llm_luna_none/test": 0, "llm_sol/test": 0, "dm_api/test": 4, "embed/test": 0, "dm_api/val": 2, "embed/val": 0}
Raw calls: 13600. Estimated spend: $6.78.
