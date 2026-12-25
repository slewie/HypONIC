# RouterBench held-out replay

Retained 25,554 of 25,554 selected questions (0 incomplete, 0 duplicate IDs). Train 15,752, validation 4,915, test 4,887 questions in 4,735 groups.

All prices are historical estimates in dollars per 1,000 questions. Accuracy is a percentage. Means include every seed, including misses. Pass counts test each frozen choice separately. A mean within a limit does not imply that every seed passed. Both targets use the same proposals. Search receives feedback for the quality floor only. The price cap selects a second policy from each prefix without another search.

![Cost and accuracy by policy, and quality passes by search budget](routing.svg)

## Minimum cost at 4,031 or more hits (82.48%)

Intervals are paired 95% group bootstrap intervals for differences from GPT-4 in percentage points and dollars per 1,000. They condition on the fitted routers. The question groups, shared by all seeds, are the sampling units.

| Policy | Calls | Validation pass | Test pass | Accuracy | Cost | Δ accuracy CI | Δ cost CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-3.5 | 1 | 0/1 | 0/1 | 64.13 | 0.1670 | -20.75 to -17.90 | -1.5426 to -1.4881 |
| GPT-4 | 1 | 1/1 | 1/1 | 83.47 | 1.6827 | 0.00 to 0.00 | 0.0000 to 0.0000 |
| Length | 202 | 1/1 | 1/1 | 82.57 | 1.4962 | -1.25 to -0.56 | -0.2187 to -0.1564 |
| Grid | 688 | 1/1 | 0/1 | 82.12 | 1.5859 | -1.76 to -0.94 | -0.1061 to -0.0883 |
| Coin | 101 | 10/10 | 7/10 | 82.50 | 1.6098 | -1.10 to -0.85 | -0.0765 to -0.0694 |
| Random | 20 | 10/10 | 5/10 | 82.51 | 1.6123 | -1.19 to -0.71 | -0.0758 to -0.0652 |
| Random | 60 | 10/10 | 2/10 | 82.34 | 1.5991 | -1.40 to -0.85 | -0.0895 to -0.0775 |
| Random | 200 | 10/10 | 1/10 | 82.21 | 1.5871 | -1.61 to -0.90 | -0.1035 to -0.0880 |
| TPE-1 | 20 | 10/10 | 6/10 | 82.60 | 1.6148 | -1.09 to -0.64 | -0.0730 to -0.0629 |
| TPE-1 | 60 | 10/10 | 3/10 | 82.33 | 1.5934 | -1.44 to -0.84 | -0.0958 to -0.0827 |
| TPE-1 | 200 | 10/10 | 0/10 | 82.21 | 1.5854 | -1.61 to -0.90 | -0.1048 to -0.0899 |
| TPE-10 | 20 | 10/10 | 7/10 | 82.62 | 1.6137 | -1.05 to -0.64 | -0.0742 to -0.0639 |
| TPE-10 | 60 | 10/10 | 6/10 | 82.44 | 1.5958 | -1.29 to -0.77 | -0.0929 to -0.0806 |
| TPE-10 | 200 | 10/10 | 1/10 | 82.30 | 1.5867 | -1.50 to -0.82 | -0.1035 to -0.0888 |
| IWPSO | 20 | 10/10 | 8/10 | 82.84 | 1.6333 | -0.78 to -0.47 | -0.0529 to -0.0457 |
| IWPSO | 60 | 10/10 | 7/10 | 82.62 | 1.6141 | -1.06 to -0.63 | -0.0734 to -0.0637 |
| IWPSO | 200 | 10/10 | 3/10 | 82.39 | 1.5953 | -1.33 to -0.81 | -0.0929 to -0.0818 |

The cheapest eligible fixed endpoint costs $1.6827. Methods meeting the floor on average at lower mean cost include Length (202), Coin (101), Random (20), TPE-1 (20), TPE-10 (20), IWPSO (20), IWPSO (60).

## Maximum accuracy at up to $1.2620 per 1,000 questions

Intervals are paired 95% group bootstrap intervals for differences from GPT-4 in percentage points and dollars per 1,000. They condition on the fitted routers. The question groups, shared by all seeds, are the sampling units.

| Policy | Calls | Validation pass | Test pass | Accuracy | Cost | Δ accuracy CI | Δ cost CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-3.5 | 1 | 1/1 | 1/1 | 64.13 | 0.1670 | -20.75 to -17.90 | -1.5426 to -1.4881 |
| GPT-4 | 1 | 0/1 | 0/1 | 83.47 | 1.6827 | 0.00 to 0.00 | 0.0000 to 0.0000 |
| Length | 202 | 1/1 | 0/1 | 80.13 | 1.2727 | -3.95 to -2.72 | -0.4456 to -0.3742 |
| Grid | 688 | 1/1 | 1/1 | 78.13 | 1.2324 | -6.18 to -4.46 | -0.4711 to -0.4298 |
| Coin | 101 | 10/10 | 9/10 | 77.93 | 1.2512 | -5.98 to -5.07 | -0.4415 to -0.4212 |
| Random | 20 | 10/10 | 10/10 | 76.92 | 1.1497 | -7.35 to -5.71 | -0.5497 to -0.5163 |
| Random | 60 | 10/10 | 10/10 | 77.73 | 1.2067 | -6.47 to -4.99 | -0.4921 to -0.4599 |
| Random | 200 | 10/10 | 10/10 | 78.07 | 1.2288 | -6.10 to -4.65 | -0.4727 to -0.4363 |
| TPE-1 | 20 | 10/10 | 10/10 | 76.88 | 1.1357 | -7.34 to -5.85 | -0.5607 to -0.5326 |
| TPE-1 | 60 | 10/10 | 10/10 | 77.84 | 1.2084 | -6.36 to -4.87 | -0.4914 to -0.4578 |
| TPE-1 | 200 | 10/10 | 10/10 | 78.16 | 1.2281 | -5.98 to -4.60 | -0.4722 to -0.4374 |
| TPE-10 | 20 | 10/10 | 10/10 | 76.87 | 1.1337 | -7.35 to -5.83 | -0.5643 to -0.5335 |
| TPE-10 | 60 | 10/10 | 10/10 | 77.73 | 1.1808 | -6.40 to -5.03 | -0.5195 to -0.4841 |
| TPE-10 | 200 | 10/10 | 10/10 | 78.19 | 1.2231 | -5.93 to -4.60 | -0.4768 to -0.4428 |
| IWPSO | 20 | 10/10 | 10/10 | 77.14 | 1.1475 | -7.05 to -5.59 | -0.5514 to -0.5186 |
| IWPSO | 60 | 10/10 | 10/10 | 77.56 | 1.1953 | -6.58 to -5.20 | -0.5020 to -0.4726 |
| IWPSO | 200 | 10/10 | 10/10 | 77.75 | 1.2007 | -6.40 to -5.02 | -0.4978 to -0.4664 |

## Search cost and variation across seeds

Shared fitting took 32.97 s and validation preparation took 3.21 s. Search time ends at the checkpoint score. It includes proposal generation and scoring, with fitted predictions shared. These CPU measurements are specific to this run. Route time includes text processing for a single policy. After warm-up, we time three full passes in the same shuffled order (seed 42), in batches of up to 256 prompts. We divide median elapsed time by the full question count. Timing is shared by thresholds of the same predictor. The replay made no paid calls.

For the primary selection, margin is the mean number of correct validation answers above the 4,057 required. Negative margins indicate a shortfall. Distinct counts refer to parameter settings, which can produce identical actions. TPE suffixes denote feedback batch size.

| Policy | Calls | Mean distinct | Errors | Mean search s | Route µs/question | Validation cost | Margin | Test pass | Test cost | Test accuracy range | Test cost range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-3.5 | 1 | 1.0 | 0 | 0.0001 | 0.01 | 0.1699 | -877.0 | 0/1 | 0.1670 | 64.13 to 64.13 | 0.1670 to 0.1670 |
| GPT-4 | 1 | 1.0 | 0 | 0.0001 | 0.01 | 1.7111 | 49.0 | 1/1 | 1.6827 | 83.47 to 83.47 | 1.6827 to 1.6827 |
| Length | 202 | 202.0 | 0 | 0.1097 | 0.11 | 1.5326 | 0.0 | 1/1 | 1.4962 | 82.57 to 82.57 | 1.4962 to 1.4962 |
| Grid | 688 | 688.0 | 0 | 0.0487 | 131.25 | 1.6182 | 0.0 | 0/1 | 1.5859 | 82.12 to 82.12 | 1.5859 to 1.5859 |
| Coin | 101 | 101.0 | 0 | 0.0133 | 0.10 | 1.6387 | 4.1 | 7/10 | 1.6098 | 81.62 to 82.93 | 1.5634 to 1.6291 |
| Random | 20 | 20.0 | 0 | 0.0045 | 139.83 | 1.6435 | 16.8 | 5/10 | 1.6123 | 82.12 to 83.10 | 1.5859 to 1.6404 |
| Random | 60 | 60.0 | 0 | 0.0119 | 139.45 | 1.6303 | 8.5 | 2/10 | 1.5991 | 82.12 to 82.73 | 1.5848 to 1.6184 |
| Random | 200 | 200.0 | 0 | 0.0399 | 137.14 | 1.6194 | 2.2 | 1/10 | 1.5871 | 82.12 to 82.53 | 1.5848 to 1.6002 |
| TPE-1 | 20 | 20.0 | 0 | 0.0466 | 143.86 | 1.6452 | 17.2 | 6/10 | 1.6148 | 82.18 to 83.24 | 1.5848 to 1.6626 |
| TPE-1 | 60 | 57.2 | 0 | 0.2142 | 140.52 | 1.6256 | 6.3 | 3/10 | 1.5934 | 82.12 to 82.55 | 1.5848 to 1.6047 |
| TPE-1 | 200 | 133.9 | 0 | 0.8489 | 142.10 | 1.6191 | 3.2 | 0/10 | 1.5854 | 82.12 to 82.36 | 1.5848 to 1.5859 |
| TPE-10 | 20 | 20.0 | 0 | 0.0391 | 149.30 | 1.6452 | 16.6 | 7/10 | 1.6137 | 82.18 to 83.18 | 1.5848 to 1.6566 |
| TPE-10 | 60 | 59.2 | 0 | 0.2010 | 145.48 | 1.6274 | 8.5 | 6/10 | 1.5958 | 82.18 to 82.57 | 1.5848 to 1.6002 |
| TPE-10 | 200 | 156.8 | 0 | 0.8368 | 147.99 | 1.6204 | 5.4 | 1/10 | 1.5867 | 82.12 to 82.53 | 1.5848 to 1.6002 |
| IWPSO | 20 | 19.5 | 0 | 0.0040 | 146.91 | 1.6634 | 25.4 | 8/10 | 1.6333 | 82.12 to 83.43 | 1.5859 to 1.6784 |
| IWPSO | 60 | 47.9 | 0 | 0.0109 | 142.88 | 1.6450 | 16.0 | 7/10 | 1.6141 | 82.12 to 83.00 | 1.5859 to 1.6354 |
| IWPSO | 200 | 93.3 | 0 | 0.0346 | 141.26 | 1.6284 | 7.8 | 3/10 | 1.5953 | 82.12 to 82.61 | 1.5848 to 1.6078 |

## Paired comparisons at the same proposal budget

Each row subtracts the second method from the first for the quality-floor selection. Test differences average the ten observed runs. The 95% intervals resample only question groups and hold those runs fixed. Positive accuracy and negative cost favor the first method. The last column counts lower validation bills by seed number (first / equal / second) where both cleared the validation floor. Check test pass counts before comparing costs.

| Difference | Calls | Accuracy (pp) | 95% CI | Cost | 95% CI | Lower validation cost |
|---|---:|---:|---:|---:|---:|---:|
| IWPSO − TPE-10 | 20 | +0.22 | 0.10 to 0.34 | +0.0196 | 0.0163 to 0.0230 | 3 / 0 / 7 |
| IWPSO − TPE-10 | 60 | +0.18 | 0.06 to 0.30 | +0.0183 | 0.0147 to 0.0219 | 2 / 0 / 8 |
| IWPSO − TPE-10 | 200 | +0.09 | -0.09 to 0.26 | +0.0087 | 0.0042 to 0.0130 | 1 / 1 / 8 |
| Random − TPE-1 | 20 | -0.08 | -0.19 to 0.02 | -0.0025 | -0.0051 to -0.0001 | 4 / 1 / 5 |
| Random − TPE-1 | 60 | +0.01 | -0.09 to 0.12 | +0.0057 | 0.0033 to 0.0083 | 5 / 0 / 5 |
| Random − TPE-1 | 200 | -0.01 | -0.08 to 0.07 | +0.0016 | -0.0002 to 0.0035 | 1 / 8 / 1 |

### Sensitivity to search seeds

Post-hoc 95% percentile ranges for the same differences. We resample question groups and ten whole search runs (12,000 draws). Paired draws match run numbers across methods. Independent draws allow different run numbers since the same seed does not imply the same starting points. Both versions use the same questions on both sides. The split and fitted predictors stay fixed. These pointwise ranges describe sensitivity with only ten runs per method.

| Difference | Calls | Accuracy (pp), paired | Accuracy (pp), independent | Cost, paired | Cost, independent |
|---|---:|---:|---:|---:|---:|
| IWPSO − TPE-10 | 20 | -0.11 to 0.57 | -0.14 to 0.59 | -0.0049 to 0.0423 | -0.0043 to 0.0432 |
| IWPSO − TPE-10 | 60 | -0.06 to 0.42 | -0.05 to 0.42 | 0.0068 to 0.0293 | 0.0071 to 0.0295 |
| IWPSO − TPE-10 | 200 | -0.17 to 0.35 | -0.17 to 0.35 | 0.0013 to 0.0165 | 0.0014 to 0.0167 |
| Random − TPE-1 | 20 | -0.41 to 0.22 | -0.45 to 0.26 | -0.0224 to 0.0171 | -0.0243 to 0.0176 |
| Random − TPE-1 | 60 | -0.22 to 0.23 | -0.22 to 0.23 | -0.0043 to 0.0165 | -0.0033 to 0.0150 |
| Random − TPE-1 | 200 | -0.13 to 0.10 | -0.21 to 0.15 | -0.0010 to 0.0062 | -0.0020 to 0.0064 |

## Breakdown at final budgets

Each family cell shows accuracy / estimated cost. The final column halves GPT-4 prices with every decision unchanged. There is no retuning.

| Target | Policy | arc-challenge (n=314) | hellaswag (n=1955) | mmlu (n=2618) | Half-price scenario |
|---|---|---:|---:|---:|---:|
| quality | GPT-3.5 | 82.80 / 0.0918 | 58.36 / 0.2130 | 66.20 / 0.1417 | 0.1670 |
| price | GPT-3.5 | 82.80 / 0.0918 | 58.36 / 0.2130 | 66.20 / 0.1417 | 0.1670 |
| quality | GPT-4 | 96.50 / 0.9268 | 84.09 / 2.1402 | 81.44 / 1.4317 | 0.8414 |
| price | GPT-4 | 96.50 / 0.9268 | 84.09 / 2.1402 | 81.44 / 1.4317 | 0.8414 |
| quality | Length | 96.50 / 0.9268 | 83.68 / 2.1014 | 80.06 / 1.1126 | 0.7584 |
| price | Length | 96.50 / 0.9268 | 78.77 / 1.6636 | 79.18 / 1.0224 | 0.6591 |
| quality | Grid | 94.90 / 0.7934 | 82.66 / 2.0275 | 80.18 / 1.3511 | 0.7982 |
| price | Grid | 88.85 / 0.4890 | 80.92 / 1.8493 | 74.75 / 0.8609 | 0.6409 |
| quality | Coin | 95.89 / 0.8874 | 82.95 / 2.0470 | 80.55 / 1.3700 | 0.8089 |
| price | Coin | 92.61 / 0.6926 | 76.98 / 1.5857 | 76.87 / 1.0684 | 0.6494 |
| quality | Random | 95.19 / 0.8100 | 82.72 / 2.0354 | 80.27 / 1.3455 | 0.7988 |
| price | Random | 89.17 / 0.4914 | 80.53 / 1.8167 | 74.90 / 0.8783 | 0.6393 |
| quality | TPE-1 | 95.41 / 0.8212 | 82.72 / 2.0359 | 80.25 / 1.3407 | 0.7981 |
| price | TPE-1 | 90.10 / 0.5279 | 79.89 / 1.7740 | 75.44 / 0.9045 | 0.6390 |
| quality | TPE-10 | 95.70 / 0.8378 | 82.78 / 2.0438 | 80.34 / 1.3351 | 0.7986 |
| price | TPE-10 | 90.06 / 0.5355 | 79.74 / 1.7632 | 75.61 / 0.9022 | 0.6368 |
| quality | IWPSO | 95.38 / 0.8320 | 83.07 / 2.0602 | 80.33 / 1.3398 | 0.8025 |
| price | IWPSO | 89.36 / 0.5042 | 79.71 / 1.7553 | 74.89 / 0.8701 | 0.6268 |

The diagnostic oracle achieves 88.54% accuracy at $0.5916 per 1,000. It reads hidden outcomes and cannot serve as a deployable policy.

[Protocol](../../benchmarks/routerbench/README.md) · [Validation selections](selections.csv) · [Per-seed test results](runs.csv)
