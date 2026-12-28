# Development pilot · applied-v1

**Feasible at 96 fresh starts per task, pending a separate decision.**

Six paired starts per task. The transfer column uses a separate slice of development data. Final test data remain reserved. Losses are medians across starts, except for the two single controls. Counts sum across runs within a method. Improvement means a strict CV gain after call ten. Post-start calls include repeats. Repeats count exact physical configurations within each run. Positive paired gain favors the candidate.

## digits

258.12 s elapsed. 2160 search calls, 6480 fold fits, 0 failed calls. Mean fit and prediction 39.22 ms (median 32.40, range 22.62–155.60). Search overhead including logging 1.10 s. The two controls on both CV panels cost 0.50 s (12 fits). 38 separate transfer fits cost 1.43 s.

| Method | CV loss | Transfer loss | Improved start | Post-start calls | Adaptive | Repeats | Search s, median [min, max] |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 2.002% | 3.472% | — | — | — | — | — |
| manual | 1.828% | 2.083% | — | — | — | — | — |
| ACO | 1.610% | 2.083% | 6/6 | 300 | 300 | 0 | 6.250 [5.488, 6.515] |
| GWO | 1.610% | 2.083% | 6/6 | 300 | 300 | 0 | 6.453 [5.588, 7.540] |
| Random | 1.697% | 2.083% | 5/6 | 300 | 0 | 0 | 7.910 [7.359, 10.438] |
| Local | 1.741% | 2.083% | 5/6 | 300 | 300 | 128 | 6.050 [5.600, 6.978] |
| TPE | 1.654% | 2.083% | 6/6 | 300 | 300 | 0 | 7.542 [6.876, 11.510] |
| DE | 1.741% | 2.257% | 6/6 | 300 | 300 | 1 | 6.703 [5.683, 12.241] |

| Candidate | Transfer W/T/L vs TPE | Median paired gain | Pilot SD used | Eligible N |
|---|---:|---:|---:|---|
| ACO | 2/3/1 | 0.000% | 0.278% | 96, 120 |
| GWO | 2/3/1 | 0.000% | 0.278% | 96, 120 |

## diabetes

30.21 s elapsed. 2160 search calls, 6480 fold fits, 0 failed calls. Mean fit and prediction 4.43 ms (median 4.22, range 3.71–13.42). Search overhead including logging 0.95 s. The two controls on both CV panels cost 0.09 s (12 fits). 38 separate transfer fits cost 0.27 s.

| Method | CV loss | Transfer loss | Improved start | Post-start calls | Adaptive | Repeats | Search s, median [min, max] |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 73.2735 | 77.0722 | — | — | — | — | — |
| manual | 57.9756 | 60.7390 | — | — | — | — | — |
| ACO | 54.8050 | 56.8723 | 6/6 | 300 | 300 | 0 | 0.822 [0.778, 0.830] |
| GWO | 54.9016 | 56.8187 | 5/6 | 300 | 300 | 0 | 0.808 [0.778, 0.824] |
| Random | 54.9113 | 56.7998 | 4/6 | 300 | 0 | 0 | 0.789 [0.764, 0.802] |
| Local | 54.9501 | 57.0023 | 6/6 | 300 | 300 | 74 | 0.803 [0.768, 0.827] |
| TPE | 54.8331 | 56.8222 | 6/6 | 300 | 300 | 0 | 0.912 [0.892, 1.013] |
| DE | 54.8649 | 56.7959 | 5/6 | 300 | 300 | 3 | 0.834 [0.794, 0.901] |

| Candidate | Transfer W/T/L vs TPE | Median paired gain | Pilot SD used | Eligible N |
|---|---:|---:|---:|---|
| ACO | 2/0/4 | -0.0447 | 0.5000 | 48, 72, 96, 120 |
| GWO | 2/0/4 | -0.0377 | 0.5000 | 48, 72, 96, 120 |

## Sensitivity of the design

Exact power uses the pilot tie fraction and assumes 75% wins among non-ties. Simulated rejection and precision use twice the useful reduction without additional ties. Each of these three probabilities must reach 80%. The null column checks rejection with zero simulated effect. These scenarios describe the design and do not test the pilot winners.

| Task | Candidate | N | Exact power | Simulated rejection | Precision | Null rejection |
|---|---|---:|---:|---:|---:|---:|
| digits | ACO | 48 | 41.81% | 100.00% | 100.00% | 0.69% |
| digits | ACO | 72 | 66.44% | 100.00% | 100.00% | 0.77% |
| digits | ACO | 96 | 82.69% | 100.00% | 100.00% | 0.84% |
| digits | ACO | 120 | 91.81% | 100.00% | 100.00% | 0.71% |
| digits | GWO | 48 | 41.81% | 100.00% | 100.00% | 0.66% |
| digits | GWO | 72 | 66.44% | 100.00% | 100.00% | 0.93% |
| digits | GWO | 96 | 82.69% | 100.00% | 100.00% | 0.97% |
| digits | GWO | 120 | 91.81% | 100.00% | 100.00% | 0.83% |
| diabetes | ACO | 48 | 80.01% | 100.00% | 100.00% | 0.44% |
| diabetes | ACO | 72 | 95.82% | 100.00% | 100.00% | 0.56% |
| diabetes | ACO | 96 | 99.55% | 100.00% | 100.00% | 1.17% |
| diabetes | ACO | 120 | 99.91% | 100.00% | 100.00% | 0.94% |
| diabetes | GWO | 48 | 80.01% | 100.00% | 100.00% | 0.54% |
| diabetes | GWO | 72 | 95.82% | 100.00% | 100.00% | 0.71% |
| diabetes | GWO | 96 | 99.55% | 100.00% | 100.00% | 0.85% |
| diabetes | GWO | 120 | 99.91% | 100.00% | 100.00% | 0.80% |

## Feasibility

Search calls exclude controls. Fold fits include both controls. Refits include all choices and controls. Estimates include 25% reserve. The live deadline is a separate per-search budget.

| Task | N | Calls | Fold fits | Refits | Factor | Deadline s | Minutes / cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| digits | 48 | 36000 | 108006 | 578 | 1.56 | 10.544 | 139.8 / 240 |
| digits | 72 | 44640 | 133926 | 722 | 1.56 | 10.544 | 173.4 / 240 |
| digits | 96 | 53280 | 159846 | 866 | 1.56 | 10.544 | 206.9 / 240 |
| digits | 120 | 61920 | 185766 | 1010 | 1.56 | 10.544 | 240.5 / 240 |
| diabetes | 48 | 36000 | 108006 | 578 | 2.19 | 1.794 | 22.9 / 60 |
| diabetes | 72 | 44640 | 133926 | 722 | 2.19 | 1.794 | 28.4 / 60 |
| diabetes | 96 | 53280 | 159846 | 866 | 2.19 | 1.794 | 33.8 / 60 |
| diabetes | 120 | 61920 | 185766 | 1010 | 2.19 | 1.794 | 39.3 / 60 |

[Protocol](../README.md) · [Reproduction](../PILOT.md) · [Sensitivity scenarios](sensitivity.csv) · [Measurement environment](environment.json)
