# Sensitivity to shared contexts and subject mix

The screen flagged 32 cross-split pairs involving 21 distinct test questions. Two questions about the same passage may have different answers. The screen can miss paraphrases or flag unrelated questions.

The 321 professional law questions account for 50.32% of the length rule's savings and 28 of its 44 net lost hits.

These post-hoc slices keep every choice fixed. Each uses its own GPT-4 total and one-point accuracy allowance. Savings and accuracy loss describe the length rule. Counts show how many of ten runs reached the accuracy floor at each proposal budget. No slice was used to fit, tune or rank policies.

| Test slice | Questions | Required hits | Savings | Loss (pp) | IWPSO (20 / 60 / 200) | TPE-10 (20 / 60 / 200) |
|---|---:|---:|---:|---:|---:|---:|
| All | 4,887 | 4,031 | 11.08% | 0.90 | 8 / 7 / 3 | 7 / 6 / 1 |
| Exclude flagged questions | 4,866 | 4,016 | 10.56% | 0.82 | 8 / 7 / 3 | 7 / 6 / 1 |
| Exclude professional law | 4,566 | 3,818 | 6.20% | 0.35 | 8 / 7 / 3 | 4 / 2 / 0 |
