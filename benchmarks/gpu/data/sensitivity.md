# Sensitivity to the verification session

Both sessions use the same frozen choices, setup costs and input seeds.
The second session is a sensitivity check, with no new optimizer runs.
The IDs column counts distinct winners. Hits use each session's 5% threshold.
Range gives the minimum and maximum hit counts when each input block
alone defines the threshold and ranks the winners. Counts share measurements.
Savings gives the fraction with a positive time saving. Calls is the median
break-even among finite cases. Never means no positive saving. Incomplete
indicates missing comparisons. Failed choices count as misses.

Source compares the original search to torch.mm. Warm rows assume a
populated cache. Transfer charges a single cold evaluation against torch.mm.
Retune compares the same exhaustive holdout choice to each transferred
tile and charges the extra setup. Hits in both holdout tables describe
the transferred tiles. Cache labels identify the original search.

## Small · source

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 4 | 2/5 | 2–4 | 3/5 | 4,766,213 |
| cold | random | 2 | 4 | 3/5 | 0–4 | 5/5 | 11,628,944 |
| cold | iwpso | 1 | 3 | 0/5 | 0–3 | 0/5 | never |
| cold | iwpso | 2 | 3 | 3/5 | 1–3 | 3/5 | 10,820,177 |
| cold | tpe | 1 | 1 | 5/5 | 0–5 | 5/5 | 3,257,451 |
| cold | tpe | 2 | 1 | 5/5 | 0–5 | 5/5 | 7,872,172 |
| cold | autotune | 1 | 2 | 5/5 | 1–5 | 5/5 | 6,596,467 |
| cold | autotune | 2 | 2 | 5/5 | 0–5 | 5/5 | 15,941,462 |
| warm | random | 1 | 3 | 3/5 | 3–5 | 3/5 | 106,835 |
| warm | random | 2 | 3 | 5/5 | 0–5 | 5/5 | 258,184 |
| warm | iwpso | 1 | 3 | 3/5 | 1–4 | 3/5 | 118,814 |
| warm | iwpso | 2 | 3 | 1/5 | 0–4 | 4/5 | 354,902 |
| warm | tpe | 1 | 1 | 5/5 | 0–5 | 5/5 | 109,574 |
| warm | tpe | 2 | 1 | 5/5 | 0–5 | 5/5 | 264,803 |
| warm | autotune | 1 | 2 | 4/5 | 0–4 | 5/5 | 175,634 |
| warm | autotune | 2 | 2 | 4/5 | 0–4 | 5/5 | 424,449 |

## Small · transfer

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 4 | 1/5 | 1–1 | 4/5 | 173,550 |
| cold | random | 2 | 4 | 1/5 | 1–1 | 5/5 | 120,323 |
| cold | iwpso | 1 | 3 | 0/5 | 0–0 | 5/5 | 173,550 |
| cold | iwpso | 2 | 3 | 0/5 | 0–0 | 5/5 | 120,323 |
| cold | tpe | 1 | 1 | 5/5 | 5–5 | 5/5 | 147,715 |
| cold | tpe | 2 | 1 | 5/5 | 5–5 | 5/5 | 116,278 |
| cold | autotune | 1 | 2 | 4/5 | 4–4 | 5/5 | 147,715 |
| cold | autotune | 2 | 2 | 4/5 | 4–4 | 5/5 | 116,278 |
| warm | random | 1 | 3 | 2/5 | 2–2 | 5/5 | 173,550 |
| warm | random | 2 | 3 | 2/5 | 2–2 | 5/5 | 120,323 |
| warm | iwpso | 1 | 3 | 0/5 | 0–0 | 5/5 | 352,671 |
| warm | iwpso | 2 | 3 | 0/5 | 0–0 | 5/5 | 188,092 |
| warm | tpe | 1 | 1 | 5/5 | 5–5 | 5/5 | 147,715 |
| warm | tpe | 2 | 1 | 5/5 | 5–5 | 5/5 | 116,278 |
| warm | autotune | 1 | 2 | 4/5 | 4–4 | 4/5 | 147,715 |
| warm | autotune | 2 | 2 | 4/5 | 4–4 | 5/5 | 116,278 |

## Small · retune

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 4 | 1/5 | 1–1 | 4/5 | 5,477,337 |
| cold | random | 2 | 4 | 1/5 | 1–1 | 4/5 | 6,131,788 |
| cold | iwpso | 1 | 3 | 0/5 | 0–0 | 5/5 | 7,205,683 |
| cold | iwpso | 2 | 3 | 0/5 | 0–0 | 5/5 | 7,990,461 |
| cold | tpe | 1 | 1 | 5/5 | 5–5 | 0/5 | never |
| cold | tpe | 2 | 1 | 5/5 | 5–5 | 0/5 | never |
| cold | autotune | 1 | 2 | 4/5 | 4–4 | 1/5 | 6,949,235 |
| cold | autotune | 2 | 2 | 4/5 | 4–4 | 1/5 | 7,165,433 |
| warm | random | 1 | 3 | 2/5 | 2–2 | 3/5 | 7,205,683 |
| warm | random | 2 | 3 | 2/5 | 2–2 | 3/5 | 7,990,461 |
| warm | iwpso | 1 | 3 | 0/5 | 0–0 | 5/5 | 3,748,991 |
| warm | iwpso | 2 | 3 | 0/5 | 0–0 | 5/5 | 4,273,115 |
| warm | tpe | 1 | 1 | 5/5 | 5–5 | 0/5 | never |
| warm | tpe | 2 | 1 | 5/5 | 5–5 | 0/5 | never |
| warm | autotune | 1 | 2 | 4/5 | 4–4 | 1/5 | 1,793,491 |
| warm | autotune | 2 | 2 | 4/5 | 4–4 | 1/5 | 1,882,067 |

## Large · source

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 5 | 1/5 | 1–1 | 0/5 | never |
| cold | random | 2 | 5 | 1/5 | 1–1 | 0/5 | never |
| cold | iwpso | 1 | 5 | 0/5 | 0–0 | 0/5 | never |
| cold | iwpso | 2 | 5 | 0/5 | 0–0 | 0/5 | never |
| cold | tpe | 1 | 3 | 1/5 | 1–1 | 0/5 | never |
| cold | tpe | 2 | 3 | 1/5 | 1–1 | 0/5 | never |
| cold | autotune | 1 | 3 | 0/5 | 0–0 | 0/5 | never |
| cold | autotune | 2 | 3 | 0/5 | 0–0 | 0/5 | never |
| warm | random | 1 | 5 | 1/5 | 1–1 | 0/5 | never |
| warm | random | 2 | 5 | 1/5 | 1–1 | 0/5 | never |
| warm | iwpso | 1 | 5 | 2/5 | 2–2 | 0/5 | never |
| warm | iwpso | 2 | 5 | 2/5 | 2–2 | 0/5 | never |
| warm | tpe | 1 | 4 | 3/5 | 3–3 | 0/5 | never |
| warm | tpe | 2 | 4 | 3/5 | 3–3 | 0/5 | never |
| warm | autotune | 1 | 2 | 5/5 | 5–5 | 0/5 | never |
| warm | autotune | 2 | 2 | 5/5 | 5–5 | 0/5 | never |

## Large · transfer

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 5 | 1/5 | 0–1 | 3/5 | 324,020 |
| cold | random | 2 | 5 | 1/5 | 0–1 | 3/5 | 315,871 |
| cold | iwpso | 1 | 5 | 2/5 | 2–2 | 3/5 | 124,674 |
| cold | iwpso | 2 | 5 | 2/5 | 1–2 | 3/5 | 133,886 |
| cold | tpe | 1 | 3 | 0/5 | 0–0 | 2/5 | 3,550,612 |
| cold | tpe | 2 | 3 | 0/5 | 0–0 | 2/5 | 7,490,332 |
| cold | autotune | 1 | 3 | 0/5 | 0–0 | 3/5 | 911,782 |
| cold | autotune | 2 | 3 | 0/5 | 0–0 | 3/5 | 1,036,521 |
| warm | random | 1 | 5 | 0/5 | 0–0 | 1/5 | 333,866 |
| warm | random | 2 | 5 | 0/5 | 0–0 | 1/5 | 377,640 |
| warm | iwpso | 1 | 5 | 1/5 | 1–1 | 2/5 | 660,668 |
| warm | iwpso | 2 | 5 | 1/5 | 0–1 | 2/5 | 958,830 |
| warm | tpe | 1 | 4 | 0/5 | 0–0 | 1/5 | 1,196,661 |
| warm | tpe | 2 | 4 | 0/5 | 0–0 | 1/5 | 1,783,773 |
| warm | autotune | 1 | 2 | 0/5 | 0–0 | 3/5 | 1,196,661 |
| warm | autotune | 2 | 2 | 0/5 | 0–0 | 3/5 | 1,783,773 |

## Large · retune

| Cache | Method | Session | IDs | Hits | Range | Savings | Calls |
|---|---|---|---:|---:|---:|---:|---:|
| cold | random | 1 | 5 | 1/5 | 0–1 | 4/5 | 17,400,758 |
| cold | random | 2 | 5 | 1/5 | 0–1 | 4/5 | 16,183,058 |
| cold | iwpso | 1 | 5 | 2/5 | 2–2 | 3/5 | 10,869,526 |
| cold | iwpso | 2 | 5 | 2/5 | 1–2 | 3/5 | 10,500,723 |
| cold | tpe | 1 | 3 | 0/5 | 0–0 | 5/5 | 13,060,477 |
| cold | tpe | 2 | 3 | 0/5 | 0–0 | 5/5 | 12,656,544 |
| cold | autotune | 1 | 3 | 0/5 | 0–0 | 5/5 | 18,357,794 |
| cold | autotune | 2 | 3 | 0/5 | 0–0 | 5/5 | 17,127,550 |
| warm | random | 1 | 5 | 0/5 | 0–0 | 5/5 | 10,869,526 |
| warm | random | 2 | 5 | 0/5 | 0–0 | 5/5 | 10,500,723 |
| warm | iwpso | 1 | 5 | 1/5 | 1–1 | 4/5 | 11,965,002 |
| warm | iwpso | 2 | 5 | 1/5 | 0–1 | 4/5 | 11,578,634 |
| warm | tpe | 1 | 4 | 0/5 | 0–0 | 5/5 | 13,060,477 |
| warm | tpe | 2 | 4 | 0/5 | 0–0 | 5/5 | 12,656,544 |
| warm | autotune | 1 | 2 | 0/5 | 0–0 | 5/5 | 16,670,074 |
| warm | autotune | 2 | 2 | 0/5 | 0–0 | 5/5 | 15,210,157 |
