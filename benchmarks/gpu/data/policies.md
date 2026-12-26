# Selection audit

Hardware trials with the original duplicate policy. Each origin column gives
winners (successful winners). Repairs take precedence over position.
Start means slots 1–4 and later means direct proposals after slot 4.
TPE receives each observation immediately and has four startup trials.
IWPSO updates after four. Random and exhaustive order ignore scores.

| Grid | Cache | Method | Replacements / calls | Start | Later | Repair | Exhaustive |
|---|---|---|---:|---:|---:|---:|---:|
| small | cold | random | 9/40 | 3 (0) | 0 (0) | 2 (2) | 0 (0) |
| small | cold | iwpso | 10/40 | 4 (0) | 1 (0) | 0 (0) | 0 (0) |
| small | cold | tpe | 18/40 | 2 (2) | 0 (0) | 3 (3) | 0 (0) |
| small | cold | autotune | 0/80 | 0 (0) | 0 (0) | 0 (0) | 5 (5) |
| small | warm | random | 9/40 | 2 (0) | 2 (2) | 1 (1) | 0 (0) |
| small | warm | iwpso | 10/40 | 0 (0) | 4 (2) | 1 (1) | 0 (0) |
| small | warm | tpe | 19/40 | 2 (2) | 0 (0) | 3 (3) | 0 (0) |
| small | warm | autotune | 0/80 | 0 (0) | 0 (0) | 0 (0) | 5 (4) |
| large | cold | random | 10/80 | 1 (0) | 4 (1) | 0 (0) | 0 (0) |
| large | cold | iwpso | 24/80 | 3 (0) | 0 (0) | 2 (0) | 0 (0) |
| large | cold | tpe | 34/80 | 4 (0) | 0 (0) | 1 (1) | 0 (0) |
| large | cold | autotune | 0/350 | 0 (0) | 0 (0) | 0 (0) | 5 (0) |
| large | warm | random | 10/80 | 1 (0) | 4 (1) | 0 (0) | 0 (0) |
| large | warm | iwpso | 27/80 | 1 (0) | 2 (1) | 2 (1) | 0 (0) |
| large | warm | tpe | 42/80 | 0 (0) | 2 (0) | 3 (3) | 0 (0) |
| large | warm | autotune | 0/350 | 0 (0) | 0 (0) | 0 (0) | 5 (5) |

## Offline control

Optuna 5.1.0. For each grid, cache and seed, all methods read
the same exhaustive tuning measurements, start with the same four legal
tiles sampled without replacement (seed + 17000), and ask in fours.
In paid mode duplicates consume slots at the same recorded score.
Repair mode substitutes unseen tiles. Both modes exclude forbidden tiles.
Success uses independent verification. Counts cover five search seeds.
These are conditional simulations with shared noise and no new hardware
or optimizer time measurements. A missing grid score precludes replay.

| Grid | Cache | Duplicates | Method | Unique / paid | Successes |
|---|---|---|---|---:|---:|
| small | cold | paid | random | 35/40 | 4/5 |
| small | cold | paid | iwpso | 31/40 | 4/5 |
| small | cold | paid | tpe | 35/40 | 4/5 |
| small | cold | repair | random | 40/40 | 4/5 |
| small | cold | repair | iwpso | 40/40 | 4/5 |
| small | cold | repair | tpe | 40/40 | 4/5 |
| small | warm | paid | random | 35/40 | 3/5 |
| small | warm | paid | iwpso | 32/40 | 4/5 |
| small | warm | paid | tpe | 35/40 | 4/5 |
| small | warm | repair | random | 40/40 | 3/5 |
| small | warm | repair | iwpso | 40/40 | 4/5 |
| small | warm | repair | tpe | 40/40 | 4/5 |
| large | cold | paid | random | 71/80 | 2/5 |
| large | cold | paid | iwpso | 55/80 | 1/5 |
| large | cold | paid | tpe | 65/80 | 1/5 |
| large | cold | repair | random | 80/80 | 2/5 |
| large | cold | repair | iwpso | 80/80 | 1/5 |
| large | cold | repair | tpe | 80/80 | 0/5 |
| large | warm | paid | random | 71/80 | 3/5 |
| large | warm | paid | iwpso | 54/80 | 4/5 |
| large | warm | paid | tpe | 68/80 | 2/5 |
| large | warm | repair | random | 80/80 | 3/5 |
| large | warm | repair | iwpso | 80/80 | 4/5 |
| large | warm | repair | tpe | 80/80 | 2/5 |
