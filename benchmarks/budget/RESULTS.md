# M17 · Buy a budget for the workload, skip the four-call stop experiment

**Retain the volume table as a benchmark candidate.** On this CPU retrieval
archive, choosing Local's budget by planned request count saved **9.527%**
against always buying four trials. Against a simpler alternative that
skips tuning for ten requests and buys ten trials otherwise, the table saved
**0.867%** in a post-review comparison. The four-call stop rule added **0.211%**
against that table. Even perfect foresight at the same decision point could
save only **0.608%**. The predeclared 5% hurdle is out of reach here.

[Protocol](README.md) · [Frozen choices](choices.csv) · [Costs](costs.csv) ·
[Paired comparisons](contrasts.csv) · [Block effects](primary.json)

## What the choices cost

Mean total milliseconds including serial tuning and serving. The primary
scenario assumes history on hand and no extra fee. Keep uses ID 14.
F uses one development-selected budget, V looks up planned N, A can
shorten V after four trials. Strong uses the best simple development choice
at that N. Grid pays for all 36 IDs, once per block.

| Requests | Keep | Local F | Local V | Local A | Local 20 | Grid | Strong |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 18.58 | 23.21 | 18.58 | 18.58 | 55.41 | 83.54 | 18.58 |
| 100 | 185.81 | 155.16 | 149.01 | 148.21 | 175.75 | 197.89 | 149.01 |
| 1,000 | 1,858.09 | 1,474.66 | 1,360.92 | 1,358.05 | 1,379.15 | 1,341.44 | 1,332.41 |
| 10,000 | 18,580.93 | 14,669.71 | 13,428.95 | 13,422.91 | 13,413.17 | 12,776.87 | 12,761.09 |

The [development table](settings.json) was frozen at 362c255 before M17
evaluation scoring. The columns below are trial counts. Strong chooses
keep, Local V, TPE V and TPE V in order. A threshold uses six ratios each
time it is defined. Local's threshold is 0.68851 for all eligible volumes.

| Method | F | V at 10 | 100 | 1,000 | 10,000 | A stops / eligible | V vs F | A vs V | V vs keep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0 | 0 | 10 | 18 | 18 | 7/252 | +15.394% | −0.114% | +15.394% |
| Local | 4 | 0 | 6 | 10 | 10 | 60/252 | +9.527% | +0.211% | +18.569% |
| TPE | 0 | 0 | 6 | 16 | 16 | 2/252 | +17.296% | −0.013% | +17.296% |

Each percentage averages paired ratios with the second policy as denominator.
Equal weight on small N strongly penalizes fixed search. For Random and TPE
F happens to be keep. These gains depend on this distribution of demand.
One cannot subtract savings percentages to obtain a paired contrast.

## Where the benefit comes from

Local mean paired gain in percentage points of each reference bill.
Each full bar character represents about one percentage point.

```text
Requests     V over F                    A over V
      10     ███████████████████▋ 19.64              0.00
     100     ███▌                  3.53   ▌          0.57
   1,000     ███████▏              7.10   ▎          0.22
  10,000     ███████▉              7.84   ▏          0.05
```

* At ten requests skipping search avoids a mean 4.63 ms net loss on F.
  This single scenario contributes 4.91 percentage points of V's 9.53.
  At 100, buying six instead of four wins on average but costs more in
  55/84 pairs. At each larger volume it loses in 28/84. Across volumes
  V loses to F in 111/336 cases, by up to 3.525% relatively and up to
  345.15 ms in absolute terms. V never loses to keep at planned volume.
* V/F has a block median of 9.245% and leave-one-block-out means of
  9.240–9.566%. By seed 17, 43 and 89 the means are 7.80%, 2.17% and
  18.62%. V beats Local 20 by 20.779% and grid by 23.972% overall,
  yet at 10,000 requests even Local 20 has a slightly lower mean bill.
* A/V has a block median of 0.271%, descriptive 95% block bootstrap
  interval **0.157–0.268%**, and leave-one-out means 0.195–0.219%.
  No observed pair lost. All stops came from seed 43 in the same 20
  blocks repeated at three volumes. Only two of 60 changed the winner.
  At 100 all 20 saved a pair without changing the ID. At 1,000 and
  10,000 one ID changed at each volume. The 192 eligible continuations
  and 84 pass-through decisions cost the same as V before extra logic.
* A trails strong by 1.632%, V by 1.842%. At 1,000 and 10,000 Local V
  trails TPE V by 2.131% and 5.235% respectively. The worst individual
  deficit against strong is 20.727% for either Local policy. Strong saves
  19.851% against keep. Strong changes both method and budget.
* Even choosing freely after seeing validation over 0, 2, …, 20 yields
  only 0.836% above Local V. Restricting foresight to A's options gives
  0.608% (0, 1.818, 0.430 and 0.185% by volume). Those are upper bounds
  on this archive for these choices. Random and TPE stopped rarely and
  lost up to 8.465% and 8.288% against their V. Their restricted ceilings
  are 0.368% and 0.343%. The few stops alone cannot establish general harm.

## How much does varying the positive budget add?

This [post-review comparison](launch.csv) uses the same launch decisions
as V. When a search starts, the simpler policy buys one positive budget
[fitted on development](skip.json) for all active volumes. Both policies
skip tuning for ten requests and launch 252 of 336 times per method under the
equal-volume mix. Calls below are conditional on launching. Gains and
loss counts include all 336 decisions per method.

| Method | Single budget | Mean V calls | V gain vs single budget with skips | V losses |
|---|---:|---:|---:|---:|
| Random | 14 | 15.33 | +0.843% | 141 |
| Local | 10 | 8.67 | +0.867% | 14 |
| TPE | 12 | 12.67 | +1.913% | 106 |

Local differs only at 100 requests. Buying six trials instead of ten
saves 3.466% on average there, with 14 losses in 84 pairs. Across all
volumes the mean saving is 1.276 ms. This isolates the incremental
benefit of varying the positive budget for these launch decisions.
The comparison was proposed after inspecting the pilot. Its denominator
differs from V/F, so subtracting the percentages cannot allocate the
original gain between starting and sizing a search.

## Holding the number of trials fixed

Strong uses TPE 16 where Local V uses 10 at the two largest volumes.
The [post-review comparison](equal_calls.csv) holds the number of calls
fixed and matches 84 paths by block and start at each volume. Positive
values favor TPE, using the Local total as denominator throughout.

| Requests | TPE vs Local, both 10 | TPE vs Local, both 16 |
|---:|---:|---:|
| 1,000 | -4.590% | +2.434% |
| 10,000 | -3.429% | +4.469% |

At 1,000 requests TPE and Local cost 1,414.35 and 1,360.92 ms with
ten calls, then 1,332.41 and 1,372.52 ms with sixteen. The ranking
reverses. Equal calls still allow different worker and coordinator time.
The CSV also covers Random and every positive fixed budget. These
diagnostics leave Strong and the registered contrasts unchanged.

## Price of error and additional work

No policy was refitted. Each sensitivity changes one assumption at a time.

| Local scenario | A vs V | V vs F | A vs strong | V vs keep | V losses vs keep |
|---|---:|---:|---:|---:|---:|
| Planned N | +0.211% | +9.527% | −1.632% | +18.569% | 0 |
| Actual N/2 | +0.384% | +14.030% | −0.586% | +16.535% | 6 |
| Actual 2N | +0.116% | +5.436% | −2.194% | +19.585% | 0 |
| One check charged | +0.210% | +10.729% | −1.634% | +18.362% | 0 |
| Five checks charged | +0.204% | +14.337% | −1.643% | +17.545% | 0 |

All six losses at half volume occur when planning for 100 and serving 50,
up to 1.086% above keeping the baseline. At double volume the worst V/F
loss reaches 13.082%. Five checks add 6.87 ms to Local V at 100 and
6.77 ms at either larger N. F also pays at ten while V skips, explaining
why the relative V/F advantage grows. At 100 five checks turn 7/84
previously profitable decisions into losses against keep for each of
Random V and TPE V. Local V still saves 16.105% there. These charge
scenarios leave the same five-check quality evidence in place.

A uniform incremental fee on A above **0.137 ms per decision** erases
its mean edge over V (0.134 ms with five checks). If the fee applies
only when V exceeds four, the primary break-even is 1.112 ms per eligible
decision. A 0.2 ms unconditional fee would make A lose. Local V has
7.545 ms per decision against F and 12.421 ms against keep. The latter
falls to 5.530 ms when demand halves. These are limits on additional
time under equal scenario weights, not measurements of deployed overhead.

The [development manifest](../noisy/development/manifest.json) records
5.963 s through validation, including workers, research sweeps and setup.
The [post-review calculation](history.json) assigns this entire cost H
only to V. For a reference bill R and V bill T, the registered mean
percentage stays positive when H per use is below mean(1 - T/R) divided
by mean(1/R). For aggregate time the limit is mean(R - T). The table
uses unrounded margins and requires a strictly positive net gain.

| Reference | Percentage margin per use | Uses for positive mean % | Mean time saved | Uses for positive expected total savings | Balanced portfolio |
|---|---:|---:|---:|---:|---:|
| Keep | 12.421 ms | 481 | 1,421.488 ms | 5 | 8 |
| Available F | 7.545 ms | 791 | 341.322 ms | 18 | 20 |

Expected totals use an equal-probability mix of the four volumes. A balanced
portfolio has equal counts, so its size is a multiple of four. Both use
empirical means over blocks and starts. Individual outcomes vary. At 10,000
requests 12/84 paths recovered H against keep in one use. Block 11, seed 89
still saved 0.4984013 s after paying H. Likewise A/V saves 2.427 ms in
mean time despite its 0.137 ms percentage margin.

If F and V share history, their incremental acquisition cost difference
is zero. Minimal collection, fitting, dispatch of the new rule, deployment,
failure recovery and monetary prices were not measured.

## Accounting and scope of inference

At 1,000 requests the M9 ordinary 20-call work + coordinator means were
37.22 + 4.16 ms (Random), 37.50 + 4.53 (Local), 36.95 + 42.83 (TPE).
Grid cost 68.02 + 2.81 ms. At 55 ms the affordable calls and resulting
totals were 20 / 1,406.08 ms, 20 / 1,379.15 ms, 13.21 / 1,352.54 ms
and 25 / 1,534.54 ms respectively. The deadline slice knows completed
costs retrospectively. It cannot guarantee a live deadline. The [review
supplement](grid_time.csv) dated 2026-12-30 shows different Grid winners
at 55 ms and 36 calls in all 28 blocks, including IDs 22 and 32 in block 0.

At planned N in ascending order, Local V paid for 0, 84, 166 and 166
over-cap trials across the 84 paths, A for 0, 44, 126 and 126. F paid
for 28 at each N. Local 20 paid for 252, grid for 140 across 28 blocks.
There were zero execution errors and zero failed winner validations.
This gives no estimate of resilience to failures or hard memory limits.

The [independent calculation](verify.py) reconstructs first occurrences
and the ordinary tail from physical attempt indices, sums work and batch
clocks, adds the 18-call decision only at 20, ranks IDs and takes the
third of five validation latencies. It independently fits budgets and
thresholds and checks winners, choices, 528 cost rows, 570 contrasts
and the bootstrap. It checks the complete v1 key sets and reads the
primary result even if the comparison table is missing. It also checks
the history thresholds, 80 equal-call comparisons, 28 Grid deadline
choices and 15 launch summaries. M9 reconciliation matched 40 development and 560
evaluation control rows. See [reproduction](README.md#reproduce).

## Decision on further work

**A fails two gates** (size and strong comparison). It passes branch
coverage, positive leave-one-out means and no additional confirmation
failures. Do not spend a fresh series tuning this threshold on M9.
A different workload would first need substantial headroom after pricing
the available simple choices and evidence of informative stops across starts.

**V merits a limited transfer check if reusable history and varying demand
are real.** Keep the four-volume table as a candidate. First obtain a
representative volume distribution and a price for history and deployment.
Check how often short jobs occur, especially volumes where the policies
disagree. Freeze V and the skip policy with a single positive budget
before new independent inputs. Report launch rates and calls per launch,
vary starting pairs and time windows, measure actual decision and confirmation
overhead, and compare within method against F and keep as well as against
the strong cross-method choice. Include failed transfers and underused
capacity. Reassess sample size using independent workloads. Two training
blocks and 28 consecutive blocks on one host with three reused seeds cannot
establish portability. No fresh collection or API change is part of this pilot.
