# M15.5 · Where the search budget mattered

[Design fixed before the pilot](README.md) · [Paired estimates and tests](data/comparisons.csv)

**Keep ACO and GWO as candidates for higher-dimensional continuous search.**
At 120 calls ACO cleared the practical test against TPE in four of 16
conditions and GWO in two. Five of those six results were in 50 dimensions.
The two solvers can pass in the same condition. Both struggled against TPE
in rotated 5D. These results give no reason to change a default, add a
public optimizer or start the deferred SVM series.

## What passed at 120 calls

Each entry is the median paired reduction in error (%) against the named
control. Positive favors the row's solver. **Bold** means that the solver
reduced error by strictly over 10% often enough to pass the one-sided test
after Holm correction across the full family. The test uses 20 paired
instances per cell. A large median can coexist with inconsistent wins.

| Shape | Axes | d | ACO vs Random | ACO vs TPE | GWO vs Random | GWO vs TPE |
|---|---|---:|---:|---:|---:|---:|
| Smooth | Aligned | 5 | **95.6** | 61.2 | **87.8** | −55.1 |
| Smooth | Aligned | 10 | **85.3** | **50.1** | **68.4** | −9.3 |
| Smooth | Aligned | 20 | **71.9** | 29.8 | **54.5** | 10.7 |
| Smooth | Aligned | 50 | **56.5** | **26.5** | **60.2** | 25.3 |
| Smooth | Rotated | 5 | **82.3** | −24.0 | 54.6 | −174.8 |
| Smooth | Rotated | 10 | **72.7** | 26.1 | **69.3** | 28.9 |
| Smooth | Rotated | 20 | **68.8** | 30.4 | **68.6** | 33.5 |
| Smooth | Rotated | 50 | **57.3** | **34.5** | **65.1** | **40.3** |
| Rippled | Aligned | 5 | **77.1** | 38.2 | **65.2** | 26.6 |
| Rippled | Aligned | 10 | **62.3** | 30.3 | **50.6** | 13.5 |
| Rippled | Aligned | 20 | **55.5** | 29.5 | **44.0** | 7.3 |
| Rippled | Aligned | 50 | **46.5** | **19.2** | **45.4** | 25.5 |
| Rippled | Rotated | 5 | **51.9** | −20.4 | **52.7** | −42.9 |
| Rippled | Rotated | 10 | **39.7** | 0.4 | **50.1** | 21.7 |
| Rippled | Rotated | 20 | **42.8** | 9.7 | **44.6** | 14.3 |
| Rippled | Rotated | 50 | **41.4** | 14.9 | **50.4** | **27.3** |

Against Random the counts were 16/16 and 15/16. On smooth rotated 50D,
GWO beat the 10% threshold against TPE in 20/20 pairs (adjusted p = 0.000061),
ACO in 18/20 (0.00745). This does not test the solvers against each other.
Rotation hurt ACO's comparison to TPE in both 5D cases. At 50D its
effect depended on the shape. A rotation changes the interaction pattern
and the location of boundaries relative to the principal axes.

## Budget and other methods

Counts below require median reductions above 10% against **both** controls
separately. They are descriptive and include all 16 conditions per column.

| Method | 20 | 60 | 120 | 240 |
|---|---:|---:|---:|---:|
| ACO | 0 | 1 | 12 | 14 |
| GWO | 0 | 10 | 11 | 11 |
| PSO | 0 | 0 | 0 | 0 |
| IWPSO | 0 | 0 | 0 | 0 |
| GA | 0 | 0 | 0 | 0 |
| Local | 2 | 1 | 2 | 3 |

The first observed crossing for ACO was at 60 calls in smooth aligned
10D, with 11 more at 120 and two more at 240. GWO crossed at 60 in ten
conditions. On aligned rippled 20D it crossed at 60 and 240 but missed
at 120. On aligned rippled 10D it crossed only at 120. GWO changes its
schedule with budget. There is no single break-even budget.

The PSO variants and GA used defaults. At 120 calls they had 364 (PSO),
11 (IWPSO) and 4 (GA) duplicate calls out of 38,400 each. All were charged.
The results describe these configurations only.

## Reusing an archive or switching methods

The entries count conditions with over 10% median reduction vs cold ACO.
All transfer runs used 120 target calls, including the transferred point.

| Source | Archive already available, vs 120 | Source also paid, vs 240 |
|---|---:|---:|
| Nearby optimum | 14/16 | 7/16 |
| Reflected optimum | 1/16 | 0/16 |

All seven favorable comparisons with a paid nearby source were smooth.
On rotated smooth 50D, reuse saved 27.2% in error at equal target budget,
but lost 18.7% against spending all 240 calls on target. A prior optimum's
distance is generally unknown in real applications. Test reuse when a
relevant archive already exists. These data do not justify buying one.

The 60 ACO + 60 Local hybrid crossed the same descriptive threshold
against Local in 16/16 conditions and against ACO in 7/16. In all four
50D conditions it lost to ACO on median error. Sixty local calls test
only 30 axes there. No general hybrid advantage follows.

## Scope and audit

The two pilot blocks took 1.11 and 4.96 seconds, projecting 397 seconds
with reserve. The 320 study blocks took 183 seconds on eight workers.
Each block cost 2,720 evaluations (seven full streams, four GWO horizons,
one hybrid and four source/transfer searches). That is 870,400 study calls
and 11,840 recorded endpoints, including shared prefixes. Pilot and replay
are excluded from those totals. Timings are for the harness as a whole.

The CSV gives wins, exact ties, losses, useful counts, median reductions
and marginal intervals (6th and 15th ordered percentages, about 95.86%
coverage for a continuous median). Only primary rows have p-values. With
20 pairs, failure to pass leaves substantial uncertainty. Counts across
correlated conditions are descriptive. A negative percentage can be
large when the control reaches very small error. The functions have known
optima, exact observations and a fixed box. No conclusions about noisy
validation, categorical spaces, generalization or time to train follow.
