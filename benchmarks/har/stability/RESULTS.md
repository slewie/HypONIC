# HAR robustness · why the validation gain shrank

Follow-up: [four validation strategies and a fallback decision](../validation/RESULTS.md).

[Protocol](README.md) · [Original pilot](../RESULTS.md) · [Splits](splits.csv) · [Methods](methods.csv) · [Participants](participants.csv) · [Scalar diagnostic](shrinkage.csv)

**Keep the stop decision.** The original sweep by the fixed center was
unusual. The lack of a reliable benefit from expanding the model was
reproducible. Neither ACO nor GWO passed all quality requirements in any
of the 28 new designs, even before considering runtime.

Each of 14 new transfer panels contains six of the 21 training participants.
Each person appears in four panels. For each panel we ran two inner
assignments on the other 15 people. The original panel and its alternate
assignment are reported separately. Data, starts and people are reused.
Counts describe sensitivity to splits. They cannot establish population
frequencies or significant differences between algorithms.

## How often did tuning help?

The 75 choices per design are 72 black-box searches, one grid optimum and
two gradient runs. The reference is the fixed common penalty 0.01 (center).
There are 2,100 comparisons across the new designs. 2,050 improved on center
in validation. Of those, **711 kept the gain and 1,339 lost to center**
on transfer. The other 50 tied in both evaluations (tolerance 1e-12).
These are repeated choices, including repeated controls, not distinct models.

| Check | Inner A | Inner B |
|---|---:|---:|
| Validation wins out of 75, median across panels | 74.5 | 74.5 |
| Transfer wins out of 75, median across panels | 18.5 | 19.5 |
| Transfer wins, range across panels | 0–67 | 0–70 |
| Positive average transfer gain across choices | 3/14 | 4/14 |
| ACO hits both TPE thresholds on at least 4/6 starts | 2/14 | 0/14 |
| GWO hits both TPE thresholds on at least 4/6 starts | 10/14 | 0/14 |

Only two of 28 designs reproduced zero transfer wins. On the original
panel, changing the inner assignment took the count from zero to two.
The original 75/75 validation wins and all 76 original transfer checks
replayed. The official test partition remained closed.

## Where the improvement disappears

All figures below are **raw squared losses** or differences in those units.
Positive gain means lower loss than center. Average the same 75 choices
within each design, average its two assignments, then average the 14
panels. This weights methods with six starts more heavily than single
controls. See methods.csv for each solver separately. The last column
shows the range of panel gains after averaging the two assignments.

| Evaluation of the frozen choices | Center | Tuned | Gain | Panel range |
|---|---:|---:|---:|---:|
| Original validation, equal fold means | 0.30084 | 0.28920 | +0.01164 | +0.00474 to +0.02427 |
| Same predictions, equal people | 0.30205 | 0.28984 | +0.01221 | +0.00456 to +0.02574 |
| Same three models on six outer people | 0.30214 | 0.29998 | +0.00216 | −0.01412 to +0.02381 |
| Same outer people, fit on 15 with each old basis | 0.28000 | 0.28357 | −0.00356 | −0.01852 to +0.01502 |
| Same outer people, full refit including new basis | 0.27680 | 0.28110 | −0.00429 | −0.02041 to +0.01839 |

* **Weighting.** Giving each person equal weight slightly increased the
  mean validation gain. The change in aggregation cannot explain the reversal.
* **Selection and people.** Most of the gain disappeared when the very
  same ten-person fits were scored on new people. Even reassigning the
  same 15 people to other folds and scoring the frozen choices brought
  the mean CV gain down from 0.01164 to 0.00264 (panel range −0.00142
  to +0.00567). Each alternative fit still excludes the evaluated person.
  This measures dependence on the validation assignment. It cannot
  separate all selection effects from changes in the trained models.
* **Training size.** At fixed preprocessing the 15-person refit improved
  absolute loss for both sides on average. Center improved by 0.02214,
  the selected configurations by 0.01641. This flipped the sign of the
  remaining relative advantage. Re-estimating the scaler and PCs accounted
  for a further drop of about 0.00073 along this path. These are matched
  contrasts whose magnitudes can depend on the sequence of changes.
* **Control without search.** The preset scalar penalty 1 gained 0.00992
  against center on equal-person validation and 0.00927 on new people
  using the same ten-person fits. The gain fell to −0.00236 after the
  fixed-basis refit and −0.00330 after the full refit. This reversal can
  occur even without selecting among many hyperparameters.

For Random in 50 dimensions, selecting the first minimum after 10, 30,
60 and 120 calls increased mean CV gain from 0.00216 to 0.00436, 0.00525
and 0.00661. Transfer gain moved from −0.00513 to −0.00700, −0.00837
and −0.00854. This nested comparison uses identical proposal prefixes.
The 10D transfer changes were smaller and nonmonotone.

## Participant influence

The original panel had an average gain of +0.02091 on participant-weighted
validation and −0.01203 already on the six outer people with the same
ten-person fits. The final refit brought it to −0.02094. The aggregate
hides very different responses to regularization.

After averaging the two inner assignments, the four panels with positive
mean transfer gain were exactly those containing participant 14 (panels
0, 1, 12 and 13). Only five of the 21 people had positive average gains
across their transfer appearances. Changing just the inner assignment
flipped the sign in three of 14 panels.

**Post hoc influence check.** Participant 14 was identified after seeing
the data. In the original participant-weighted validation, that person's
gain averaged 0.22608 across the choices and contributed 0.01507 of
the 0.02091 mean (about 72%). In the eight new transfer evaluations
containing this person, the average gain was +0.00659. Averaging the
other five people alone, keeping every fitted model unchanged, gave
−0.00415. This is a sensitivity calculation. All reported decisions
retain all participants. There is no evidence here of a bad record or
a reason to exclude anyone.

To inspect the mechanism we compared the same two fixed penalties on
every panel. Let u and v be the class scores relative to training class
means at penalties 0.01 and 1, and t the centered target. The exact
loss improvement is the drop in squared score magnitude
`||u||² − ||v||²` minus the lost target alignment `2(u−v)·t`.
On participant 14 the two terms averaged 0.3069 and 0.1509, a net gain
of 0.1560. For the other twenty people they averaged 0.1529 and 0.1641,
a net loss of 0.0113. Shrinking large scores helped the former much
more. This explains the arithmetic for this scalar control. It does
not identify the physical cause or show that every tuned model works
through the same mechanism.

## Does 50D help?

Each entry below starts with the paired median over six starts within
each design. Divide improvements by that design's center transfer loss.
The table reports the median and range of those 28 values, in percent.

| 50D candidate | Against TPE 50D | Against own 10D | Against selected grid |
|---|---:|---:|---:|
| ACO | +0.16 [−3.69, +3.25] | −2.32 [−12.35, +1.59] | −2.68 [−8.63, +1.70] |
| GWO | +2.37 [−2.26, +6.87] | −0.56 [−5.11, +2.60] | −0.86 [−6.28, +5.27] |

GWO beat TPE on the median in 25/28 designs, but cleared +1% against
its own 10D variant in just 8/28, ACO in 1/28. GWO's 4/6 joint threshold
was particularly sensitive to the inner assignment. Every design had
40–46 active axes and the largest top-five sensitivity share was 72.4%.
The quality-only screen includes the predeclared accuracy guard. If
balanced accuracy alone were the goal, the rankings could differ.
605/2,100 choices improved it on transfer. No ranking is used to
change the prespecified primary metric.

**Next decision.** Avoid scaling this search on the strength of the
relative TPE comparison. If pursuing HAR, first test a rule for retaining
a simple reference when gains depend on particular people or folds.
Compare repeated group validation and fits closer to the final training
size using fresh outer data. Treat such a rule as exploratory on these
same 21 participants.
