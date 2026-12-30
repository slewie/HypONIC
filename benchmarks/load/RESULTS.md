# Should HypONIC refuse a proposed change?

[Protocol fixed at 441db89](README.md) · [Frozen choices](data/choices.json.gz) · [Transfer errors](data/transfer.json)

**Recommendation: keep the HAR rule out of HypONIC's API and defaults.**
All four screening conditions failed on this independent task. The rule
made fewer harmful decisions, but rejected a large improvement and raised
average forecast error even with free search and free switching.

## Outcome

We simulated a year of day-ahead demand forecasts for 115 held-out
electricity clients. Each of 17 portfolios used 15 separate development
clients to select its historical setting and make four decisions 91 days
apart. All 370 clients had one role throughout. Keep retained the historical
hyperparameters while refitting coefficients on the same schedule.
The 19-setting grid removed optimizer randomness from the comparison.

Gains are percentage reductions in annual absolute forecast error relative
to Keep, averaged equally over portfolios. Net includes the protocol's
illustrative search and switch charges. Harm and useful count blocks with
more than 1% deterioration or improvement against Keep, including all 68
decisions in the denominator. The seasonal reference always averages the
last four matching weekdays, outside the decision comparison.

| Policy | Gross | Net | Double costs | Switches | Harm | Useful | Portfolios improved before costs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Grouped | +0.543% | +0.412% | +0.281% | 54 | 18 | 17 | 5/17 |
| Repeated | +0.533% | +0.198% | −0.136% | 57 | 21 | 14 | 5/17 |
| Margin | +0.515% | +0.207% | −0.102% | 40 | 19 | 14 | 4/17 |
| Conservative | −1.467% | −1.760% | −2.053% | 31 | 16 | 13 | 3/17 |
| Seasonal reference | −3.906% | — | — | — | 51 | 8 | 6/17 |

Conservative fell short of the +0.5% net floor and all three search
controls. Harm fell by 23.8% versus Repeated, short of the 25% criterion.
Removing any one portfolio still left mean net gains negative. Doubling
costs also failed the robustness check. No nonnegative search price would
make Conservative break even here.

| Policy | Median gross | Total absolute deviation (kWh) | Pooled gain | Net after omitting one portfolio | Break-even search charge |
|---|---:|---:|---:|---:|---:|
| Keep | 0 | 100,370,527 | 0 | 0 | — |
| Grouped | −0.737% | 103,065,366 | −2.685% | −1.620 to +0.954% | 0.462% |
| Repeated | −1.070% | 103,428,982 | −3.047% | −1.835 to +0.800% | 0.090% |
| Margin | −1.108% | 103,425,626 | −3.044% | −1.826 to +0.803% | 0.091% |
| Conservative | −1.886% | 106,436,962 | −6.044% | −2.737 to −1.286% | none |
| Seasonal reference | −7.651% | 107,638,364 | −7.241% | — | — |

Pooled gain weights portfolios by Keep error. Portfolio 0 alone accounted
for 51.5% of that error. Every policy increased total absolute deviation.
The positive mean results for the three controls were sensitive to a
single portfolio. Keep is a credible baseline on this task.

Break-even is the maximum price for 57 candidate-fold scores, as a
percentage of the corresponding block's Keep error, with the switch
charge fixed at 0.10%. A repeated search pays five such units.
The nominal unit price is 0.05%. The charge applies even if the setting
is retained. These scenarios do not estimate a customer's monetary
savings. Absolute deviation is a forecast error, not energy consumed.

| Gross gain vs Keep, equal portfolio weights within each block | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Grouped | +0.84% | −1.20% | −3.76% | +0.96% |
| Repeated | −0.45% | −1.70% | −3.07% | +1.74% |
| Margin | −0.38% | −1.71% | −3.10% | +1.75% |
| Conservative | −0.72% | −5.62% | −2.35% | +1.74% |

The annual calculation sums errors within each portfolio before taking
ratios. The four block percentages have different denominators.

## Why fewer mistakes cost more

Conservative rejected 25 distinct alternatives proposed by Repeated.
Against its own retained setting in each block, five rejections avoided
a deterioration above 1%, two missed an improvement above 1%, and 18
were within that band. The rejected alternatives together would have
reduced absolute forecast error by 3,007,980 kWh. This comparison uses
the actual fallback, which can differ from Keep after earlier changes.

The largest missed gain was in portfolio 5 (zero based), second block.
The uncorrected seasonal forecast reduced mean validation error by
7.23% versus the current ridge setting and won four of five repeats.
Only seven development clients improved. The ten-client requirement
vetoed the switch. On the next 91 days the seasonal forecast improved
all seven held-out clients, lowering absolute deviation from 4,343,609
to 1,408,585 kWh. That one refusal accounts for 2,935,024 kWh of the
net shortfall against Repeated.

This checks a limitation of counting votes. Each client has one vote
regardless of the magnitude of the gain or loss. The objective prices
the magnitude. A setting that helps a few large loads can be valuable
even if several small loads see slight deteriorations. The particular
outcome on new clients was unknown at selection time.

As a post hoc sensitivity check, excluding that entire portfolio leaves
gross mean gains of −1.44% for Conservative, −1.49% for Grouped, −1.50%
for Repeated and −1.52% for Margin. The relative ranking depends on the
case. The case against replacing Keep survives its removal.

## Scope and audit

This is one public dataset with a simulated incumbent, common calendar
and repeated decisions. The effect sizes are descriptive. A different
owner might prioritize the fraction of clients helped over total
absolute error. Discuss that trade-off and the cost of large mistakes
with an owner before testing a different rule on new data. Do not fit
the thresholds to this replay.

Grouped used 3,876 live candidate-fold scores. Each repeated policy
would use 19,380. The replay shared these scores and used another 4,845
for historical initialization. Across 68 transfers it evaluated 208
distinct block/portfolio/setting combinations including the reference.
Reading the data took 13.97 s, selection 10.24 s, and choice checks and
transfer 1.17 s on this machine, excluding serialization and independent
verification. These are shared replay times.

A second implementation recomputed all 121,125 client validation errors
using explicit training rows and predicted directly in kWh. It checked
all initial and live choices, and every held-out client error, with the
same calendar, client split, source reader and grid. The frozen JSON
SHA-256 was `0c0a38eb9a6fa76ecd2cce832bf028bc8cb1766d402f054ba57bc5d999b89c1f`.
