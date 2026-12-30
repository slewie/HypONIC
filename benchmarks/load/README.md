# Day-ahead load forecasting · prospective decision protocol

[Results and recommendation](RESULTS.md)

Test the [HAR refusal rule](../har/validation/README.md) unchanged on
a different domain, forecast horizon, loss and set of groups. This is
a public-data replay. The incumbent and deployment costs are simulated.
No owner-supplied production case, API change or optimizer ranking.

## Source and split

A. Trindade (2015), [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original ZIP](https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip),
SHA-256 `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1`.
Sum four consecutive quarter-hour kW readings divided by four for hourly
kWh. Treat timestamps as interval ends. Keep the 96-reading local days,
including UCI's clock adjustments and zero readings. Use no external inputs.

Shuffle the 370 columns in file order with NumPy default_rng(32101).
Use array_split into 17 disjoint portfolios. In each, the first 15 clients
are development, the other 6 or 7 are transfer only. Keep all clients.
Block 0 starts on 2014-01-01. Blocks are 91 days each. Evaluate blocks
0 to 3 (364 days). For decision t, fit validation models on block t−2
and score on t−1 with disjoint client folds. Fit the deployed model
on all 15 development clients on t−1, then forecast t on transfer
clients. The initial setting is the repeated CV winner at t = −2,
using blocks −4 and −3, before the first live validation fit.
Every method, including Keep, gets the same scheduled model refits.
Carry each method's selected setting forward. Never tune on transfer
scores. Freeze and hash all 68 decisions per policy before scoring.

## Forecast and selection

Predict all 24 hours at midnight using only completed days, including
the target client's own past consumption. Base forecast is the mean
of the last four same weekdays at this hour. Fit a shared linear
correction by ridge on the residual. Divide each example and response
by the client's trailing 28-day hourly mean floored at 1 kWh. Include
a normalized intercept and same-hour lag values. Penalize all
coefficients with lambda times squared norm added to **mean** squared
error. Undo scaling, floor predictions at zero. No future-derived scaling.

Use the same exhaustive grid everywhere to isolate acceptance from search.
Try the uncorrected base first, then lag sets (7,14,21,28), (1,7,14,21,28),
(1,2,7,14,21,28) in days, each with lambda 0.0001, 0.001, 0.01, 0.1, 1, 10.
First minimum wins. Minimize mean absolute hourly error in kWh across
clients and hours. Use the HAR inner design with seed [32102, portfolio,
t+2, repeat] for zero-based indices, redrawing duplicate five-client folds
within a decision. Score all clients out of fold once per repeat.

- **Keep** retains the historical setting without search.
- **Grouped** takes the first three-fold winner.
- **Repeated** takes the winner over all five three-fold partitions.
- **Margin** changes to that winner only for at least 1% mean CV gain.
- **Conservative** applies the original HAR function to that winner
  versus its own current setting. Require at least 1% mean gain,
  strictly lower error for at least 10 of 15 clients on average across
  repeats and improvement in at least 4 of 5 repeats.

## Costs and decision

Primary unit is a portfolio. Sum absolute hourly deviations over all its
transfer clients and four blocks. Report mean portfolio percentage savings
relative to Keep, plus pooled kWh, median, per-block direction and
leave-one-portfolio-out range. Also count block losses more than 1%
above/below Keep. For rejected Repeated proposals compare against
Conservative's actual fallback in that block. Report switches, fold
scores and measured runtime. Sharing traces saves replay time only.

Price one switch at 0.10% and a 57-score Grouped search at 0.05% of
one block's Keep error, five times that search charge for the 285-score
policies. These illustrative overheads are in equivalent loss units,
not observed money or electricity. Apply ex post, never in selection.
Report free, nominal and double overhead, and break-even search cost.
Keep pays neither charge. Exclude common historical setup and refits.
A nonpositive Keep denominator stops the comparison.

Consider an opt-in prototype only if Conservative has at least 0.5%
mean **net** gain over Keep at nominal prices, beats Grouped, Repeated
and Margin on mean net gain, cuts harmful blocks by at least 25% versus
Repeated (requiring some harm under Repeated), and stays positive after
dropping any one portfolio and at double overhead. Otherwise keep it
experimental. The screen is a project decision heuristic. Shared weather,
calendar and repeated decisions limit independence. No threshold tuning
or significance claims. Report the uncorrected seasonal forecast separately
as a sensitivity check on the incumbent.

## Reproduce from the repository root

Use the project's test extras. The archived run used Python 3.13.13,
NumPy 2.5.5, pandas 3.1.2 and threadpoolctl 3.8.0. The first command
recalculates the comparison using just the committed artifacts.
For the other commands, download the original ZIP linked above as
`uci321.zip` and leave it compressed. Write to a fresh directory.

```sh
python -m benchmarks.load.report
python -m benchmarks.load.verify uci321.zip
python -m benchmarks.load.replay uci321.zip tasks/build/load/new
python -m benchmarks.load.report tasks/build/load/new
python -m benchmarks.load.verify uci321.zip tasks/build/load/new
python -m pytest -q tests/test_load_replay.py tests/test_har_validation.py
```

`choices.json.gz` stores out-of-fold mean absolute errors in repeat,
development client and grid order, plus decisions. `transfer.json`
binds the uncompressed choices by digest and stores held-out errors
in transfer client and listed setting order. All indices start at zero.
The [verification script](verify.py) reconstructs scores using another
implementation of the features, fitting and policy logic. Numerical
agreement is checked with absolute and relative tolerances of 1e-8.
Raw source data are excluded from the repository.
