# HAR pilot · stop at the first dataset

Follow-up: [Sensitivity to participant splits](stability/RESULTS.md).

[Protocol](README.md) · [All methods, paired gains and per-person losses](data/measurements.md)

Neither solver cleared the predeclared requirement to improve on its
own 10-parameter model. Keep the second dataset and confirmatory series
on hold. The official HAR test partition remains unused.

## Where the apparent advantage came from

Gains below are differences in transfer loss divided by the fixed center
loss, expressed as percentages. Each comparison uses matched starts.
The six starts share the same development split and the same six transfer
participants. They measure search variation on this split.

| Check | ACO | GWO | Requirement |
|---|---:|---:|---|
| Median 50D gain vs TPE | +2.620% | +4.877% | Report |
| Median increase in gain from 10D to 50D | +3.707 pp | +2.550 pp | Report |
| Both thresholds in the same pair | 4/6 | 4/6 | At least 4/6 |
| Median 50D gain vs own 10D | **−0.557%** | **−0.520%** | At least +1% |
| Median 50D gain vs tuned single penalty | +2.146% | +5.026% | At least +1% |
| Balanced accuracy vs tuned single penalty | +0.326 pp | +0.375 pp | At least −0.5 pp |
| Slower and worse in loss than 50D L-BFGS-B | No | No | No |

At 50 parameters TPE itself lost 3.885% of center loss relative to
its 10D version (median paired change). Both candidates also got worse
on this measure, just by less. GWO's separate medians look almost equal
(0.250958 at 10 and 0.250857 at 50). Within pairs GWO lost in four
of six starts. The median of differences answers the paired question.

Sensitivity was adequate under the planned heuristic. Of 50 coordinates,
44 moved validation loss by at least 0.01% of center loss. The five
largest changes accounted for 57.46%. This diagnostic does not establish
the intrinsic dimension or the stability of individual principal components.

## The simple alternative mattered more

All 75 validation-selected configurations beat the fixed center in
cross-validation and all 75 lost to it on transfer in the primary metric.
Center uses a common penalty of 0.01. Its transfer loss was **0.238506**.
The nine-point grid chose 1.0, with transfer loss 0.262844. The center
also beat the median 50D ACO, GWO and TPE losses on each of the six people.
The split changes both the people and the amount of training data.

The validation folds disagreed about the strength of the grid optimum's
advantage. Compared with center, the grid choice increased loss by 0.0061
on group A and reduced it by 0.0580 on B and 0.0185 on C. This single
split cannot distinguish selection noise, different participants and
changes in the fitted PCA basis. It gives no universal penalty recommendation.

The ranking depends on the metric. The 50D gradient method reached the
best validation loss (0.288102) and 92.170% balanced accuracy on transfer,
above the center's 91.393%, while losing on transfer squared error
(0.262296). Squared error was selected in advance. The higher accuracy
does not change the decision.

## Cost and reproducibility

5,306 rows from 15 people for search, 2,046 from six others for transfer.
72 complete searches with bitwise identical starts within each dimension
and pair. No duplicate points within any black-box run. Validation cost
was 8,640 black-box calls + 204 probes + 9 grid points + 55 and 120 joint
gradient calls. The 10D gradient run converged, the 50D run hit its cap.
All 76 frozen choices were checked. Each solve reused common preprocessing.
The archived elapsed time is measured just before writing the last JSON
file (38.65 s, 38.66 s including that write). This is one CPU observation.
Solver times exclude shared setup and are not estimates of application payback.

The design was committed at 5477a77 and measured with e4cb2bd on Windows
with Python 3.13.13, NumPy 2.5.5, Optuna 5.1.0 and SciPy 1.18.1.
The subsequent explicit use of math.fsum avoids version-specific summation
differences. It reproduced every archived fold mean exactly.
The runner reads only the training files from the original UCI zip.
The [selection](data/selection.json) binds the ordered [trial log](data/traces.json.gz)
by SHA-256. The [transfer results](data/transfer.json) reference the
[frozen selection digest](data/selection.sha256). The report reconstructs
selection, subject means and gates from the logs. It does not retrain
models or recompute recall from predictions.

Use the test dependencies from the repository root. The first two commands
are offline. The last two repeat the pilot from the [original zip](README.md#data-boundary)
in a new directory. Elapsed times and floating point trajectories can vary.

```sh
python -m benchmarks.har.report
python -m pytest -q tests/test_har.py
python -m benchmarks.har.pilot /path/to/uci.zip scratch/har
python -m benchmarks.har.report scratch/har
```
