# Search benchmark

The checked-in measurements use commit `98a720a` with serial objective calls.
Rerunning on a different revision also measures changes in coordinator overhead.

From the repository root with CPython 3.13.13 in a fresh environment, install
the [reference versions](requirements.txt) with
`python -m pip install . -r benchmarks/requirements.txt`.
Run **`python -m benchmarks.compare`** to replace [runs.csv](runs.csv) and
[results.md](results.md). To rebuild just the tables from the saved measurements,
use `python -m benchmarks.report`. No downloads of datasets or credentials are needed.

See [Offline routing on RouterBench](routerbench/README.md) for a separate
experiment on model selection under cost and accuracy constraints.
The [llama.cpp experiment](llama_cpp/README.md) measures local inference settings
under memory limits and checks the cost of search on a second workload.

The [finite search comparison](discrete/README.md) uses shared starting points,
charges repeated proposals, and measures the effect of duplicate repair and
categorical operators on routing and local inference.

The [GPU experiments](gpu/README.md) separate tuning Triton kernels from
running a population search on the GPU. Both reports rebuild offline.

The [noisy selection experiment](noisy/README.md) prices the last two
evaluations in CPU retrieval and checks frozen decisions on fresh inputs.

## Protocol

* Each method starts from its own seeded generator. Seeds pair runs, not initial points.
  Both libraries search the unit cube. Random uses independent uniform draws.
  IWPSO uses a population of ten. Optuna TPE uses ten startup trials and its
  default independent sampler settings. Batch 1 gives immediate feedback.
  Batch 10 delays all feedback until the ten candidates have been scored.
  Compare IWPSO with batch TPE and Random with sequential TPE. Random needs no feedback.
* Sphere and Rastrigin use five coordinates mapped linearly to [-5.12, 5.12].
  Both minima are zero. Seeds 0–19 each produce one 200-call trajectory.
  Values at 20 and 60 are prefixes of that same trajectory.
* Load the bundled scikit-learn diabetes dataset with `scaled=False` and split
  the raw rows 80/20 (seed 42). The tree uses raw features throughout.
  Minimize unweighted mean validation RMSE over three shared shuffled folds
  (KFold seed 42). DecisionTreeRegressor has random_state=42. Map x0 to depth
  min(12, 1 + floor(12 x0)) and x1 to leaf fraction 0.01 + 0.24 x1.
  Use seeds 0–4 with 20 calls each. Evaluate the deterministic default tree once.
  Refit the first best configuration on all training rows and score the test set
  once per run. Fits include this refit. Repeated seeds share the data split.
* One worker. Limit NumExpr, OpenMP and BLAS to one thread during the run.
  Search time runs from optimizer setup through each checkpoint's objective return, excluding final bookkeeping,
  data preparation and refit. Refit and test time are recorded separately.
  Timings depend on the machine. Each attempted evaluation counts, including
  initialization, duplicates and failed objectives. Unique counts use exact
  decoded parameters. Distinct leaf fractions may induce identical trees.
  Timeouts, invalid values and arithmetic failures count as failed evaluations.
  They cannot win. Random ignores feedback and continues drawing after a failed
  first trial. The CSV records each exception type in `reasons`.
* Each invocation flushes observations to a separate `runs-*.partial.csv`.
  Check `status`, `failure`, completed calls and attempted fits if the run stops.
  Invalid initialization, incomplete budgets and failed refits prevent replacing
  the last complete report. Unexpected search errors interrupt the suite after
  recording the failure. Only a complete, validated run replaces `runs.csv`.
  The report checks all 501 expected observations, including paired seeds,
  method, batch size, checkpoint, status, loss and cost fields.
* Quartiles describe variation between search seeds, including for paired
  differences. They do not measure uncertainty across datasets. These small
  fixed-budget experiments cannot establish a general ranking.
