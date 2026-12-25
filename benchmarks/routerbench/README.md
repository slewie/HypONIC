# Offline routing on RouterBench

[Results and intervals](results.md) · [Per-seed results](runs.csv) · [Reproduction](#reproduction)

## Findings on 4,887 held-out questions

**A length rule cleared the observed accuracy floor by four answers.** It
sent prompts of at least 1,379 characters (the training 95th percentile)
to GPT-3.5 and the rest to GPT-4. Switching 266 requests saved an estimated
11.08% of the historical bill. It got 4,035 answers right against 4,079
for GPT-4. Accuracy fell from 83.47% to 82.57%. The paired 95% interval
for the loss was 0.56–1.25 percentage points, crossing the allowed one
point. This sample supports a saving, with insufficient precision to
guarantee the quality target on new traffic.

MMLU accounted for 239 of those switches and 91.7% of the savings. The
rule switched no ARC questions. A random mixture at the same expected
test spend interpolates to 81.09% accuracy. This is a diagnostic comparison.
The separately tuned coin policy passed in seven of ten runs.

**The search objective improved on validation while test feasibility
fell.** After 20 proposals IWPSO cleared the floor in eight of ten runs
and batched TPE in seven. IWPSO averaged 0.22 points more accuracy and
cost about $0.020 more per 1,000 questions. At 200 proposals the counts
fell to three and one respectively. IWPSO visited 93.3 distinct settings
on average, batched TPE 156.8 and Random 200. The exact validation winner
among all 688 ridge policies also missed the test floor at 82.12%.
At 20, 60 and 200 proposals batched TPE found cheaper qualifying validation
solutions than IWPSO in 7, 8 and 8 of the ten runs, respectively. IWPSO
retained a larger average margin above the validation floor and spent more
on test. The pass counts alone cannot rank the search algorithms.

The primary intervals hold the ten observed runs fixed. When we also
resample runs, the accuracy difference between IWPSO and batched TPE spans
zero at all three checkpoints. The results do not establish an accuracy
advantage across new searches.

The 75% price cap selects a second policy from each method's existing
proposals. All searches received feedback for the quality floor only.
The length rule selected for this cap spent 75.64% and missed.
At 200 calls, batched TPE reached 78.19% accuracy at 72.68% of GPT-4 cost
and IWPSO reached 77.75% at 71.35%. Both met the cap in all ten runs.
These historical estimates omit the cost of serving the router itself.
Results are specific to two model versions, three task families and one
grouped split.

## Reproduction

Run these commands from the repository root. The [small example](../../examples/routerbench.py)
uses synthetic questions and arbitrary cost units. Once installed it runs
offline without Optuna, Matplotlib, model keys or a dataset download.

```sh
python -m pip install ".[sklearn]"
python -m examples.routerbench
```

For the full replay, use a fresh CPython 3.13.13 environment and the
[reference versions](requirements.txt). Save the [pinned 0-shot file](https://huggingface.co/datasets/withmartian/routerbench/resolve/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl)
(about 100 MB) at `build/routerbench/routerbench_0shot.pkl`, creating the
directory if needed. The four modules run locally. Repeating them replaces
generated files under `build/routerbench/`. Copy any earlier runs you want
to keep before starting.

```sh
python -m pip install . -r benchmarks/routerbench/requirements.txt
python -m benchmarks.routerbench.data
python -m benchmarks.routerbench.compare
python -m benchmarks.routerbench.replay
python -m benchmarks.routerbench.report
```

1. Check the generated manifest against [manifest.json](manifest.json).
   Preparation rejects a different source checksum. A revised dataset or a
   different pickle layout needs a separate review of the converter.
   When checking the JSON lines independently, iterate over the file or
   split on LF. Two U+0085 characters occur inside prompts and Python's
   `str.splitlines()` would split those records.
2. Compare the 268 validation choices with [selections.csv](selections.csv)
   before evaluating the test set. Preserve the journal and frozen selections
   together. An independent run without the test files reproduced all 9,902
   validation proposals and scores.
3. Replay saves decisions to `choices.npz` before the report reads the test
   labels. Keep the matching `replay.json` alongside the archive. Compare
   [runs.csv](runs.csv) by column, excluding `search_s` and
   `route_us`. A clean replay reproduced every choice, hit count, cost and
   pass flag. Timings vary with hardware and load. Numerical libraries can
   affect threshold decisions, and plot rendering can vary by environment.

## Protocol fixed before scoring the holdout

Can a router cut the historical bill per question while staying within one
percentage point of always choosing GPT-4? Can a search method find a useful
router with fewer validation calls than an exhaustive sweep?

Use [Martian's 0-shot file](https://huggingface.co/datasets/withmartian/routerbench/tree/784021482c3f320c6619ed4b3bb3b41a21424fcb).
Take ARC-Challenge, HellaSwag and all MMLU subjects as three multiple-choice
families with binary correctness. Pool questions with equal weight. Report
family results separately. The fixed panel in column order is
`gpt-3.5-turbo-1106` and `gpt-4-1106-preview`. A choice buys exactly one
recorded response. Interpret `|total_cost` as historical dollars per response
following the [paper](https://arxiv.org/abs/2403.12031). Round each price to
integer nanodollars. No inference API is called.

Keep complete rows for both endpoints. Split by a deterministic hash of
normalized question stems (60% train, 20% validation, 20% test in expectation).
Keep related stems together across tasks. Fit transformations and a ridge
regression of the difference in correctness (GPT-4 minus GPT-3.5) on train.
At routing time use only the prompt. Exclude task names, identifiers,
responses, scores, measured prices and oracle fields.

### Two decisions per checkpoint

1. **Quality floor, primary.** Minimize cost subject to at least as many hits
   as GPT-4 minus floor(N/100). Break cost ties by more hits. If unreachable,
   report the most hits, then lowest cost, and mark the miss.
2. **Price cap, secondary.** Among the same proposals maximize hits subject
   to at most 75% of the GPT-4 bill. Break ties by lower cost. If unreachable,
   report lowest cost, then most hits, and mark the miss.

Complete ties keep the first proposal. Compute both limits relative to the
reference on each split. Validation alone selects both configurations.
Report held-out misses without replacing a selected configuration. Compare
against both fixed endpoints and the cheapest qualifying fixed endpoint.
Report cost at the quality floor separately from quality at the price cap.
The primary comparison across search seeds treats the seed as a uniform
draw. Show individual pass counts and spread alongside the means.

### Policies and budgets

- Always pick each endpoint. Also sweep a seeded coin flip at probabilities
  0 through 1 in steps of 0.01 and character length in both directions at
  the 101 training percentiles, including constant endpoints. These reference
  sweeps use their own stated budgets. The diagnostic oracle maximizes hits
  per question, breaking ties by lower cost. It has access to both outcomes
  and is excluded from selection and rankings.
- Learned policies use word TF-IDF (unigrams and bigrams, minimum document
  frequency 2) and standardized log character length. Vocabulary limits are
  256, 1024, 4096 and 16384. Ridge penalties are 0.1, 1, 10 and 100. Choose
  GPT-4 at predicted gain >= threshold. Sweep -0.25 to 0.25 inclusive in
  steps of 0.0125 plus both constant endpoints. Exhaust all 688 configurations
  on validation for the exact reference within this grid.
- HypONIC Random samples without replacement. HypONIC IWPSO uses a population
  of ten. Optuna TPE has ten startup proposals and either immediate feedback
  or batches of ten. All search the same three ordered integer axes with
  the same decoder. Compare IWPSO with batched TPE and Random with serial TPE.
  Use seeds 0–9 and checkpoints at 20, 60 and 200 proposals in one trajectory.
  Every proposal consumes a slot, including startup, duplicates and failed
  evaluations. Log distinct configurations and failures. Stop Random on
  exhaustion and record actual counts. A missing run invalidates the report.
- Feedback is the number of hits short of the primary floor plus cost divided
  by one more than the maximum possible bill. Precompute the 16 fitted
  predictors once for all methods. One objective scores the entire validation
  split. Record shared preprocessing, elapsed search time and batched routing
  time separately from the historical bill.

### Holdout and uncertainty

Freeze the validation journal and selected policies before scoring test.
Keep split identity, method, batch, seed, budget, calls, distinct proposals,
errors, elapsed time, policy parameters, hits, price and feasibility. Save
test decisions locally so totals can be recomputed. Report paired 95%
percentile intervals from 2,000 group bootstrap draws (seed 42) for test
differences from GPT-4. Average seeds within each question before resampling.
Intervals condition on the trained policies and split. Also replay unchanged
decisions with half the recorded GPT-4 price as a sensitivity check.

For a hand check, use four questions with correctness pairs (1,0), (0,1),
(0,1), (0,1) and prices (1,4) in arbitrary units. The fixed choices give
one hit for 4 or three hits for 16. The floor is three hits and the cap is
12. Sending only questions 2 and 3 to GPT-4 gives three hits for 10 and ties
sending only 3 and 4. The first of those two wins both comparisons.

### Input provenance and split

The converter checks the [pinned SHA-256](manifest.json), reads the table's primitive
values with `pickletools` without executing the pickle, and writes separate
input and outcome JSON lines per split. Compare the generated manifest to
the checked-in one. No downloaded data is required for the tests.

The [dataset card](https://huggingface.co/datasets/withmartian/routerbench)
does not specify a redistribution license for the combined data. Obtain
the file directly from the publisher and check the underlying task terms
for your use. Only aggregate results, settings and synthetic fixtures
are included here. Keep the table, prompts, outcomes and routes local.

Groups use the first 20 normalized words of the stem, removing the standard
MMLU introduction, stripping choices starting at A, folding case and
replacing digit runs. The first 64 bits of the group's SHA-256 modulo 10
assign buckets 0–5, 6–7 and 8–9 to train, validation and test.
This heuristic can miss paraphrases or group unrelated questions sharing
a template. All 895 MMLU moral-scenario items formed one training group.
Each distinct ID keeps its weight, including five repeated prompt texts.
Identical repeated IDs count once, conflicting IDs abort. Missing answers,
scores or prices exclude the pair. A zero score is a valid observation.

### Comparing search methods

Both pairs use the same held-out questions and proposal budgets. Compare
IWPSO with TPE-10 for feedback after ten scores, and Random with TPE-1 for
serial evaluation. Random samples without replacement. Our reference run
uses Optuna 5.1.0 with multivariate TPE and `constant_liar=True`, so pending
proposals in a batch are visible before their scores arrive. Ten startup
trials count against each TPE budget. The validation margin measures the
number of hits left above the required floor. The report includes all
seeds when averaging test prices, even when individual runs miss the floor.

### Offline integration test

With the test dependencies installed, run
`python -m pytest -q tests/test_routerbench_pipeline.py`. The fixture creates
four synthetic questions per split. It hides both test files during selection
and withholds labels until after replay. It checks both constraints by hand
and exercises the report and links without a model service or dataset file.

### Sensitivity to search randomness

After the initial analysis we checked how the comparison changes when a
search is repeated. The original 2,000 group draws still describe variation
across questions conditional on the observed seeds. For the diagnostic we
use 12,000 draws of groups (seed 42) and whole runs (seed 2030). Each draw
keeps the same groups on both sides. One version pairs run numbers, another
samples them independently by method. The sampled runs stay together across
all questions and checkpoints. Neither version changes the split or refits
the predictors. The three budgets share a trajectory. Intervals are
pointwise and do not account for choosing a budget after seeing the results.

### Routing time

To avoid timing just the first task in ID order, each timed pass covers all
held-out questions in the same seeded permutation. We include the last
partial batch and weight each question equally. Timing passes discard their
outputs. The replay scores the original order, including the original random
stream for the coin policy. These measurements describe batched CPU routing.

### Shared contexts and subject mix

The [post-hoc sensitivity analysis](contexts.md) uses the frozen quality-floor
decisions. Run `python -m benchmarks.routerbench.contexts` after the replay
to generate `build/routerbench/contexts.md`. This optional diagnostic leaves
the original split and report untouched. Removing 21 flagged test questions
leaves IWPSO and TPE-10 pass counts unchanged. Removing professional law
reduces the length rule's estimated savings from 11.08% to 6.20%.

We scan train, validation and test in stored order. For this screen we
strip choices and the MMLU introduction, normalize Unicode, fold case and
keep the full stem including numbers. We count shared distinct five-word
sequences across splits, skipping sequences already seen in 100 questions.
Pairs sharing at least 28 such sequences or 65% of the longer stem's word
count are checked with Python's `SequenceMatcher` (autojunk disabled).
We flag a match of at least 35 consecutive words or a similarity ratio of
at least 0.90 with at least ten words in both stems. These are exploratory
criteria. An independent evaluation would need grouping rules fixed in advance.

### Selection and frozen records

Run `python -m benchmarks.routerbench.compare` after preparation. This reads
only training and validation rows. The local `validation.json` records every
proposal, its outcome or failure and elapsed seconds through scoring.
`frozen.json` binds selected policies to the journal and input hashes.
It also records the policy grid, axis order and transform version.
Replay binds the ordered selection, question IDs and the entire decisions
archive to `replay.json`. Both reports check that binding, the constant
endpoints, the threshold sweep and the held-out labels against the
checked-in manifest. Selection never reads the test tables. After a
policy change, or when upgrading an older run without this metadata,
rerun comparison and replay together before scoring.

[selections.csv](selections.csv) records the same decisions without timing
for comparison across runs. Its split hashes are in [manifest.json](manifest.json).
A seed of -1 marks a deterministic reference. Ridge cut indices 0 and 42
are the all-GPT-4 and all-GPT-3.5 endpoints, with indices 1–41 in increasing
threshold order. Vocabulary and penalty are zero-based indices. A mix cut
is a percentage, with a separate random stream for each split. A length cut
is a training percentile. Long sends lengths at or above the cutoff to GPT-4,
short uses its complement. Percentiles 0 and 100 use infinite endpoints.

For the diagnostic cost curve, keep the predictor selected by exhaustive
validation at the quality floor and vary only its 43 thresholds. Compare
with the straight line joining fixed endpoints (expected performance of
random mixing at the same spend). These test points do not select a policy.
