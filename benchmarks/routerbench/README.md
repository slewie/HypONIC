# Offline routing on RouterBench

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

[Download the pinned file](https://huggingface.co/datasets/withmartian/routerbench/resolve/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl)
into `build/routerbench/routerbench_0shot.pkl`. Run
`python -m benchmarks.routerbench.data` from the checkout. The converter
checks [SHA-256 and revision](manifest.json), reads the fixed table's primitive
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

### Selection and frozen records

Run `python -m benchmarks.routerbench.compare` after preparation. This reads
only training and validation rows. The local `validation.json` records every
proposal, its outcome or failure and elapsed seconds through scoring.
`frozen.json` binds selected policies to the journal and input hashes.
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
