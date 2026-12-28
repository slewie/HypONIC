# M15.5 · Scaling and reuse

Frozen exploratory design, separate from [M15](../applied/README.md).
No model fitting or access to the applied test sets. This measures optimization
error under an evaluation cap. It cannot establish generalization or speed.

## Instances

For d in {5, 10, 20, 50}, minimize on [-1,1]^d. For each of 20 independent
pairs (0–19) draw a new optimum t uniformly in [-.7,.7]^d and a fresh start.
Reuse each pair across the following four conditions.

* Let z = Q(x − t). Q is identity or an orthogonal matrix from QR of a
  Gaussian matrix. Rotation mixes coordinates while preserving curvature
  eigenvalues at t. It also changes how level sets intersect the box.
* Smooth error is the weighted mean of z², with geometric weights from 1
  to 100. Rippled adds 0.1(1 − cos(10πz)) inside the same mean. Both minima
  are zero. Only the evaluator sees the optimum. These are continuous,
  noise-free problems, with no discrete variables or plateaus.

## Budget and comparisons

* Random, ACO, GWO, PSO, IWPSO and GA use HypONIC defaults with population
  ten and the same seed. Optuna multivariate TPE uses constant liar and ten
  startup trials. All cold starts share ten ordered uniform points. Charge
  every call including duplicates. Finish all ten proposals before feedback.
  Record best observed error after 20, 60, 120 and 240 calls. Run GWO
  separately at each horizon because its schedule depends on the cap.
  Use prefixes for the other, horizon-independent methods.
* Local tests both signs of five consecutive axes per batch, in a fixed
  random cyclic order, clipping to the box. Start at step 0.5 and halve
  after each full sweep. Move to the best strict improvement per batch.
  Hybrid switches from ACO after 60 calls to this same rule for 60 more,
  keeping the incumbent and its paid score. Compare to both parents at 120.
* Near and Far each replace the first ACO point by a previous 120-call ACO
  winner with independent initialization. Keep the other nine starts and
  reevaluate all ten. The source has the same landscape with t displaced by
  independent uniform ±0.1 offsets (Near) or reflected through zero (Far).
  Compare to cold ACO at 120 if the archive exists and at 240 if newly paid.
  These are controlled transfer scenarios, without source selection.
* Primary family at 120 calls: ACO and GWO vs each of Random and TPE
  within each of 16 cells (64 tests). Practical success means **strictly
  over 10%** lower error. Test whether this happens in more than half of
  pairs by one-sided exact binomial tests, counting ties as non-successes,
  Holm at 0.05 across all 64. Report paired median percentage reductions
  and wins/ties/losses too. The unit is a joint random instance and start.
  No pooling of dependent conditions for inference. A miss is inconclusive.
* All other summaries are descriptive, including earliest measured budget
  with median reduction above 10% against both controls, later reversals,
  alternative solvers, transfer and hybridization. No interpolation or
  claims about untested budgets. No method tuning on outcomes.

## Stop rule

Pilot the two extreme cases (smooth aligned 5D pair 100, rippled rotated
50D pair 101) outside the sample. Proceed only with complete finite traces,
matching starts and budgets, and projected wall time under 20 minutes on
eight single-threaded workers (320 blocks at the slower pilot time, divided
by eight with 2x allowance). Abort on an invalid run. No optional stopping
on effect size or adding pairs. The applied M15 series stays deferred.
