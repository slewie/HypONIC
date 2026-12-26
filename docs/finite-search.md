# Finite search

Pass `unique=True` to `Study` or `minimize` to evaluate each decoded configuration at most once.
Every axis must be a list, range or Choice. A tuple used as a single category belongs
inside a list. Top-level parameters follow space order. Equality uses the journal's
typed encoding, including nested mapping order, list versus tuple and boolean versus
integer. Merge hardware aliases in the workload adapter before constructing the space.

Optional `initial=[...]` supplies complete parameter dictionaries in order, truncated
by the budget. It can span batches. In unique mode a duplicate, even within a batch,
is replaced in the optimizer's own population before feedback. The fallback draws
up to eight times and then samples a free mixed-radix rank. It stores axis values
and visited points without building a Cartesian product. A final batch can be short.
An empty ask with `done=False` means replies or reconciliation are pending.

Each issued slot counts against max_evals, including cache hits. Replaced proposals
do not create additional slots. The trial source records replacements as
`duplicate`. Only actual evaluations count in n_evals. A deterministic journal hit
costs zero. In unique mode `ask(repeat=True)` remeasures the last issued configuration
while the study is active (the first call issues the first proposal). This also
allows an explicit retry of a known failure. Each repeat consumes a slot and its
own confirmed charge. Outside unique mode the flag only bypasses the cache.
An unknown attempt keeps its reservation and must be reconciled by ID. Redelivery
of an already settled ID makes no charge. Run `python -m examples.finite_search`
to compare cold and warm runs.
