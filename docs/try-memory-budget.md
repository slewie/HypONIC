# Should you pay for a configuration search?

You run a fixed workload on one device. The current setting is already
available. You can spend up to 20 trials to choose a replacement. Decide
which setting you can use and whether the search would pay for itself.
The [script](../examples/memory_budget.py) replays recorded measurements
on CPU. No model weights, GPU or service account are required.

Each peak is the highest sampled memory use across the whole device
during a process running two workloads. A trial can exceed the cap.
It still consumes a slot and its recorded cost. Only settings within
the cap qualify for selection.

## First run

Start at the root of a clean checkout. If you have been given a commit,
check that `git rev-parse HEAD` matches it. Keep the script and package
at this revision throughout. Use Python 3.10 or later with pip.

Start a timer before creating the environment. Run `python -m venv .venv`,
then activate it with `source .venv/bin/activate` in Bash or
`.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install .
python -I examples/memory_budget.py
```

Record the time to the first result and your decision. Which IDs did you
compare? What does the peak measure? Can you keep the original setting?
Distinguish time spent running this example from the search cost it prints.

## Change the decision

Run the following scenarios independently. Assume you have yet to pay for
the search in each one. The requests run one at a time.

```sh
python -I examples/memory_budget.py --memory 800 --requests 100
python -I examples/memory_budget.py --memory 800 --requests 20000
python -I examples/memory_budget.py --memory 600
```

For each run, decide whether to keep the original, pay for tuning, or
report that the search found no usable setting. Where possible, calculate
the net time saved from the two check latencies and the cost of the trials.
What could change the decision on your own machine?

## Interrupt a run

Use a new journal filename in a writable directory. Run each line in a
separate process, keeping the same Python environment.

```sh
python -I examples/memory_budget.py --journal exercise.sqlite --pause-after 7
python -I examples/memory_budget.py --journal exercise.sqlite
```

How many trials did the second process actually evaluate? Compare the
final choice and total cost with your first run. If anything stopped you,
record the step and any help you needed. Check your reasoning against
the [worked example](finite-search.md#memory-budget-walkthrough) afterwards.
