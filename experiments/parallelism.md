# Local execution measurements

Run `python -m experiments.test_parallelism` from the repository root with
the parallel extra. This single run used CPython 3.13.13, NumPy 2.5.5 and
threadpoolctl 3.8.0. All runs used the same two generations of 16 IWPSO
candidates (seed 42). The script compares the full parameter and score traces
and measures overlapping objective intervals. Wall time includes pool setup
and shutdown. Results depend on the machine.

The CPU workload performs 32 products of two 384-by-384 matrices per call.
The simulated I/O workload sleeps for 50 ms per call. Compare worker counts
within each workload.

| Backend | Workers | Peak active calls | Wall time (s) |
|---|---:|---:|---:|
| serial | 1 | 1 | 3.023 |
| process | 1 | 1 | 3.546 |
| process | 2 | 2 | 2.048 |
| process | 4 | 4 | 1.465 |
| process | 8 | 8 | 1.408 |
| asyncio | 1 | 1 | 1.919 |
| asyncio | 2 | 2 | 1.024 |
| asyncio | 4 | 4 | 0.507 |
| asyncio | 8 | 8 | 0.254 |
