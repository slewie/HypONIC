# Instrumentation checks

Three matched seeds per row. Times are medians in ms. The three timed
passes agreed on final score and weights for each method and seed. The
first three columns are synchronized host wall times for the full search.
Peak is the maximum allocated tensor memory or traced NumPy replay in MiB.
Neither includes all runtime allocations. The last column is the largest
absolute difference from NumPy across all common-tape checks, including Sphere.

| Panel and method | Plain | Checkpoints | Events | Peak | Max error |
|---|---:|---:|---:|---:|---:|
| arc-numpy | 4.299 | 4.438 | 4.661 | 0.83 | 0 |
| arc-eager | 34.774 | 36.244 | 36.271 | 8.89 | 1.1e-16 |
| arc-compiled | 13.630 | 15.635 | 18.694 | 8.89 | 1.2e-15 |
| pool-numpy | 30.636 | 31.412 | 30.360 | 10.43 | 0 |
| pool-eager | 35.126 | 41.989 | 40.252 | 18.49 | 1.1e-16 |
| pool-compiled | 27.600 | 34.081 | 27.779 | 18.52 | 6.7e-16 |

## Intervals during the events pass

CPU wall intervals and CUDA event intervals include launch gaps. Input
preparation includes uploads. Sync covers the initial finite check.
Result includes final synchronization and host copies. There are no
intermediate quality checks in this pass. Medians need not add up.

| Panel and method | Inputs | RNG | Motion | Objective | Records | Sync | Result |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc-numpy | 0.022 | 0.290 | 0.756 | 2.632 | 0.961 | 0.004 | 0.007 |
| arc-eager | 0.235 | 1.837 | 9.036 | 8.598 | 15.920 | 0.225 | 0.258 |
| arc-compiled | 0.717 | 1.828 | 4.204 | 5.930 | 5.252 | 0.260 | 0.277 |
| pool-numpy | 0.082 | 0.518 | 1.132 | 26.638 | 1.960 | 0.006 | 0.008 |
| pool-eager | 0.937 | 0.505 | 5.896 | 26.128 | 5.677 | 0.126 | 0.254 |
| pool-compiled | 1.427 | 0.491 | 0.574 | 25.080 | 0.508 | 0.143 | 0.443 |

## CUDA activities in separate profiler replays

Sum device durations once, excluding enclosing user annotations. Attribute
each launch to its nearest CPU scope. Transfers are subsets of the total.
Activity can overlap or change under profiling. Its ratio to plain wall
time is a screening estimate, never a measured saving.

| Panel and method | All | Motion | Objective | Records | Other | H→D | D→H |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc-eager | 1.9154 | 0.3577 | 0.8625 | 0.6493 | 0.0462 | 0.0044 | 0.0033 |
| arc-compiled | 2.0997 | 0.0921 | 1.6567 | 0.2374 | 0.1137 | 0.0073 | 0.0056 |
| pool-eager | 25.3848 | 1.0101 | 22.2910 | 1.8609 | 0.2228 | 0.1015 | 0.0080 |
| pool-compiled | 25.1140 | 0.1221 | 24.3354 | 0.3146 | 0.3419 | 0.1964 | 0.0124 |
