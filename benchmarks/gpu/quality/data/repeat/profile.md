# Instrumentation checks

Three matched seeds per row. Times are medians in ms. The three timed
passes agreed on final score and weights for each method and seed. The
first three columns are synchronized host wall times for the full search.
Peak is the maximum allocated tensor memory or traced NumPy replay in MiB.
Neither includes all runtime allocations. The last column is the largest
absolute difference from NumPy across all common-tape checks, including Sphere.

| Panel and method | Plain | Checkpoints | Events | Peak | Max error |
|---|---:|---:|---:|---:|---:|
| arc-numpy | 4.423 | 4.569 | 4.542 | 0.83 | 0 |
| arc-eager | 30.964 | 34.293 | 36.153 | 8.89 | 1.1e-16 |
| arc-compiled | 13.630 | 15.253 | 19.888 | 8.89 | 1.2e-15 |
| pool-numpy | 31.141 | 34.706 | 34.529 | 10.43 | 0 |
| pool-eager | 52.590 | 45.056 | 51.141 | 18.49 | 1.1e-16 |
| pool-compiled | 22.861 | 37.466 | 23.365 | 18.52 | 7.8e-16 |

## Intervals during the events pass

CPU wall intervals and CUDA event intervals include launch gaps. Input
preparation includes uploads. Sync covers the initial finite check.
Result includes final synchronization and host copies. There are no
intermediate quality checks in this pass. Medians need not add up.

| Panel and method | Inputs | RNG | Motion | Objective | Records | Sync | Result |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc-numpy | 0.037 | 0.278 | 0.734 | 2.477 | 0.961 | 0.004 | 0.005 |
| arc-eager | 0.424 | 1.783 | 9.101 | 8.492 | 15.497 | 0.207 | 0.245 |
| arc-compiled | 0.983 | 2.100 | 4.212 | 6.895 | 5.148 | 0.289 | 0.326 |
| pool-numpy | 0.120 | 0.711 | 1.318 | 29.726 | 2.576 | 0.007 | 0.009 |
| pool-eager | 1.129 | 2.956 | 11.996 | 15.474 | 18.937 | 0.232 | 0.354 |
| pool-compiled | 1.435 | 0.476 | 0.495 | 19.775 | 0.472 | 0.129 | 0.423 |

## CUDA activities in separate profiler replays

Sum device durations once, excluding enclosing user annotations. Attribute
each launch to its nearest CPU scope. Transfers are subsets of the total.
Activity can overlap or change under profiling. Its ratio to plain wall
time is a screening estimate, never a measured saving.

| Panel and method | All | Motion | Objective | Records | Other | H→D | D→H |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc-eager | 1.9186 | 0.3578 | 0.8650 | 0.6490 | 0.0466 | 0.0045 | 0.0035 |
| arc-compiled | 2.5812 | 0.1096 | 2.0546 | 0.2834 | 0.1335 | 0.0080 | 0.0057 |
| pool-eager | 8.0026 | 0.3581 | 6.8976 | 0.6493 | 0.0972 | 0.0550 | 0.0036 |
| pool-compiled | 19.3736 | 0.0993 | 18.7007 | 0.2610 | 0.3127 | 0.1974 | 0.0075 |

Profiler replays also matched coordinates, loss and budget. Routing
errors use the worst of three shared random tapes. Each refresh
changes one more baseline label at fixed shape, including a full
population and a tail in each search. All checkpoints were verified
on the host. Any new compiler call fails this control.

* arc used 8 offsets from 920 to 1060 with zero recompilations.
* pool used 8 offsets from 34700 to 34840 with zero recompilations.
