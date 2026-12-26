# Running IWPSO in batches

First use includes specialization. Later shapes in the same process
can reuse code. Full time is the uninstrumented median [min, max]
over seeds 0–4. A separate replay synchronizes the incumbent after
each batch, including initialization. Hit times cover successes only.
They can exceed full times because of synchronization. Peaks are maxima
from tracemalloc (CPU) or allocated tensor bytes (CUDA), excluding
the runtime, cached memory and the fixed host dataset.

| Objective | P × D | Backend | First ms | Full ms | End score | Hits | Hit ms | Peak MiB |
|---|---|---|---:|---|---:|---:|---|---:|
| sphere | 32 × 16 | numpy | 9.02 | 1.62 [1.51, 2.14] | 0.03283 | 5/5 | 0.70 [0.12, 0.89] | 0.03 |
| sphere | 32 × 16 | eager | 480.96 | 24.30 [19.89, 26.09] | 0.02009 | 5/5 | 10.44 [7.18, 15.74] | 0.03 |
| sphere | 32 × 16 | compiled | 19282.62 | 11.06 [11.02, 12.16] | 0.02009 | 5/5 | 5.84 [3.40, 7.93] | 0.02 |
| sphere | 256 × 64 | numpy | 3.74 | 3.72 [3.61, 4.21] | 0.04218 | 5/5 | 1.92 [1.69, 2.52] | 0.76 |
| sphere | 256 × 64 | eager | 24.40 | 22.03 [21.13, 24.85] | 0.06342 | 5/5 | 11.25 [10.24, 21.36] | 0.76 |
| sphere | 256 × 64 | compiled | 14.30 | 11.41 [10.78, 11.94] | 0.06342 | 5/5 | 7.52 [5.37, 9.81] | 0.38 |
| sphere | 1024 × 128 | numpy | 27.79 | 18.79 [18.63, 20.33] | 0.09077 | 3/5 | 17.10 [14.05, 17.19] | 6.02 |
| sphere | 1024 × 128 | eager | 22.49 | 22.69 [22.20, 23.36] | 0.08074 | 4/5 | 13.68 [12.83, 24.79] | 6.02 |
| sphere | 1024 × 128 | compiled | 12.32 | 11.16 [11.04, 11.55] | 0.08074 | 4/5 | 7.41 [6.76, 11.86] | 3.03 |
| sphere | 4096 × 256 | numpy | 440.84 | 425.94 [405.70, 456.53] | 0.07038 | 5/5 | 314.25 [191.48, 368.13] | 48.07 |
| sphere | 4096 × 256 | eager | 133.79 | 22.29 [20.13, 133.74] | 0.10390 | 2/5 | 19.02 [17.32, 20.73] | 48.07 |
| sphere | 4096 × 256 | compiled | 28.50 | 11.24 [10.90, 11.55] | 0.10390 | 2/5 | 11.06 [8.57, 13.56] | 24.10 |
| ensemble | 256 × 64 | numpy | 20.60 | 17.92 [17.76, 20.47] | 0.03242 | 5/5 | 3.45 [1.91, 4.20] | 2.57 |
| ensemble | 256 × 64 | eager | 117.60 | 29.54 [26.92, 33.20] | 0.03416 | 5/5 | 5.93 [3.40, 7.01] | 9.89 |
| ensemble | 256 × 64 | compiled | 803.60 | 14.08 [13.28, 20.91] | 0.03416 | 5/5 | 4.46 [2.16, 4.76] | 9.88 |

## Instrumented replay

Median milliseconds per stage across five separate replays. The final
column is the median of within-run shares of the instrumented total.
CUDA events include launch gaps. Input preparation includes any host
to device copy. Sync covers the initial validity check. Result includes
returning the winning vector and scalars. Instrumentation particularly
affects small populations. Stage times do not sum to uninstrumented wall time.

| Workload | Backend | Inputs | RNG | Motion | Objective | Records | Sync | Result | Largest share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| sphere 32 × 16 | numpy | 0.001 | 0.161 | 0.377 | 0.216 | 0.540 | 0.003 | 0.004 | records 41% |
| sphere 32 × 16 | eager | 0.010 | 1.636 | 7.845 | 1.956 | 14.006 | 0.168 | 0.266 | records 52% |
| sphere 32 × 16 | compiled | 0.010 | 1.688 | 3.656 | 3.290 | 4.414 | 0.214 | 0.246 | records 33% |
| sphere 256 × 64 | numpy | 0.001 | 0.349 | 1.664 | 0.534 | 1.052 | 0.003 | 0.005 | motion 46% |
| sphere 256 × 64 | eager | 0.008 | 1.680 | 8.020 | 1.839 | 12.232 | 0.200 | 0.225 | records 51% |
| sphere 256 × 64 | compiled | 0.009 | 1.993 | 3.784 | 3.268 | 4.646 | 0.235 | 0.286 | records 32% |
| sphere 1024 × 128 | numpy | 0.001 | 1.345 | 10.079 | 2.191 | 3.838 | 0.004 | 0.008 | motion 58% |
| sphere 1024 × 128 | eager | 0.007 | 2.001 | 8.099 | 1.921 | 12.707 | 0.166 | 0.284 | records 51% |
| sphere 1024 × 128 | compiled | 0.008 | 2.033 | 3.900 | 3.468 | 4.544 | 0.222 | 0.250 | records 31% |
| sphere 4096 × 256 | numpy | 0.001 | 11.049 | 293.116 | 69.026 | 39.444 | 0.010 | 0.012 | motion 71% |
| sphere 4096 × 256 | eager | 0.007 | 1.607 | 10.572 | 1.573 | 10.679 | 0.167 | 0.247 | records 43% |
| sphere 4096 × 256 | compiled | 0.007 | 1.176 | 7.057 | 1.774 | 2.968 | 0.224 | 0.236 | motion 52% |
| ensemble 256 × 64 | numpy | 0.002 | 0.395 | 1.650 | 14.111 | 1.263 | 0.004 | 0.007 | objective 81% |
| ensemble 256 × 64 | eager | 0.685 | 1.135 | 6.704 | 14.437 | 6.314 | 0.109 | 0.256 | objective 48% |
| ensemble 256 × 64 | compiled | 0.657 | 0.496 | 2.351 | 11.649 | 0.675 | 0.171 | 0.260 | objective 71% |
