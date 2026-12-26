# Second GPU session

Freeze the original decisions and remeasure all tiles with the same
verification inputs. No optimizer reruns. Each cell gives the median
verified time in µs of the five cold winners and the number within
5% of the fastest verified tile in this session.

| Workload | torch.mm | Fastest tile | Random | IWPSO | TPE | Autotune |
|---|---:|---:|---:|---:|---:|---:|
| source small | 4.000 | 3.616 | 3.648 (3/5) | 3.648 (3/5) | 3.616 (5/5) | 3.616 (5/5) |
| source large | 51.640 | 54.592 | 63.232 (1/5) | 63.676 (0/5) | 58.432 (1/5) | 59.584 (0/5) |
| transfer small | 8.984 | 6.272 | 6.907 (1/5) | 6.907 (0/5) | 6.301 (5/5) | 6.301 (4/5) |
| transfer large | 43.296 | 39.038 | 42.396 (1/5) | 42.396 (2/5) | 43.488 (0/5) | 42.682 (0/5) |
