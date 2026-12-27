# Repeated comparison with Random

[Fresh-start quartiles and chart](results.md)

## Fresh starts

48 paired starts per objective, 121 calls each. Lower gaps are better. Ratio is the median of the per-seed ratios of solver gap to Random gap. W/T/L counts wins, ties and losses.

Two-sided exact sign tests exclude ties. Holm adjusts across the 20 comparisons below. The decision threshold is 0.05.

| Objective | Method | W/T/L | Ratio | Exact p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Quadratic | SA | 24/0/24 | 1.0164 | 1 | 1 |
| Quadratic | ABC | 18/0/30 | 1.4316 | 0.1114 | 0.77982 |
| Quadratic | ACO | 48/0/0 | 0.045074 | 7.1054e-15 | 1.4211e-13 |
| Quadratic | GWO | 47/0/1 | 0.1494 | 3.4817e-13 | 5.9188e-12 |
| Quadratic | CS | 27/1/20 | 0.90182 | 0.38169 | 1 |
| Rosenbrock | SA | 16/0/32 | 1.8111 | 0.029305 | 0.26374 |
| Rosenbrock | ABC | 22/0/26 | 1.1351 | 0.66547 | 1 |
| Rosenbrock | ACO | 47/0/1 | 0.097137 | 3.4817e-13 | 5.9188e-12 |
| Rosenbrock | GWO | 45/0/3 | 0.084647 | 1.3126e-10 | 1.9689e-09 |
| Rosenbrock | CS | 28/1/19 | 0.87017 | 0.24296 | 1 |
| Rastrigin | SA | 26/0/22 | 0.96929 | 0.66547 | 1 |
| Rastrigin | ABC | 38/0/10 | 0.72674 | 6.1696e-05 | 0.00074036 |
| Rastrigin | ACO | 45/0/3 | 0.58381 | 1.3126e-10 | 1.9689e-09 |
| Rastrigin | GWO | 45/0/3 | 0.56532 | 1.3126e-10 | 1.9689e-09 |
| Rastrigin | CS | 29/1/18 | 0.95149 | 0.14387 | 0.86319 |
| Negative L1 | SA | 15/1/32 | 1.1969 | 0.018624 | 0.18624 |
| Negative L1 | ABC | 32/0/16 | 0.86293 | 0.029305 | 0.26374 |
| Negative L1 | ACO | 48/0/0 | 0.1603 | 7.1054e-15 | 1.4211e-13 |
| Negative L1 | GWO | 48/0/0 | 0.14936 | 7.1054e-15 | 1.4211e-13 |
| Negative L1 | CS | 32/2/14 | 0.88691 | 0.011352 | 0.12487 |

## Descriptive totals by design

The same seeds recur across four objectives. These totals count outcomes only. The archive and matched panels use the same starts and Random draws before and after the fixes.

| Panel | Pairs per solver | SA | ABC | ACO | GWO | CS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| archive | 96 | 44/1/51 | 58/0/38 | 93/1/2 | 94/0/2 | 59/4/33 |
| matched | 96 | 44/1/51 | 58/0/38 | 93/1/2 | 95/0/1 | 59/4/33 |
| split | 96 | 24/3/69 | 55/0/41 | 93/0/3 | 91/0/5 | 51/2/43 |
| short | 96 | 25/2/69 | 54/0/42 | 93/0/3 | 94/0/2 | 49/3/44 |
| long | 96 | 22/3/71 | 59/0/37 | 93/0/3 | 90/0/6 | 55/2/39 |
| translated | 96 | 24/3/69 | 55/0/41 | 93/0/3 | 81/1/14 | 51/2/43 |
| fresh | 192 | 81/1/110 | 110/0/82 | 188/0/4 | 185/0/7 | 116/5/71 |

## GWO before and after the schedule change

Median gaps use the same 24 starts. W/T/L compares the new solver directly to the archived one.

| Objective | Archive | Matched | W/T/L |
| --- | ---: | ---: | ---: |
| Quadratic | 71.401 | 75.797 | 11/0/13 |
| Rosenbrock | 103.32 | 82.714 | 16/1/7 |
| Rastrigin | 15.8 | 17.335 | 10/1/13 |
| Negative L1 | 0.92363 | 0.91114 | 15/0/9 |

## Sensitivity by objective

Each cell gives W/T/L against Random. The last column shows the median number of distinct points evaluated by GWO, including initialization.

### Quadratic

| Panel | SA | ABC | ACO | GWO | CS | GWO unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| archive | 14/0/10 | 14/0/10 | 24/0/0 | 24/0/0 | 18/1/5 | 121 |
| matched | 14/0/10 | 14/0/10 | 24/0/0 | 24/0/0 | 18/1/5 | 121 |
| split | 11/0/13 | 10/0/14 | 23/0/1 | 22/0/2 | 14/0/10 | 121 |
| short | 10/0/14 | 10/0/14 | 23/0/1 | 22/0/2 | 14/0/10 | 120 |
| long | 11/0/13 | 12/0/12 | 23/0/1 | 22/0/2 | 15/0/9 | 132 |
| translated | 11/0/13 | 10/0/14 | 23/0/1 | 13/1/10 | 14/0/10 | 121 |
| fresh | 24/0/24 | 18/0/30 | 48/0/0 | 47/0/1 | 27/1/20 | 121 |

### Rosenbrock

| Panel | SA | ABC | ACO | GWO | CS | GWO unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| archive | 8/0/16 | 12/0/12 | 23/0/1 | 23/0/1 | 13/1/10 | 121 |
| matched | 8/0/16 | 12/0/12 | 23/0/1 | 23/0/1 | 13/1/10 | 121 |
| split | 1/0/23 | 13/0/11 | 24/0/0 | 24/0/0 | 13/0/11 | 121 |
| short | 1/0/23 | 12/0/12 | 24/0/0 | 24/0/0 | 12/0/12 | 120 |
| long | 1/0/23 | 12/0/12 | 24/0/0 | 23/0/1 | 13/0/11 | 132 |
| translated | 1/0/23 | 13/0/11 | 24/0/0 | 23/0/1 | 13/0/11 | 121 |
| fresh | 16/0/32 | 22/0/26 | 47/0/1 | 45/0/3 | 28/1/19 | 121 |

### Rastrigin

| Panel | SA | ABC | ACO | GWO | CS | GWO unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| archive | 14/1/9 | 18/0/6 | 22/1/1 | 23/0/1 | 15/2/7 | 121 |
| matched | 14/1/9 | 18/0/6 | 22/1/1 | 24/0/0 | 15/2/7 | 121 |
| split | 9/1/14 | 16/0/8 | 22/0/2 | 21/0/3 | 10/2/12 | 121 |
| short | 11/0/13 | 16/0/8 | 22/0/2 | 24/0/0 | 10/2/12 | 120 |
| long | 8/1/15 | 19/0/5 | 22/0/2 | 22/0/2 | 11/2/11 | 132 |
| translated | 9/1/14 | 16/0/8 | 22/0/2 | 21/0/3 | 10/2/12 | 121 |
| fresh | 26/0/22 | 38/0/10 | 45/0/3 | 45/0/3 | 29/1/18 | 121 |

### Negative L1

| Panel | SA | ABC | ACO | GWO | CS | GWO unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| archive | 8/0/16 | 14/0/10 | 24/0/0 | 24/0/0 | 13/0/11 | 121 |
| matched | 8/0/16 | 14/0/10 | 24/0/0 | 24/0/0 | 13/0/11 | 121 |
| split | 3/2/19 | 16/0/8 | 24/0/0 | 24/0/0 | 14/0/10 | 121 |
| short | 3/2/19 | 16/0/8 | 24/0/0 | 24/0/0 | 13/1/10 | 120 |
| long | 2/2/20 | 16/0/8 | 24/0/0 | 23/0/1 | 16/0/8 | 132 |
| translated | 3/2/19 | 16/0/8 | 24/0/0 | 24/0/0 | 14/0/10 | 121 |
| fresh | 15/1/32 | 32/0/16 | 48/0/0 | 48/0/0 | 32/2/14 | 121 |
