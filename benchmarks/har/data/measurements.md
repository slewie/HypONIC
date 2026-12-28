# HAR pilot measurements

9028 validation calls (27084 fold evaluations), 76 transfer checks, 38.65 s total. First-block projection 138.18 s.
Sensitivity: 44/50 active, top five share 57.46%.

Medians across six starts for the black-box methods. Controls use one run.
Standalone estimates include shared preparation (5.747 s), in-memory logging, search and transfer.
The full pilot also pays for diagnostics and writing and checking the archive.
Repeats count duplicate calls within runs, summed across starts.

| Method | d | CV loss | Transfer loss | Balanced accuracy | Solver s | Standalone s | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| Center | 1 | 0.328210 | 0.238506 | 91.393% | included in grid | — | — |
| Grid | 1 | 0.304772 | 0.262844 | 90.984% | 0.0070 | 5.7562 | 0 |
| ACO | 10 | 0.303671 | 0.257381 | 91.329% | 0.1554 | 5.9050 | 0 |
| GWO | 10 | 0.308130 | 0.250958 | 91.926% | 0.1168 | 5.8659 | 0 |
| Random | 10 | 0.312659 | 0.259491 | 91.397% | 0.1401 | 5.8893 | 0 |
| TPE | 10 | 0.308400 | 0.255261 | 91.420% | 0.9203 | 6.6715 | 0 |
| Local | 10 | 0.309165 | 0.264994 | 90.868% | 0.1296 | 5.8788 | 0 |
| DE | 10 | 0.306321 | 0.259707 | 91.395% | 0.1414 | 5.8905 | 0 |
| LBFGSB | 10 | 0.298563 | 0.261453 | 91.245% | 0.1181 | 5.8671 | 0 |
| ACO | 50 | 0.303189 | 0.257726 | 91.310% | 0.1895 | 5.9386 | 0 |
| GWO | 50 | 0.307473 | 0.250857 | 91.359% | 0.1126 | 5.8616 | 0 |
| Random | 50 | 0.313149 | 0.264587 | 90.853% | 0.1158 | 5.8650 | 0 |
| TPE | 50 | 0.307328 | 0.263397 | 91.251% | 2.8545 | 8.6038 | 0 |
| Local | 50 | 0.311326 | 0.264105 | 91.140% | 0.1467 | 5.8959 | 0 |
| DE | 50 | 0.308942 | 0.259168 | 90.806% | 0.1227 | 5.8717 | 0 |
| LBFGSB | 50 | 0.288102 | 0.262296 | 92.170% | 0.2586 | 6.0075 | 0 |

## ACO · Stop

Joint successes 4/6. Median paired reductions in units of center loss: -0.557% vs own 10D, +2.146% vs grid.
Accuracy vs grid +0.326 pp. Dominated by 50D gradient control: False.

| Pair | G(10) | G(50) | Difference (pp) | Joint success |
|---:|---:|---:|---:|---|
| 0 | -8.427% | +2.908% | +11.334 | True |
| 1 | +0.634% | -1.522% | -2.156 | False |
| 2 | -1.176% | +2.333% | +3.509 | True |
| 3 | +3.282% | +3.764% | +0.482 | False |
| 4 | +0.272% | +4.650% | +4.378 | True |
| 5 | -1.963% | +1.942% | +3.905 | True |
| Median | -0.452% | +2.620% | +3.707 | |

## GWO · Stop

Joint successes 4/6. Median paired reductions in units of center loss: -0.520% vs own 10D, +5.026% vs grid.
Accuracy vs grid +0.375 pp. Dominated by 50D gradient control: False.

| Pair | G(10) | G(50) | Difference (pp) | Joint success |
|---:|---:|---:|---:|---|
| 0 | +0.029% | +4.458% | +4.429 | True |
| 1 | +3.083% | +1.277% | -1.806 | False |
| 2 | +1.563% | +7.885% | +6.322 | True |
| 3 | +4.626% | +5.296% | +0.670 | True |
| 4 | +0.609% | +6.141% | +5.531 | True |
| 5 | +3.662% | +3.561% | -0.101 | False |
| Median | +2.323% | +4.877% | +2.550 | |

## Per-person transfer loss

| Person | Center | Grid | ACO 50 | GWO 50 | TPE 50 |
|---|---:|---:|---:|---:|---:|
| 8 | 0.274230 | 0.271363 | 0.291543 | 0.284270 | 0.300136 |
| 11 | 0.201490 | 0.254720 | 0.232555 | 0.227982 | 0.245998 |
| 15 | 0.221860 | 0.249654 | 0.240256 | 0.234553 | 0.249670 |
| 17 | 0.228492 | 0.238215 | 0.240350 | 0.236800 | 0.240615 |
| 25 | 0.292650 | 0.328745 | 0.310493 | 0.306603 | 0.322598 |
| 29 | 0.212315 | 0.234368 | 0.221855 | 0.223397 | 0.226482 |
