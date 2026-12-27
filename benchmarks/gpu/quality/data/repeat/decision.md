# Evidence for the two decisions

## GPU interface

Compare each warm GPU series with NumPy in the same session. Require
at least 20% lower adjusted time, no fewer timely deliveries and a
mean final test loss increase of at most 0.005 after division by 20
times the test count. The same method must pass all four comparisons.
Positive time savings favor GPU. Positive loss differences favor CPU.
The decision uses unrounded values, after the [data checks](profile.md).

| Panel | Session | Method | Time saved | Extra timely hits | Test loss difference | Pass |
|---|---:|---|---:|---:|---:|---|
| arc | 0 | eager | +8.3% | +1 | -0.00045 | no |
| arc | 0 | compiled | +9.1% | +2 | +0.00122 | no |
| arc | 1 | eager | +44.1% | +5 | +0.00040 | yes |
| arc | 1 | compiled | +19.4% | +3 | -0.00008 | no |
| pool | 0 | eager | +18.9% | +2 | +0.00026 | no |
| pool | 0 | compiled | +33.3% | +4 | +0.00012 | yes |
| pool | 1 | eager | +11.1% | +1 | +0.00027 | no |
| pool | 1 | compiled | -10.2% | +1 | -0.00045 | no |

Eligible methods — none.

## Custom optimizer kernel

Divide median attributed CUDA activity by median plain wall time
from separate matched replays. The objective includes the application
matrix product. It is outside the optimizer update. A 30% share would
only identify a candidate for investigation. The same removable
operation needs confirmation on both panels before prototyping.

| Panel | Method | Motion | Records | Objective | All device work |
|---|---|---:|---:|---:|---:|
| arc | eager | 1.2% | 2.1% | 2.8% | 6.2% |
| arc | compiled | 0.8% | 2.1% | 15.1% | 18.9% |
| pool | eager | 0.7% | 1.2% | 13.1% | 15.2% |
| pool | compiled | 0.4% | 1.1% | 81.8% | 84.7% |
