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
| arc | 0 | eager | -67.5% | -2 | -0.00255 | no |
| arc | 0 | compiled | -105.4% | -2 | -0.00053 | no |
| arc | 1 | eager | -24.0% | +0 | +0.00069 | no |
| arc | 1 | compiled | -13.5% | +1 | +0.00048 | no |
| pool | 0 | eager | +24.4% | +1 | +0.00075 | yes |
| pool | 0 | compiled | -157.9% | -4 | +0.00058 | no |
| pool | 1 | eager | -1.3% | +0 | -0.00061 | no |
| pool | 1 | compiled | -17.6% | +0 | -0.00091 | no |

Eligible methods — none.

## Custom optimizer kernel

Divide median attributed CUDA activity by median plain wall time
from separate matched replays. The objective includes the application
matrix product. It is outside the optimizer update. A 30% share would
only identify a candidate for investigation. The same removable
operation needs confirmation on both panels before prototyping.

| Panel | Method | Motion | Records | Objective | All device work |
|---|---|---:|---:|---:|---:|
| arc | eager | 1.0% | 1.9% | 2.5% | 5.5% |
| arc | compiled | 0.7% | 1.7% | 12.2% | 15.4% |
| pool | eager | 2.9% | 5.3% | 63.5% | 72.3% |
| pool | compiled | 0.4% | 1.1% | 88.2% | 91.0% |
