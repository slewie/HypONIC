# Frozen settings and break-even

Freeze both sets of winners before opening the holdout. Cold source
runs represent deployments that pay for compilation. Kernel times
are independent medians in µs. A single fresh exhaustive search on
each holdout supplies the retuned configuration, shared across rows.
This comparison gives no estimate of retuning variance.

For each seed compute calls to amortize setup from device time saved.
Report the median finite count (finite cases / all seeds). Never
means no positive saving. Assume an already available torch.mm.
Source cost includes the full cold search. Transfer treats that cost
as sunk and pays for one cold evaluation including validation.
Retuning pays the difference between exhaustive and transfer setup.
The comparison assumes repeated graph replay with resident inputs.
It excludes separate verification and application integration.

## Small · (257, 193, 259)

Holdout torch.mm 8.352 µs. Exhaustive winner 3 took 6.240 µs after 5092.1 ms of search. All 8 unique source winners passed the holdout checks.

| Source | Source vs torch calls | Transfer µs | Setup ms | Transfer vs torch calls | Retune vs transfer calls |
|---|---:|---:|---:|---:|---:|
| random | 4,766,213 (3/5) | 6.912 | 293.42 | 173,550 (4/5) | 5,477,337 (4/5) |
| iwpso | never | 6.912 | 249.91 | 173,550 (5/5) | 7,205,683 (5/5) |
| tpe | 3,257,451 (5/5) | 6.240 | 311.97 | 147,715 (5/5) | never |
| autotune | 6,596,467 (5/5) | 6.240 | 311.97 | 147,715 (5/5) | 6,949,235 (1/5) |

## Large · (1024, 1024, 512)

Holdout torch.mm 43.322 µs. Exhaustive winner 24 took 40.480 µs after 39995.5 ms of search. All 14 unique source winners passed the holdout checks.

| Source | Source vs torch calls | Transfer µs | Setup ms | Transfer vs torch calls | Retune vs transfer calls |
|---|---:|---:|---:|---:|---:|
| random | never | 42.304 | 412.03 | 324,020 (3/5) | 17,400,758 (4/5) |
| iwpso | never | 42.304 | 411.30 | 124,674 (3/5) | 10,869,526 (3/5) |
| tpe | never | 43.488 | 691.33 | 3,550,612 (2/5) | 13,060,477 (5/5) |
| autotune | never | 42.624 | 636.42 | 911,782 (3/5) | 18,357,794 (5/5) |
