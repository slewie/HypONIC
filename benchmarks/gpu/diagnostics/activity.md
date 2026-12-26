# Compiled Sphere timing diagnostics

Medians in ms across five seeds. Bare and marked include host result delivery.
The records interval uses CUDA events and includes launch gaps. Submission
is host time inside the records call, including dispatch and possible waits.
Activity sums all CUDA activities across the entire search once per device
event in a separate profiler run. Passes use identical draws and verify
the same score. Different passes overlap work differently. Their durations
cannot be subtracted to isolate overhead or predict a fusion speedup.

| P × D | Bare | Marked | Records interval | Marked share | Records submission | All CUDA activity |
|---|---:|---:|---:|---:|---:|---:|
| 32 × 16 | 11.004 | 14.823 | 4.737 | 31.2% | 3.634 | 0.204 |
| 256 × 64 | 10.971 | 14.698 | 4.682 | 31.9% | 3.684 | 0.305 |
| 1024 × 128 | 11.181 | 14.871 | 4.827 | 31.8% | 3.713 | 0.890 |
| 4096 × 256 | 11.138 | 15.013 | 5.064 | 32.7% | 3.689 | 4.757 |
