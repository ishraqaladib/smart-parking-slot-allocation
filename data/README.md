# Optional data

The simulator works without any downloaded data: it uses a built-in hourly
demand curve with morning and evening peaks.

To use the real **Parking Birmingham** occupancy curve instead (UCI Machine
Learning Repository, doi:10.24432/C51K5Z):

1. Download the dataset from https://archive.ics.uci.edu/dataset/482/parking+birmingham
2. Save the CSV here as `data/parking_birmingham.csv`
   (columns `SystemCodeNumber, Capacity, Occupancy, LastUpdated`).

`experiments/run_experiments.py` picks it up automatically and says so at the
top of `results/RESULTS.md`.
