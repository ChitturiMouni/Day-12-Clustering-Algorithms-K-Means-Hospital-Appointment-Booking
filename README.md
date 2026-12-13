# [Day 12] Clustering Algorithms K-Means: Hospital Appointment Booking

A production-minded learning project that groups synthetic patient appointment profiles with K-Means and uses silhouette scores to select a suitable cluster count.

## Quick start
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
The default one-command run creates synthetic records, selects k, saves a CSV and a silhouette plot under `outputs/`.

## Use a CSV
Provide columns: `patient_id`, `appointments`, `avg_lead_days`, `cancellation_rate`, `no_show_rate`, `avg_wait_minutes`.
```bash
python main.py --input path/to/patient_features.csv
```
Rates must be between 0 and 1; IDs must be unique; feature values must be finite and non-negative.

## Outputs
- `outputs/clustered_patients.csv`: input records with assigned cluster labels.
- `outputs/silhouette_scores.png`: silhouette score by candidate k.
- Console summary: selected k and cluster-level appointment/no-show/wait statistics.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Configuration
Change `config.json` to adjust random seed, sample count, maximum k, and output filenames/directories. No credentials or real patient data are required.

## Design notes
Numeric features are standardized so minutes, counts, and rates are not compared on raw scales. Candidate k values range from 2 to the configured maximum (bounded by n-1). The model with the highest valid mean silhouette score is selected. The random seed and `n_init=10` support repeatability.

## Error handling and edge cases
The program checks required columns, empty input, missing/non-finite/negative values, duplicate or absent IDs, invalid rates, too-small datasets, invalid k, and degenerate clustering. CLI errors are reported with a clear argument-parser message.

## Security and privacy
The demo uses synthetic data only. Do not upload identifiable patient data to a public repository. For real deployments, de-identify data, restrict access, encrypt storage and transport, apply retention controls, audit access, and complete applicable healthcare/privacy reviews. Never use unsupervised cluster labels alone for clinical decisions.

## Timing
The run prints the record count and selected k. Measure wall-clock time with `Measure-Command { python main.py }` in PowerShell or `time python main.py` on macOS/Linux.

## CI
GitHub Actions runs the unit test suite on every push and pull request using `.github/workflows/tests.yml`.

## Limitations and next improvements
See `reports/tradeoffs_and_next_steps.md`.
