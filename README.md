# Learned Bloom Filters for Malicious URL Blacklists

Semester project for Topics in Large-Scale Data Management at the University of Concepcion.

This project compares a traditional Bloom Filter (BF) and a classical Learned
Bloom Filter (LBF) for approximate membership in a fixed phishing URL blacklist.
The LBF combines a logistic regression, fitted with a scaler on 12 lexical
features, and a backup BF. Both structures must recognize every stored URL.
Reusable implementations live in `src/`, and executable workflows live in
`notebooks/`.

## Install on Windows

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyterlab
```

Choose the project's Python kernel. You can also run the virtual environment's
Python executable directly if PowerShell blocks activation.

## Local datasets

- **PhiUSIIL.** Place the [UCI dataset CSV](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) at `data/PhiUSIIL_Phishing_URL_Dataset.csv`. Raw labels are 0 for phishing and 1 for benign. The fitted classifier uses class 1 for blacklist membership.
- **PhreshPhish.** Place the URL-only UTF-8 CSV at `data/phreshphish/raw/phreshphish_urls.csv` and, if available, copy `phreshphish_urls.manifest.json` alongside it. The [official dataset revision](https://huggingface.co/datasets/phreshphish/phreshphish/commit/eca603e0ecd4f698f8d4d226c088659e72681239) is pinned to `eca603e0ecd4f698f8d4d226c088659e72681239`. Project `sha256`, `url`, `label`, and `date` from the official Parquet shards with [column projection over HTTP ranges](https://github.com/mikedsosa/phishing-detector-adversarial-robustness/blob/main/data/README.md#2-phreshphish). Add `split` from each shard's `train-` or `test-` prefix. Preserve the URL strings and their published splits. Notebook 05 consumes this local projection, which has 666,315 rows.

The notebook environment is defined in `requirements.txt`. The workflows read the local CSV files with Pandas. Raw and prepared datasets, fitted models, generated CSVs and plots, and notebook checkpoints are ignored by Git.

## Execution order

Open the notebooks in the project kernel and use **Restart Kernel and Run All Cells**.

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `01_data_preparation.ipynb` | Prepare the four PhiUSIIL partitions with seed 42. |
| 2 | `02_models.ipynb` | Fit or reuse the PhiUSIIL pipeline, verify BF and model components, and generate the score histogram. |
| 3 | `04_dataset_diagnostics.ipynb` | Check PhiUSIIL overlap and lexical diversity. Uses the output of 01. |
| 4 | `05_phreshphish.ipynb` | Prepare PhreshPhish, fit or reuse its pipeline, generate the score histogram, and export verified partitions. Uses the PhiUSIIL training partition from 01 for the diversity comparison. |
| 5 | `03_experiments.ipynb` | Run the BF/LBF experiments and cross-dataset comparisons. Loads the PhiUSIIL artifacts from 01 and 02 and the PhreshPhish artifacts from 05. |

Notebook 02 uses `results/membership_model.joblib`. Notebook 05 uses `results/phreshphish/membership_model.joblib` and exports `data/phreshphish/processed/` with a checksum manifest. The experiments use only these trusted local model artifacts. They count packed bit arrays and numerical inference parameters. The recorded latency and construction times describe the reference environment. Repeated timings depend on the host.

## Report assets

The notebooks export English-labeled figures to `report_assets/figures/` and
numerical CSVs to `report_assets/tables/`. The existing Spanish figures are
the validated report assets. Executing the export cells replaces those
figures with English-labeled versions. This directory is intended
for Git. FPR, modeled targets, and memory savings use fractions (0.01 means
1%). Memory uses bytes, query latencies use microseconds, throughput uses
queries per second, and construction times use seconds.

Notebook 03 exports the latency of the BF and optimized LBF at the final 1%
modeled FPR on both datasets. It compares warmed, single-query calls over
three repetitions with alternating filter order. Separate CSVs describe the
instrumented stages, URL length groups, and backup routing. Construction
times are from three in-memory runs timed with
`perf_counter_ns`. The BF total includes initialization and insertion. The
LBF total includes lexical feature preparation, fitting, blacklist scoring
and key selection, and backup construction. File I/O is outside both timings.

## References

- Mitzenmacher, *A Model for Learned Bloom Filters and Optimizing by Sandwiching*.
- Kraska et al., *The Case for Learned Index Structures*.
