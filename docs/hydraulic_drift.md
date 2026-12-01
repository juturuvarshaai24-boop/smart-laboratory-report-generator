# Hydraulic input-drift monitoring

## Scope and provenance

This feature analyzes the existing hydraulic model's 112 ordered API input
features. It is an offline demonstration; the FastAPI service does not collect
or persist inference requests, and the dashboard does not present production
telemetry.

The three data categories are:

1. **Reference training data** — the training partition from the verified UCI
   Condition Monitoring of Hydraulic Systems archive.
2. **Retrospective chronological benchmark data** — the later held-out test
   partition from that same published dataset. This is not production data.
3. **Synthetic controlled drift data** — a deterministic moving-block
   resample of the reference training rows, followed by a 1.25 gain applied to
   all PS1 cycle-summary features. Its block size and random seed are included
   in the dataset identifier. This is a simulation, not an observed event.

Dataset identifiers include the UCI archive SHA-256, feature recipe version,
partition, and source cycle range. The existing feature extraction and
chronological split functions are reused. The raw archive, model artifacts,
MLflow runs, and model registry are not modified.

## Method

For each API feature, the analysis reports the two-sample Kolmogorov-Smirnov
(KS) statistic and one-dimensional Wasserstein distance as separate effect
sizes. It estimates a null distribution using moving-block bootstrap samples
from the reference training rows. Contiguous blocks are sampled with
replacement; this preserves local order within each sampled block. The
block-calibrated empirical p-values are adjusted across the 112 feature tests
using Benjamini-Hochberg (BH).

Alert status is separate from adjusted statistical significance. A feature is
flagged when its KS statistic exceeds its per-feature reference-bootstrap
99th-percentile threshold. The dashboard also displays the p-value, BH q-value,
effect sizes, and alert threshold so each decision can be inspected.

Defaults are a 60-cycle block, 999 bootstrap replicates, random seed
`20261129`, FDR alpha `0.05`, and alert quantile `0.99`. These are explicit
reproducible configuration values, not validated operating limits.

## Limitations

The UCI source represents one experimental rig, has no independent run
identifiers, and has strong serial autocorrelation. A fixed block length does
not prove stationarity or independence. Bootstrap p-values and q-values are
therefore exploratory and must not be presented as definitive evidence.
Feature correlations may also violate assumptions behind standard BH
false-discovery control. Repeated dashboard analyses are not corrected as a
single family of tests.

The retrospective benchmark is chronological UCI data, not production
telemetry. The synthetic variant is deliberately transformed data. Input
distribution drift alone does not establish model-performance degradation;
that requires trustworthy outcome labels. No live telemetry persistence or
drift-result storage is implemented in this sprint.

## Running

Install the frontend dependencies, including the direct SciPy dependency used
for Wasserstein distance:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
```

Start FastAPI and Streamlit as documented in the project README, then open
**ML monitoring** and choose either the retrospective benchmark or synthetic
controlled drift category. Select **Run drift analysis** to load and verify
the local UCI archive and calculate results. If the data is not present, run
`python scripts/setup_hydraulic_dataset.py` from the repository root.

No analysis is written to the laboratory report history, MLflow, or model
registry.
