# Hydraulic Concept-Drift Analysis

The ML Monitoring page contains an offline, read-only concept-drift analysis for
the saved hydraulic Random Forest. It is intentionally separate from laboratory
report generation and from Sprint 3.1 input-drift detection.

## What is compared

The retrospective analysis uses only the fixed, labelled chronological test
partition. It divides those cycles once into two contiguous, near-equal windows.
The existing training data is not used as an unbiased performance reference
because model fitting makes its scores in-sample. The validation partition was
used for model/threshold selection, so it is not treated as an unbiased
chronological comparison either.

Each window reports:

- Positive-label prevalence and nominal 95% Wilson intervals for prevalence,
  accuracy, precision, recall, and the feature-stratified label rates where
  their denominators are available.
- Accuracy, precision, recall, F1, and ROC-AUC for the saved model at the
  existing API decision threshold.
- Mean positive-class probability among each actual label class, and their
  difference as a class-conditional score-separation indicator.
- Positive-label rates above and below one fixed median cutpoint for `PS1__mean`.
  This feature is the prespecified synthetic-intervention variable, not a
  feature selected by searching for the largest retrospective difference.

These are descriptive signals, not a calibrated detector. A change in the
input distribution \(P(X)\) is assessed separately by the existing Data Drift
section. A change in label prevalence \(P(Y)\), model performance, or a single
feature-label association does not by itself establish a change in
\(P(Y|X)\). The dashboard therefore reports retrospective concept-drift status
as **INCONCLUSIVE** and does not issue a statistical alert.

The Wilson intervals assume independent Bernoulli observations. Hydraulic
cycles are temporally autocorrelated, so the intervals are nominal and do not
account for serial dependence. No p-values or alert thresholds are presented as
definitive evidence.

## Controlled synthetic relationship shift

The separate synthetic demonstration starts from a copy of the held-out test
features and labels and uses the same fixed model scores. It defines high/low
groups using the median `PS1__mean` value, then swaps an equal number of labels:
high-feature negatives become positive and low-feature positives become
negative. The default experiment changes 40% of the smaller eligible group,
chosen without replacement using seed `20261129`.

This design keeps all 112 feature values and overall class prevalence exactly
unchanged while changing the feature-label relationship. It reports the number
of flipped labels, the changed conditional rates, and model metrics before and
after the intervention. It does not modify source labels, stored dataset files,
the model, or any evaluation artifacts. The synthetic rows are not production
observations and are not written to disk or MLflow.

## Provenance and limitations

- Dataset: UCI Condition Monitoring of Hydraulic Systems, DOI `10.24432/C5CW21`.
- Positive class: label 1 (pump leakage present; original grades 1 or 2).
- The held-out test partition is excluded from model and threshold selection.
- The dataset represents one rig and has no independent run identifiers.
- Temporal autocorrelation remains despite the existing split-boundary purge.
- The test partition is limited; two windows enable descriptive comparison but
  not a reliable general-purpose concept-drift conclusion.
- The 100-cycle window support floor is a display/eligibility screen, not a
  statistical power guarantee.
- Performance changes can result from prevalence or input-distribution changes,
  sampling variability, or other factors. They do not prove \(P(Y|X)\) changed.
- Synthetic label interventions demonstrate a known artificial change only.
- Genuine production monitoring requires independent, time/run-identified
  production observations with reliable ground-truth labels.

The analysis loads the saved estimator and verified UCI data read-only. It does
not retrain the model, tune a threshold, persist telemetry, update the model
registry, or write new MLflow runs.

## Verification

From the repository root, run the focused unit and dashboard tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*concept_drift*.py" -v
```

In the Streamlit app, open **MLOps → ML Monitoring** and select **Run
retrospective concept-drift analysis**. Verify that the retrospective section
remains inconclusive, the synthetic section is clearly labelled, and no
production observations are implied.
