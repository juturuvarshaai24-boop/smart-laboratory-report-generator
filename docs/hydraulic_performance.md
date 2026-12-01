# Hydraulic model performance monitoring

## What is evaluated

The **Model Performance Monitoring** section re-evaluates the existing saved
Random Forest comparison artifact. It does not train, tune, overwrite, or
register a model. Evaluation uses the checksum-verified UCI Condition Monitoring
of Hydraulic Systems data and the existing forward chronological test
partition: cycles 1935–2205 (271 labelled samples).

The positive class is label `1`: pump leakage present (original pump grades 1
or 2). Accuracy, precision, recall, and F1 use binary classification with label
1 as positive; precision, recall, and F1 use `zero_division=0`. ROC-AUC uses
the estimator's positive-class probabilities and is unavailable if valid
probabilities or both target classes are absent. The confusion matrix is
ordered `[[TN, FP], [FN, TP]]`.

## Baseline comparison

When requested, the page compares two threshold policies for the **same saved
model on the same held-out test cycles**:

- Documented baseline: threshold `0.50`, from the saved model-comparison
  evaluation.
- Current evaluation: the API threshold selected using validation data only
  (`0.13628977735799333`).

It recomputes both metric sets and checks them against the saved
comparison artifact. Differences therefore describe the threshold-policy
change, not a new model, a time-based performance trend, or a production
degradation alert. The test partition was not used for model or threshold
selection.

The current saved artifact obtains 0.8635 accuracy, 1.0000 precision, 0.7744
recall, 0.8729 F1, and 1.0000 ROC-AUC at threshold 0.50. At the
validation-selected API threshold, the saved evaluation obtains 1.0000 for
these five metrics. Its confusion matrix changes from `[[107, 0], [37, 127]]`
to `[[107, 0], [0, 164]]`. These are retrospective results on one UCI rig, not
evidence of production behavior or generalization to independent rigs.
The source has no independent run identifiers, and features summarize a
complete labelled cycle; this is retrospective classification, not early
warning for an in-progress cycle.

## Threshold policy and history

Warning thresholds are configurable in the dashboard. Initial values of 0.90
are illustrative UI defaults, not approved SLOs or validated production alert
limits. A warning only means the current retrospective metric fell below the
selected dashboard value.

The page can read existing MLflow hydraulic comparison runs through the
project's read-only tracking client. These historical candidate runs are shown
separately from the newly calculated retrospective result. The new evaluation
is held in Streamlit session state only; it is not persisted to MLflow or a
new database.

No live labelled production outcomes are connected. Performance monitoring
requires trustworthy ground-truth labels; this project currently has no
production prediction/label persistence. Data drift results and synthetic
demonstrations remain separate from this model-performance evaluation.
