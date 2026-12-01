# Hydraulic model registry and version management

The Model Registry page reads actual versions from the configured MLflow
registry. It reports MLflow version/status, model-family and comparison tags,
run ID, registry creation timestamp, MLflow alias/lifecycle state, and the
presence of the referenced model and evaluation artifacts.

## Registry versus FastAPI serving

The FastAPI application currently loads a repository-configured `.joblib`
artifact from `models/hydraulic/comparisons/<comparison-id>/<family>.joblib`.
It does not resolve an MLflow model version or alias. The dashboard identifies
the repository's configured default file and matches it to a registry version
only when the file digest, model-family tag, and comparison ID all match.

The existing FastAPI `/model-info` endpoint reports the model family and
decision threshold, but not the loaded artifact path, digest, or MLflow version.
An external or overridden deployment therefore cannot be proven to use that
repository default. The page labels the registry match as a configured default,
not confirmed remote serving. The MLflow `champion` alias does not change the
FastAPI model or threshold.

## Saved-evaluation comparison

The comparison uses existing per-candidate results stored with each registry
run. A comparison is allowed only when versions share the pinned source archive,
held-out test cycle range, sample count, class counts, evaluation type, and
exact decision threshold. The test partition must be documented as excluded
from selection. No new scores are computed and no test-set tuning is performed.

## Artifact validation and promotion

Before promotion or rollback, the service checks that:

- The MLflow version is `READY` and its source run is `FINISHED`.
- The expected model artifact and MLflow `MLmodel` descriptor exist.
- The model artifact SHA-256 matches both the registered version and run tags.
- Saved comparison metadata matches the exact ordered 112-feature FastAPI
  contract and pinned UCI archive.
- A held-out saved evaluation exists.

Validation does not deserialize the registered Joblib artifact in the dashboard.
It checks its digest, artifact paths, and the trusted saved comparison metadata
to avoid executing pickle payloads during registry browsing or promotion.
FastAPI itself still loads its configured Joblib artifact as before.

Promotion and rollback require typing the exact confirmation (`PROMOTE <n>` or
`ROLLBACK <n>`) and clicking the corresponding action. These operations set
the MLflow `champion` alias; they do not deploy, restart, or change the model
served by FastAPI.

## Audit history and limitations

Successful alias changes are recorded in an append-only SQLite event table at
`reports/hydraulic/model_registry_audit.sqlite3`. Each event includes UTC time,
the Streamlit process's OS account, action, selected and previous champion
versions, run ID, artifact digest, and a SHA-256 chain link. History reads
verify that chain; it can detect accidental or unsophisticated alteration but
is not tamper-proof against a privileged administrator. Without an external
anchor, deletion of the final events in the chain cannot be detected.

The Governance workflow uses the same SQLite file for approval requests and a
separate general event chain. New promotion and rollback actions are mirrored
into that chain in the same SQLite transaction as the existing alias audit
record. Older registry actions remain verifiable in their original chain and
are shown with a stable reference derived from their sequence and event hash.
See the [model governance guide](model_governance.md) for approval and
application-level authorization behavior.

This local audit file is not shared durable storage and is not sufficient for
multi-instance production governance. The app does not authenticate users;
the recorded actor is not a verified identity. Before production use, provide
durable shared storage, access control, backups, and centralized audit
retention.

The current FastAPI process does not report its loaded model digest/version,
and registry alias changes do not update it. Confirm the deployment host's
`HYDRAULIC_MODEL_PATH` and runtime configuration independently.

## Manual verification

1. Open **MLOps → Model registry** and confirm the version list is populated
   from the configured MLflow store.
2. Verify the repository default API artifact is displayed separately from
   the latest registered version and the `champion` alias.
3. If at least two versions exist, compare them using a common saved test
   partition and threshold.
4. Validate a version before promotion. Type the exact confirmation text and
   click the action button to change the MLflow alias.
5. Confirm the audit history records the actor, old/new alias values, run ID,
   digest, and event hash.
6. Verify FastAPI's configured model path and threshold remain unchanged;
   alias promotion does not deploy a model.

Focused checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*model_registry*.py" -v
```
