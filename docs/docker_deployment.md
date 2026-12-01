# Docker Compose deployment

The Compose setup runs the existing FastAPI inference service and Streamlit
application. It does not add a separate MLflow server: the frontend uses the
project's existing MLflow client and a persistent SQLite tracking store.

## Requirements

- Docker Desktop (or another Docker Engine) with Compose.
- The saved model artifact included at the path configured by
  `HYDRAULIC_MODEL_PATH`.
- The extracted UCI hydraulic dataset on the host for retrospective monitoring.

The dataset is mounted read-only and excluded from the image build context. If
it is absent, provision it with `python scripts/setup_hydraulic_dataset.py`
before starting the stack. The Compose mount defaults to
`data/inspection/uci-hydraulic-condition-monitoring/extracted`; set
`HYDRAULIC_DATA_DIR` in `.env` to use another host directory.

## Start and verify

From the repository root in PowerShell:

```powershell
Copy-Item .env.example .env
docker compose config
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info
```

Open the Streamlit application at `http://127.0.0.1:8501`. Its API URL is
`http://api:8000` on the Compose network. If API or tracking storage is
unavailable, the existing frontend clients report the service error rather
than inventing metrics. View service logs with:

```powershell
docker compose logs --tail 100 api frontend
```

Published ports bind to loopback by default. Change the bind addresses in
`.env` only when access from outside the Docker host is intended. Containers
run as a non-root user, drop Linux capabilities, disallow privilege
escalation, and use Docker's rotating `json-file` log driver. The API emits
JSON startup events for model load success/failure.

## Persistent state and MLflow compatibility

Named volumes retain:

- `reports-data`: generated PDFs, report-history SQLite, and local governance
  SQLite records.
- `mlflow-data`: the MLflow SQLite tracking/registry database.
- `mlflow-artifacts`: artifacts for runs created in the container.

These are local, single-instance volumes; SQLite is not a multi-host database.
`docker compose down` preserves them. Do not use `docker compose down -v` if
the data should be retained.

The repository's existing `mlflow.db` and `mlruns` stay untouched. Existing
artifact URIs in that database refer to a Windows host path and are not mounted
into the Linux containers. The Compose stack therefore starts a separate,
persistent MLflow store. On every frontend start, an idempotent initializer
ensures that the existing `hydraulic-condition-monitoring` experiment exists.
This creates experiment metadata only: it imports no historical runs or
registered versions and creates no metrics or artifacts. The original store
contains Windows-specific artifact URIs, so importing its history would require
a deliberate artifact-path migration and is not performed automatically.

Future genuine runs are written by the existing hydraulic comparison workflow:
it validates a saved comparison and calls `log_comparison` using the configured
`MLFLOW_TRACKING_URI`. For the Docker SQLite store, that command must run in an
environment with access to the saved comparison inputs and the same URI (for
example, inside the frontend container after those inputs are made available).
For an already-saved comparison whose model and metrics files are available
under the expected `/app/models/hydraulic/comparisons` and
`/app/metrics/hydraulic/comparisons` paths, log it without retraining with:

```powershell
docker compose exec frontend python -m src.hydraulic.mlflow_tracking `
  --comparison-id COMPARISON_ID
```

Replace `COMPARISON_ID` with the validated saved comparison ID. Compose does
not mount those comparison directories or run comparisons/training
automatically. The Experiments page distinguishes an initialized experiment
with no run records from a missing experiment.

The hydraulic model artifact is copied into the API image at the existing
configured path. The API model-loading code, model artifact, and decision
threshold are not changed. The frontend mounts the audited dataset read-only;
all generated report and governance data goes to the persistent report volume.

This deployment is intended for a single Docker host. It does not provide
authentication, encrypted transport, enterprise audit retention, or
multi-instance SQLite coordination.
