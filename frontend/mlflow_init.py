"""Initialize Docker's MLflow store with the hydraulic experiment definition."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from src.hydraulic.mlflow_tracking import (
    DEFAULT_TRACKING_ENV,
    EXPERIMENT_NAME,
    initialize_hydraulic_tracking_store,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    tracking_uri = os.environ.get(DEFAULT_TRACKING_ENV)
    if not tracking_uri:
        print(
            f"WARNING: {DEFAULT_TRACKING_ENV} is not set; skipping Docker "
            "MLflow initialization to avoid modifying the repository-local "
            "tracking database.",
            file=sys.stderr,
            flush=True,
        )
        return

    try:
        experiment_id = initialize_hydraulic_tracking_store(
            PROJECT_ROOT,
            tracking_uri=tracking_uri,
        )
    except RuntimeError as exc:
        print(
            f"WARNING: {exc}. Streamlit will start; tracking pages will "
            "report the store error.",
            file=sys.stderr,
            flush=True,
        )
        return

    print(
        f"Hydraulic MLflow experiment {EXPERIMENT_NAME!r} is available "
        f"(id {experiment_id}); no runs or model versions were created.",
        flush=True,
    )


if __name__ == "__main__":
    main()
