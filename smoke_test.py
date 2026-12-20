"""Run from an authenticated MLflow client environment (not the container)."""
import os
import tempfile
import uuid
from pathlib import Path
import mlflow

for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
    if not os.getenv(key):
        raise RuntimeError(f"Set {key} before running this test")

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
# A fresh experiment exercises the configured artifact destination.
mlflow.set_experiment("Docker-Smoke-Test-" + uuid.uuid4().hex[:8])
with mlflow.start_run(run_name="Docker-Smoke-Test") as run:
    mlflow.log_param("storage", "Filebase")
    mlflow.log_metric("test", 1.0)
    mlflow.log_text("Filebase artifact round trip", "test.txt")
    run_id = run.info.run_id
    print("Run ID:", run_id)

with tempfile.TemporaryDirectory() as folder:
    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="test.txt", dst_path=folder
    )
    assert Path(downloaded).read_text() == "Filebase artifact round trip"

@mlflow.trace
def example_trace(query):
    return {"query": query, "status": "ok"}

example_trace("Synthetic test query")
print("Metric and artifact round trip passed; confirm the trace in the MLflow UI.")
