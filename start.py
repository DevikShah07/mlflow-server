import os
from pathlib import Path

database_url = os.environ["DATABASE_URL"]

# Normalize PostgreSQL connection URL
database_url = os.environ["DATABASE_URL"]

database_url = database_url.replace(
    "postgres://", "postgresql+psycopg://", 1
)

database_url = database_url.replace(
    "postgresql://", "postgresql+psycopg://", 1
)
# Configure persistent authentication storage
os.umask(0o077)

auth_config = Path("/tmp/mlflow_auth.ini")

auth_config.write_text(
    f"""[mlflow]
default_permission = NO_PERMISSIONS
database_uri = {database_url.replace('%', '%%')}
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
"""
)

os.environ["MLFLOW_AUTH_CONFIG_PATH"] = str(auth_config)

# Start MLflow
os.execvp(
    "mlflow",
    [
        "mlflow", "server",
        "--host", "0.0.0.0",
        "--port", os.environ.get("PORT", "10000"),
        "--backend-store-uri", database_url,
        "--artifacts-destination", os.environ["ARTIFACT_URI"],
        "--serve-artifacts",
        "--app-name", "basic-auth",
        "--workers", "1",
        "--allowed-hosts",
        os.environ["RENDER_EXTERNAL_HOSTNAME"],
    ]
)