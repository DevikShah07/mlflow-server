"""Start an authenticated MLflow tracking server using Neon and Filebase."""
import os
import tempfile
from pathlib import Path

REQUIRED = (
    "DATABASE_URL",
    "ARTIFACT_URI",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MLFLOW_S3_ENDPOINT_URL",
    "AWS_DEFAULT_REGION",
    "MLFLOW_AUTH_ADMIN_PASSWORD",
    "MLFLOW_FLASK_SERVER_SECRET_KEY",
)


def normalize_database_url(url):
    for prefix in ("postgres://", "postgresql://", "postgresql+psycopg2://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    if url.startswith("postgresql+psycopg://"):
        return url
    raise ValueError("DATABASE_URL must be a PostgreSQL connection URI")


def allowed_hosts(env):
    hosts = ["localhost", "127.0.0.1"]
    for key in ("RENDER_EXTERNAL_HOSTNAME", "MLFLOW_SERVER_ALLOWED_HOSTS"):
        hosts.extend(host.strip() for host in env.get(key, "").split(",") if host.strip())
    if "*" in hosts:
        raise ValueError("Configure specific allowed hosts; unrestricted '*' is not permitted.")
    return ",".join(dict.fromkeys(hosts))


def server_command(env, database_url):
    port = int(env.get("PORT", "10000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    return [
        "mlflow", "server",
        "--host", "0.0.0.0",
        "--port", str(port),
        "--backend-store-uri", database_url,
        "--artifacts-destination", env["ARTIFACT_URI"],
        "--serve-artifacts",
        "--app-name", "basic-auth",
        "--workers", "1",
        "--allowed-hosts", allowed_hosts(env),
    ]


def auth_config_text(database_url):
    # ConfigParser interprets percent escapes, so double literal percent signs.
    escaped = database_url.replace("%", "%%")
    return (
        "[mlflow]\n"
        "default_permission = NO_PERMISSIONS\n"
        f"database_uri = {escaped}\n"
        "authorization_function = mlflow.server.auth:authenticate_request_basic_auth\n"
    )


def main():
    missing = [name for name in REQUIRED if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    if len(os.environ["MLFLOW_AUTH_ADMIN_PASSWORD"]) < 12:
        raise ValueError("MLFLOW_AUTH_ADMIN_PASSWORD must contain at least 12 characters")
    if not os.environ["ARTIFACT_URI"].startswith("s3://"):
        raise ValueError("ARTIFACT_URI must start with s3://")
    if not os.environ["MLFLOW_S3_ENDPOINT_URL"].startswith("https://"):
        raise ValueError("MLFLOW_S3_ENDPOINT_URL must use HTTPS")

    database_url = normalize_database_url(os.environ["DATABASE_URL"])
    command = server_command(os.environ, database_url)
    os.environ.setdefault("MLFLOW_AUTH_ADMIN_USERNAME", "admin")
    os.umask(0o077)

    # Private, ephemeral config; MLflow auth records themselves live in Neon.
    fd, name = tempfile.mkstemp(prefix="mlflow-auth-", suffix=".ini")
    os.close(fd)
    auth_config = Path(name)
    auth_config.write_text(auth_config_text(database_url), encoding="utf-8")
    os.environ["MLFLOW_AUTH_CONFIG_PATH"] = str(auth_config)

    print("[startup] Credentials present; authentication configuration generated.", flush=True)
    print("[startup] Starting MLflow on port " + os.getenv("PORT", "10000"), flush=True)
    # Do not print the command because it contains the database connection URI.
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
