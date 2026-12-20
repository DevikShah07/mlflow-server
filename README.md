# TraceRAG — Dockerized MLflow

Deploy one authenticated MLflow 3.18.2 server with your existing Neon PostgreSQL database and private Filebase S3 bucket (`tracerag`). No local database or artifact volume is required. The image uses Python 3.12 slim, one server worker, pinned top-level dependencies, and low-memory settings by default.

## 1. Configure the runtime secrets

Copy the example, then fill in the real values:

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Use a direct Neon connection URI with TLS enabled, and the existing Filebase access key/secret. URL-encode reserved characters in the database username and password. Use the existing admin username/password and Flask secret when moving the server; the first-start admin password does not reset an existing account. Generate a random secret for a new deployment with:

```bash
openssl rand -hex 32
```

For Docker Compose and Docker CLI compatibility, use unquoted values with URL-encoded reserved characters and strong secrets without shell metacharacters. Never commit the real .env or add runtime credentials to the Dockerfile. Filebase is configured for the private S3 service at https://s3.filebase.io, region auto, and artifact URI s3://tracerag.

## 2. Run on Linux with Docker Compose

Install Docker Engine with the Compose plugin first if needed: https://docs.docker.com/engine/install/

```bash
docker compose config --quiet
docker compose up -d --build
docker compose logs -f mlflow
```

The default host port is 5000, mapped to container PORT 10000. The host binding is loopback only, so it is safe for local development or use behind a host reverse proxy.

Check it:

```bash
curl -fsS http://127.0.0.1:5000/health
docker compose ps
docker stats --no-stream
```

Open http://127.0.0.1:5000 and enter your MLflow admin credentials. The health endpoint is public within the service; it does not verify Neon or Filebase end-to-end.

Stop or start again:

```bash
docker compose down
docker compose up -d
```

Your persisted data and user permissions reside in Neon and Filebase, not the container. Do not delete those services or their data.

## 3. Run without Compose

```bash
docker build -t tracerag-mlflow:3.18.2 .
docker run -d --name tracerag-mlflow \
  --restart unless-stopped --init \
  --env-file .env \
  -p 127.0.0.1:5000:10000 \
  tracerag-mlflow:3.18.2
docker logs -f tracerag-mlflow
```

The port mapping assumes default PORT=10000; adjust it if you change PORT.

## 4. Deploy on Render (Docker runtime)

1. Push the contents of this directory to the relevant GitHub repository. Do not push .env.
2. Create a Render Web Service with the Docker runtime, using that repository/branch.
3. Dockerfile Path: ./Dockerfile (if files are in the repository root).
4. Leave Docker Command empty, so the image's CMD is used.
5. Set Health Check Path to /health.
6. In Render Environment, enter the runtime values from .env.example; do not paste placeholder values. PORT is supplied by Render, and RENDER_EXTERNAL_HOSTNAME is detected automatically. MLFLOW_HOST_PORT is only for Compose. If using a custom domain, add it to MLFLOW_SERVER_ALLOWED_HOSTS (bare hostname, not URL).
7. Deploy. Verify logs, health and authentication before stopping any old service.

Render builds and runs the Dockerfile; a separate pip build command is not needed. You can also push the image to a registry and create a Render image-backed Web Service instead.

Docker does not raise the allocated RAM. The prior native deployment exceeded 512 MiB. This Dockerfile disables server job execution and periodic tasks and limits threads. If it still exceeds memory, choose a host with adequate RAM (2 GB is a reasonable starting point, not a guarantee), or deploy on an existing VPS with sufficient spare capacity. The paid 512 MB Render plan does not increase memory.

## 5. Host on an existing VPS

On the VPS, clone the repository, configure .env, and use Docker Compose as above. Add your public DNS hostname to MLFLOW_SERVER_ALLOWED_HOSTS (e.g. mlflow.example.com). Use a TLS-enabled host reverse proxy (Nginx/Caddy) with upstream http://127.0.0.1:5000. Do not expose the dashboard over plain HTTP: MLflow Basic Auth credentials require TLS on public networks.

Example Nginx location in an existing HTTPS virtual host:

```nginx
location / {
    proxy_pass http://127.0.0.1:5000;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_read_timeout 300s;
    client_max_body_size 100m;
}
```

Configure the domain and TLS certificate separately. Restrict the network to necessary ports. Test the resulting HTTPS URL and authentication. Avoid co-hosting on a production VPS without checking available memory and isolating secrets.

## 6. UptimeRobot

Create an HTTP monitor for https://YOUR_PUBLIC_HOST/health at the 5-minute interval. Do not provide admin credentials to the health monitor. Render Free may still sleep, restart, or exhaust its monthly limits; monitoring is not a guarantee of 24/7 availability.

## 7. Connect the RAG client

Install a compatible MLflow client:

```bash
pip install mlflow==3.18.2
```

Set these variables in your application's secret environment (not the server's public source code):

```dotenv
MLFLOW_TRACKING_URI=https://YOUR_PUBLIC_HOST
MLFLOW_TRACKING_USERNAME=admin
MLFLOW_TRACKING_PASSWORD=YOUR_EXISTING_ADMIN_PASSWORD
```

Initialize tracing:

```python
import mlflow
mlflow.set_experiment("RAG-Chatbot")
mlflow.langchain.autolog()
```

Use a restricted non-admin MLflow user for the application when possible, after an administrator grants write access to its experiment. Keep the Filebase/Neon credentials on the server; the client uploads artifacts through MLflow. Configure trace redaction as needed before logging sensitive prompts, documents or model outputs.

Run a synthetic end-to-end test from the client environment:

```bash
python smoke_test.py
```

Check that the dashboard shows a new Docker-Smoke-Test experiment, a metric, a trace and the downloadable test.txt artifact. In Filebase, verify the newly created artifact object. Existing experiments retain their original artifact locations; test with a newly created experiment to verify the current configuration.

## 8. Low-memory mode and validation

Server-side jobs and their periodic scheduler are disabled. Tracking, manual tracing, and client-driven evaluations can still be used, subject to server memory and successful end-to-end testing. Scheduled/server-side evaluation and other job-backed features are limited. Set MLFLOW_SERVER_ENABLE_JOB_EXECUTION=true and MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=true only when the host has sufficient memory and you require those features.

Local configuration tests (no credentials or MLflow installation needed):

```bash
python3 -m unittest discover -s tests -v
```

The startup unit tests and Python syntax checks were run during packaging. Docker was not available in the packaging environment, so the image build, live database/artifact operations, and runtime RAM use remain to be verified on your machine or Render.

References:
- https://render.com/docs/docker
- https://render.com/docs/health-checks
- https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/
- https://mlflow.org/docs/latest/self-hosting/security/basic-http-auth/
- https://mlflow.org/docs/latest/self-hosting/security/network/
- https://filebase.com/docs/s3-api/overview
