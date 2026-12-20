import os
import requests
from dotenv import load_dotenv

load_dotenv()

url = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
username = os.environ["MLFLOW_TRACKING_USERNAME"]
password = os.environ["MLFLOW_TRACKING_PASSWORD"]
groq_key = os.environ["GROQ_API_KEY"]

response = requests.post(
    f"{url}/api/3.0/mlflow/gateway/secrets/create",
    auth=(username, password),
    json={
        "secret_name": "TraceRAG-Groq",
        "provider": "groq",
        "secret_value": {
            "api_key": groq_key
        }
    },
    timeout=60
)

print("Status:", response.status_code)

if response.ok:
    print("API key created successfully!")
else:
    print(
        response.text
        .replace(groq_key, "[REDACTED]")
        .replace(password, "[REDACTED]")
    )