import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

response = requests.post(
    f"{os.environ['MLFLOW_TRACKING_URI'].rstrip('/')}"
    "/gateway/mlflow/v1/chat/completions",

    auth=(
        os.environ["MLFLOW_TRACKING_USERNAME"],
        os.environ["MLFLOW_TRACKING_PASSWORD"]
    ),

    json={
        "model": os.getenv(
            "OPENROUTER_GATEWAY_ENDPOINT",
            "openrouter-lightning"
        ),
        "messages": [
            {
                "role": "user",
                "content": "Explain RAG in three sentences."
            }
        ],
        "max_tokens": 2048
    },

    timeout=120
)

print("Status:", response.status_code)
print(json.dumps(response.json(), indent=2))