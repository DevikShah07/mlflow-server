import os
import requests
from dotenv import load_dotenv

load_dotenv()

response = requests.post(
    f"{os.environ['MLFLOW_TRACKING_URI'].rstrip('/')}"
    "/gateway/mlflow/v1/chat/completions",
    auth=(
        os.environ["MLFLOW_TRACKING_USERNAME"],
        os.environ["MLFLOW_TRACKING_PASSWORD"],
    ),
    json={
        "model": "groq-gpt-oss-20b",
        "messages": [
            {
                "role": "user",
                "content": "Explain RAG in two sentences."
            }
        ],
        "max_tokens": 200
    },
    timeout=60
)

response.raise_for_status()

result = response.json()

print(result["choices"][0]["message"]["content"])
print("Usage:", result.get("usage"))