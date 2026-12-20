import os
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
USERNAME = os.environ["MLFLOW_TRACKING_USERNAME"]
PASSWORD = os.environ["MLFLOW_TRACKING_PASSWORD"]

session = requests.Session()
session.auth = (USERNAME, PASSWORD)

API_URL = f"{BASE_URL}/api/3.0/mlflow/gateway"

MODELS = [
    # Groq
    ("groq-gpt-oss-20b", "groq", "openai/gpt-oss-20b"),
    ("groq-gpt-oss-120b", "groq", "openai/gpt-oss-120b"),
    ("groq-qwen-27b", "groq", "qwen/qwen3.8-27b"),

    # OpenRouter
    ("openrouter-lightning", "openrouter",
     "nvidia/nemotron-3.5-lightning:free"),

    ("openrouter-super", "openrouter",
     "nvidia/nemotron-3.5-super-vl:free"),

    ("openrouter-ultra", "openrouter",
     "nvidia/nemotron-3-ultra-550b-a55b:free"),

    ("openrouter-free", "openrouter", "openrouter/free"),
]

SECRET_NAMES = {
    "groq": "TraceRAG-Groq",
    "openrouter": "TraceRAG-OpenRouter",
}


def request(method, path, payload=None):
    response = session.request(
        method,
        f"{API_URL}/{path}",
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


# Get previously registered API keys
secrets = request("GET", "secrets/list").get("secrets", [])

secret_ids = {
    item["secret_name"]: item["secret_id"]
    for item in secrets
}

# Retrieve existing model definitions
existing_models = {
    item["name"]: item["model_definition_id"]
    for item in request(
        "GET", "model-definitions/list"
    ).get("model_definitions", [])
}

# Retrieve existing endpoints
existing_endpoints = {
    item["name"]
    for item in request(
        "GET", "endpoints/list"
    ).get("endpoints", [])
}

for endpoint_name, provider, model_name in MODELS:
    try:
        secret_id = secret_ids.get(SECRET_NAMES[provider])

        if not secret_id:
            print(f"Missing API key for {provider}")
            continue

        # Create model definition
        if endpoint_name in existing_models:
            model_id = existing_models[endpoint_name]
        else:
            result = request(
                "POST",
                "model-definitions/create",
                {
                    "name": endpoint_name,
                    "provider": provider,
                    "model_name": model_name,
                    "secret_id": secret_id,
                }
            )

            model_id = result["model_definition"][
                "model_definition_id"
            ]

        # Avoid duplicate endpoints
        if endpoint_name in existing_endpoints:
            print(f"[SKIPPED] {endpoint_name} already exists")
            continue

        # Create endpoint with usage tracking
        request(
            "POST",
            "endpoints/create",
            {
                "name": endpoint_name,
                "usage_tracking": True,
                "model_configs": [
                    {
                        "model_definition_id": model_id,
                        "linkage_type": "PRIMARY",
                        "weight": 1.0,
                    }
                ],
            },
        )

        print(f"[SUCCESS] {endpoint_name}")

    except requests.RequestException as e:
        print(f"[FAILED] {endpoint_name}: {e}")