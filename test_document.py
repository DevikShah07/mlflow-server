"""TraceRAG end-to-end smoke test. Use only non-confidential test documents.

Usage:
    python test_document.py
    python test_document.py example.pdf --question "What does this document explain?"
    python test_document.py example.docx --question "Summarize the document"
"""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import time
import uuid

from dotenv import load_dotenv

load_dotenv()
# A smoke test should try to write traces before the process exits.
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

import mlflow
import requests

SAMPLE = """TraceRAG is a test retrieval-augmented generation application.
Its tracking server is hosted on Fly.io. MLflow records experiments, metrics,
and traces. Neon PostgreSQL stores tracking metadata, while a private Filebase
S3 bucket named tracerag stores artifacts. Pinecone provides integrated text
embeddings using multilingual-e5-large. The AI Gateway can route requests
to Groq and OpenRouter. This is synthetic documentation for testing only.
"""


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@mlflow.trace(name="extract_document")
def extract_document(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    elif suffix == ".docx":
        from docx import Document
        text = "\n".join(p.text for p in Document(path).paragraphs)
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
    else:
        raise ValueError("Supported formats: PDF, DOCX, TXT and MD")
    if not text.strip():
        raise ValueError("No extractable text. Scanned PDFs need OCR before testing.")
    return text


@mlflow.trace(name="chunk_document")
def chunk_document(text):
    # Deliberately small, bounded smoke-test chunks, not production semantic chunking.
    text = " ".join(text.split())
    size, overlap, max_chunks = 1000, 100, 20
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start:start + size])
        if start + size >= len(text) or len(chunks) == max_chunks:
            break
    return chunks


@mlflow.trace(name="verify_artifact_storage")
def verify_artifact_storage(path, run_id):
    source = Path(path)
    mlflow.log_artifact(str(source), artifact_path="documents")
    artifact_uri = mlflow.get_artifact_uri()
    if not artifact_uri.startswith("mlflow-artifacts:"):
        print("[WARN] Run artifact URI is not the default proxied URI:", artifact_uri)
    with tempfile.TemporaryDirectory() as folder:
        result = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=f"documents/{source.name}",
            dst_path=folder,
        )
        if file_hash(source) != file_hash(result):
            raise RuntimeError("Downloaded document SHA-256 does not match original")
    return {"artifact_uri": artifact_uri, "sha256_verified": True}


@mlflow.trace(name="pinecone_upsert_and_search")
def pinecone_upsert_and_search(chunks, question, namespace):
    from pinecone import Pinecone

    index_name = os.environ["PINECONE_INDEX_NAME"]
    text_field = os.getenv("PINECONE_TEXT_FIELD", "chunk_text")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    # New and previous Python client interfaces.
    index = pc.index(index_name) if hasattr(pc, "index") else pc.Index(index_name)
    records = [
        {"_id": f"chunk-{i:03d}", text_field: chunk}
        for i, chunk in enumerate(chunks)
    ]
    index.upsert_records(namespace=namespace, records=records)
    print(f"[PASS] Pinecone submitted {len(records)} records to {namespace}")
    # Pinecone upserts are eventually consistent, so retry search a few times.
    for _ in range(6):
        time.sleep(3)
        try:
            result = index.search(
                namespace=namespace, top_k=3, inputs={"text": question},
                fields=[text_field]
            )
        except TypeError:
            # Older SDKs take a search query object instead.
            result = index.search(
                namespace=namespace,
                query={"inputs": {"text": question}, "top_k": 3},
                fields=[text_field]
            )
        result_data = result["result"] if isinstance(result, dict) else result.result
        hits = result_data["hits"] if isinstance(result_data, dict) else result_data.hits
        if hits:
            retrieved = []
            for hit in hits:
                fields = hit["fields"] if isinstance(hit, dict) else hit.fields
                score = hit.get("_score", hit.get("score")) if isinstance(hit, dict) else hit.score
                retrieved.append({"text": fields[text_field], "score": float(score)})
            return retrieved
    raise RuntimeError("Pinecone returned no hits; check index field mapping and indexing latency")


@mlflow.trace(name="gateway_model_call", span_type="LLM")
def gateway_model_call(endpoint, question, context):
    base = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
    max_tokens = int(os.getenv("GATEWAY_MAX_TOKENS", "2048"))
    if max_tokens <= 0:
        raise ValueError("GATEWAY_MAX_TOKENS must be a positive integer")
    started = time.perf_counter()
    response = requests.post(
        f"{base}/gateway/mlflow/v1/chat/completions",
        auth=(os.environ["MLFLOW_TRACKING_USERNAME"],
              os.environ["MLFLOW_TRACKING_PASSWORD"]),
        json={
            "model": endpoint,
            "messages": [
                {"role": "system", "content": "Answer using only the supplied document context. If insufficient, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content")
    return {
        "endpoint": endpoint,
        "model": data.get("model", endpoint),
        "provider": data.get("provider"),
        "http_status": response.status_code,
        "max_tokens": max_tokens,
        "finish_reason": choice.get("finish_reason"),
        "answer": content if isinstance(content, str) else "",
        "usage": data.get("usage") or {},
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def log_gateway_metrics(provider, result):
    """Log metrics only when the provider reports numeric values."""
    mlflow.log_metric(f"{provider}_latency_ms", result["latency_ms"])
    usage = result["usage"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        value = usage.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            mlflow.log_metric(f"{provider}_{key}", value)
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens")
    if isinstance(reasoning, (int, float)) and not isinstance(reasoning, bool):
        mlflow.log_metric(f"{provider}_reasoning_tokens", reasoning)


@mlflow.trace(name="document_smoke_test")
def run_pipeline(path, question, run_id, namespace):
    # Check storage first; no model or vector calls if it fails.
    artifact = verify_artifact_storage(path, run_id)
    print("[PASS] Original document uploaded, downloaded and SHA-256 verified")
    mlflow.log_metric("artifact_roundtrip_pass", 1)
    mlflow.log_param("artifact_uri", artifact["artifact_uri"])

    text = extract_document(path)
    chunks = chunk_document(text)
    mlflow.log_metric("document_characters", len(text))
    mlflow.log_metric("test_chunk_count", len(chunks))
    mlflow.log_dict({"chunks": chunks}, "documents/test_chunks.json")
    print(f"[PASS] Extracted {len(text)} characters; prepared {len(chunks)} test chunks")

    if os.getenv("PINECONE_INDEX_NAME"):
        if not os.getenv("PINECONE_API_KEY"):
            raise RuntimeError("PINECONE_API_KEY is required when PINECONE_INDEX_NAME is set")
        retrieved = pinecone_upsert_and_search(chunks, question, namespace)
        mlflow.log_metric("retrieved_count", len(retrieved))
        mlflow.log_dict({"hits": retrieved}, "retrieval/hits.json")
        print(f"[PASS] Pinecone retrieved {len(retrieved)} chunks")
        context = "\n\n".join(item["text"] for item in retrieved)
        mlflow.log_param("retrieval_mode", "pinecone_integrated_embedding")
    else:
        # Optional storage/gateway-only test without a Pinecone index.
        context = "\n\n".join(chunks[:3])
        mlflow.log_param("retrieval_mode", "local_test_chunks")
        print("[SKIP] Pinecone: set PINECONE_INDEX_NAME to enable upsert/search")

    results = {}
    endpoints = {
        "groq": os.getenv("GROQ_GATEWAY_ENDPOINT", "groq-gpt-oss-20b"),
        "openrouter": os.getenv("OPENROUTER_GATEWAY_ENDPOINT", "openrouter-lightning"),
    }
    for provider, endpoint in endpoints.items():
        try:
            result = gateway_model_call(endpoint, question, context)
            results[provider] = result
            log_gateway_metrics(provider, result)
            mlflow.log_param(f"{provider}_model", result["model"])
            mlflow.log_param(f"{provider}_finish_reason", result["finish_reason"] or "unknown")
            if not result["answer"].strip():
                result["error"] = (
                    "Model returned no answer text "
                    f"(finish_reason={result['finish_reason']}, "
                    f"max_tokens={result['max_tokens']})"
                )
                mlflow.log_metric(f"{provider}_answer_pass", 0)
                print(f"[FAIL] {provider}: {result['error']}")
                continue
            mlflow.log_metric(f"{provider}_answer_pass", 1)
            print(f"[PASS] {provider}: {result['answer'][:300]}")
            print(f"       Model: {result['model']} | Finish: {result['finish_reason']}")
            print(f"       Latency: {result['latency_ms']:.2f} ms | Usage: {result['usage']}")
            if result["finish_reason"] == "length":
                print(f"[WARN] {provider}: answer reached its token limit and may be truncated")
        except (requests.RequestException, KeyError, IndexError, ValueError, RuntimeError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            result = results.setdefault(provider, {})
            result.update({"error": str(error), "http_status": status or result.get("http_status")})
            mlflow.log_metric(f"{provider}_answer_pass", 0)
            print(f"[FAIL] {provider}: {error}")

    mlflow.log_dict(results, "results/model_results.json")
    if any("error" in result for result in results.values()):
        raise RuntimeError("One or more Gateway calls failed; check the results artifact and traces.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", nargs="?", help="Path to a small PDF, DOCX, TXT or MD")
    parser.add_argument("--question", default="Summarize the document and list its key facts.")
    args = parser.parse_args()

    required = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))

    with tempfile.TemporaryDirectory() as tmp:
        if args.document:
            source = Path(args.document).resolve(strict=True)
        else:
            source = Path(tmp) / "tracerag_sample.txt"
            source.write_text(SAMPLE, encoding="utf-8")
        if not source.is_file() or source.stat().st_size > 5 * 1024 * 1024:
            raise ValueError("Choose a regular non-confidential test file no larger than 5 MiB")

        test_id = uuid.uuid4().hex[:12]
        experiment = f"TraceRAG-Smoke-Test-{test_id}"
        namespace = f"tracerag-smoke-{test_id}"

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(experiment)
        print("Experiment:", experiment)
        with mlflow.start_run(run_name="Document-Smoke-Test") as run:
            print("Run ID:", run.info.run_id)
            mlflow.log_params({
                "document_name": source.name,
                "test_namespace": namespace,
                "question": args.question,
                "gateway_max_tokens": os.getenv("GATEWAY_MAX_TOKENS", "2048"),
            })
            run_pipeline(str(source), args.question, run.info.run_id, namespace)
        print("[PASS] Document smoke test finished; verify traces in the MLflow UI.")


if __name__ == "__main__":
    main()
