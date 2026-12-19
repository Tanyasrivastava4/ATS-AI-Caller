"""Phase 0 Step 1 health check: verifies PostgreSQL, Redis, MinIO, and Ollama."""

import os
import time
import httpx
import psycopg
import redis
from dotenv import load_dotenv
from minio import Minio

load_dotenv()


def check_postgres() -> None:
    dsn = os.environ["DATABASE_URL"]
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            row = cur.fetchone()
    print(f"[OK] PostgreSQL connected -> {row[0][:45]}...")


def check_redis() -> None:
    r = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    pong = r.ping()
    print(f"[OK] Redis connected -> PING={pong}")


def check_minio() -> None:
    client = Minio(
        os.environ["MINIO_ENDPOINT"],
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=os.environ.get("MINIO_SECURE", "false").lower() == "true",
    )
    bucket = os.environ.get("MINIO_BUCKET", "recordings")
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
        print(f"[OK] MinIO connected -> created private bucket '{bucket}'")
    else:
        print(f"[OK] MinIO connected -> bucket '{bucket}' exists")


def check_ollama() -> None:
    base_url = os.environ["OLLAMA_BASE_URL"]
    model = os.environ["OLLAMA_MODEL"]
    t0 = time.perf_counter()
    resp = httpx.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "prompt": "Reply with exactly one word: READY",
            "stream": False,
            "keep_alive": -1,
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    elapsed = time.perf_counter() - t0
    text = resp.json().get("response", "").strip()
    print(f"[OK] Ollama '{model}' replied in {elapsed:.2f}s -> {text!r}")


if __name__ == "__main__":
    check_postgres()
    check_redis()
    check_minio()
    check_ollama()
    print("\nPhase 0 Step 1 infrastructure checks PASSED.")
