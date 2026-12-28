import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


def run(name, *, docker=False):
    host = "host.docker.internal" if docker else "127.0.0.1"
    env = dict(
        os.environ,
        SEARCH=name,
        LLM_BASE_URL=f"http://{host}:11500/v1",
        RAG_MAX_ATTEMPTS="1",
        RAG_CORRECT_TYPOS="0",
        RAG_DECOMPOSE="0",
        RAG_ORIGINAL_PROMPT="1",
    )
    compose = ["docker", "compose", "-p", "rag-eval"]
    port = "18002" if docker else "8000"
    url = f"http://127.0.0.1:{port}"
    api = None
    compose_started = False
    try:
        if docker:
            # The proxy must already run on the host for the warmup request.
            httpx.get("http://127.0.0.1:11500/_stats").raise_for_status()
            env["API_PORT"] = port
            compose_started = True
            subprocess.run([*compose, "up", "-d", "--build"], env=env, check=True)
        else:
            api = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app:app"], env=env
            )
        for _ in range(120):
            if api is not None and api.poll() is not None:
                raise RuntimeError("API завершился при запуске")
            try:
                httpx.get(f"{url}/openapi.json").raise_for_status()
                break
            except httpx.ConnectError:
                time.sleep(1)
        else:
            raise TimeoutError("API не готов")
        subprocess.run(
            [sys.executable, "eval/run.py", "--name", name, "--url", f"{url}/ask"],
            check=True,
        )
    finally:
        if api is not None:
            api.terminate()
            api.wait()
        elif compose_started:
            subprocess.run([*compose, "down"], env=env, check=False)


def compare(previous, current):
    print(current["name"], current["summary"])
    old = {row["id"]: row for row in previous["rows"]}
    for row in current["rows"]:
        before = old.get(row["id"])
        if before and (before["ok"], before["search"]) != (row["ok"], row["search"]):
            print(
                row["id"],
                before["ok"],
                "->",
                row["ok"],
                before["search"],
                "->",
                row["search"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Запускать API через Docker Compose на порту 18002",
    )
    parser.add_argument(
        "names", nargs="+", choices=["simple", "bm25", "lemma", "pairs"]
    )
    args = parser.parse_args()
    results = Path("eval_results")
    for name in args.names:
        prior = sorted(results.glob("*.json"))
        run(name, docker=args.docker)
        latest = max(results.glob(f"*_{name}.json"))
        if prior:
            compare(
                json.loads(prior[-1].read_text(encoding="utf8")),
                json.loads(latest.read_text(encoding="utf8")),
            )
