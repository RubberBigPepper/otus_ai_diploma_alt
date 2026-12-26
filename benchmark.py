"""Run the course evaluator in resumable batches on slow hosts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx

from compare import run


def baseline(url):
    folder = Path("eval_results/batches")
    folder.mkdir(parents=True, exist_ok=True)
    ids = [
        json.loads(line)["id"]
        for line in Path("questions.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    for start in range(0, len(ids), 3):
        batch = ids[start : start + 3]
        name = "grep_" + batch[0]
        for result in folder.glob(f"*_{name}.json"):
            rows = json.loads(result.read_text(encoding="utf8"))["rows"]
            if [r["id"] for r in rows] == batch and not any(r["error"] for r in rows):
                break
        else:
            subprocess.run(
                [
                    sys.executable,
                    "eval/run.py",
                    "--baseline",
                    "--ollama",
                    url,
                    "--only",
                    ",".join(batch),
                    "--name",
                    name,
                    "--out",
                    str(folder),
                ],
                check=True,
            )


if __name__ == "__main__":
    url = "http://127.0.0.1:11439"
    server = subprocess.Popen(
        ["ollama", "serve"],
        env=dict(
            os.environ, OLLAMA_HOST="127.0.0.1:11439", OLLAMA_CONTEXT_LENGTH="16384"
        ),
    )
    try:
        import time

        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError("Ollama failed to start")
            try:
                httpx.get(url + "/api/version", timeout=30).raise_for_status()
                break
            except httpx.TransportError:
                time.sleep(1)
        else:
            raise TimeoutError("Ollama unavailable")
        proxy = subprocess.Popen([sys.executable, "eval/proxy.py", "--ollama", url])
        try:
            for _ in range(30):
                if proxy.poll() is not None:
                    raise RuntimeError("Proxy failed to start")
                try:
                    httpx.get("http://127.0.0.1:11500/_stats").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(1)
            else:
                raise TimeoutError("Proxy unavailable")
            for mode in ["lemma", "simple", "bm25", "pairs"]:
                run(mode)
            baseline(url)
        finally:
            proxy.terminate()
    finally:
        server.terminate()
