"""Run the course evaluator in resumable batches on slow hosts."""

import argparse
import os
import subprocess
import sys
import time

import httpx

from compare import run
from summarize import RESULTS, latest, question_ids


def baseline(url):
    folder = RESULTS / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    ids = question_ids()
    for start in range(0, len(ids), 3):
        batch = ids[start : start + 3]
        name = "grep_" + batch[0]
        if not latest(folder, name, batch):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()
    ids = question_ids()
    modes = [
        mode
        for mode in ("simple", "bm25", "lemma", "pairs")
        if not latest(RESULTS, mode, ids)
    ]
    batches = [ids[start : start + 3] for start in range(0, len(ids), 3)]
    if not modes and (
        latest(RESULTS, "grep", ids)
        or all(
            latest(RESULTS / "batches", "grep_" + batch[0], batch) for batch in batches
        )
    ):
        sys.exit(0)
    url = "http://127.0.0.1:11439"
    server = subprocess.Popen(
        ["ollama", "serve"],
        env=dict(
            os.environ, OLLAMA_HOST="127.0.0.1:11439", OLLAMA_CONTEXT_LENGTH="16384"
        ),
    )
    try:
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
            for mode in modes:
                run(mode, docker=args.docker)
            if not latest(RESULTS, "grep", ids):
                baseline(url)
        finally:
            proxy.terminate()
    finally:
        server.terminate()
