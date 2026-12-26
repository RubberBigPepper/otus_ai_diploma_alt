import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


def run(name):
    env = dict(os.environ, SEARCH=name, LLM_BASE_URL="http://127.0.0.1:11500/v1")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app"], env=env)
    try:
        for _ in range(120):
            if api.poll() is not None:
                raise RuntimeError("API завершился при запуске")
            try:
                httpx.get("http://127.0.0.1:8000/openapi.json").raise_for_status()
                break
            except httpx.ConnectError:
                time.sleep(1)
        else:
            raise TimeoutError("API не готов")
        subprocess.run([sys.executable, "eval/run.py", "--name", name], check=True)
    finally:
        api.terminate()
        api.wait()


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
    results = Path("eval_results")
    for name in sys.argv[1:]:
        prior = sorted(results.glob("*.json"))
        run(name)
        latest = max(results.glob(f"*_{name}.json"))
        if prior:
            compare(
                json.loads(prior[-1].read_text(encoding="utf8")),
                json.loads(latest.read_text(encoding="utf8")),
            )
