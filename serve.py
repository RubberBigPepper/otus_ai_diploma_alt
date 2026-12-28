import argparse
import os
from pathlib import Path

import uvicorn


def main():
    parser = argparse.ArgumentParser(
        description="Запустить веб-интерфейс RAG без Docker."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.getenv("API_PORT", "8000"))
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    print(f"Веб-интерфейс: http://localhost:{args.port}/", flush=True)
    uvicorn.run("app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
