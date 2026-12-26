"""Summarize complete course-evaluator runs without altering raw results."""

import argparse
import json
import statistics
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

RESULTS = Path("eval_results")


def question_ids():
    return [
        json.loads(line)["id"]
        for line in Path("questions.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def latest(folder, name, ids):
    for path in sorted(folder.glob(f"*_{name}.json"), reverse=True):
        result = json.loads(path.read_text(encoding="utf8"))
        rows = result["rows"]
        if [row["id"] for row in rows] != ids or any(row["error"] for row in rows):
            continue
        if result["model"] == "qwen3:8b" and result["summary"]["tokens"] > 0:
            return result
    return None


def summarize():
    ids = question_ids()
    print("| Прогон | Поиск, % | Верные ответы, % | Медиана, с | Токены / вопрос |")
    print("|---|---:|---:|---:|---:|")
    runs = {}
    for name in ("simple", "bm25", "lemma", "pairs"):
        result = latest(RESULTS, name, ids)
        if result:
            runs[name] = result["rows"]
            summary = result["summary"]
            print(
                f"| {name} | {summary['search']} | {summary['correct']} | {summary['seconds']} | {summary['tokens']} |"
            )
        else:
            print(f"| {name} | — | — | — | — |")

    grep = latest(RESULTS, "grep", ids)
    if grep:
        rows = grep["rows"]
        tokens = grep["summary"]["tokens"]
    else:
        batches = [ids[start : start + 3] for start in range(0, len(ids), 3)]
        parts = [
            latest(RESULTS / "batches", "grep_" + batch[0], batch) for batch in batches
        ]
        rows = [row for part in parts if part for row in part["rows"]]
        tokens = round(
            sum(part["summary"]["tokens"] * len(part["rows"]) for part in parts if part)
            / len(ids)
        )

    if len(rows) == len(ids):
        correct = 100 * sum(row["ok"] for row in rows) / len(rows)
        median = statistics.median(row["seconds"] for row in rows)
        print(f"| grep | — | {correct:.0f} | {median:.1f} | {tokens} |")
    else:
        print(f"| grep ({len(rows)}/{len(ids)}) | — | — | — | — |")

    if "lemma" in runs:
        print(
            "\nСопоставление верных ответов по ID (только вопросы, проверенные обоими методами):"
        )
        lemma = {row["id"]: row["ok"] for row in runs["lemma"]}
        for name, other in {**runs, "grep": rows}.items():
            if name == "lemma":
                continue
            better = [row["id"] for row in other if lemma[row["id"]] and not row["ok"]]
            worse = [row["id"] for row in other if not lemma[row["id"]] and row["ok"]]
            print(
                f"lemma против {name}: лучше {', '.join(better) or '—'}; хуже {', '.join(worse) or '—'}"
            )

    return len(rows) == len(ids) and len(runs) == 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        action="store_true",
        help="Обновить сводку в REPORT.md; код 1, если есть незавершённые прогоны",
    )
    args = parser.parse_args()
    output = StringIO()
    with redirect_stdout(output):
        complete = summarize()
    text = output.getvalue()
    print(text, end="")
    if args.report:
        report = Path("REPORT.md")
        start = "<!-- evaluation:start -->"
        end = "<!-- evaluation:end -->"
        before, rest = report.read_text(encoding="utf8").split(start, 1)
        _, after = rest.split(end, 1)
        report.write_text(f"{before}{start}\n\n{text}\n{end}{after}", encoding="utf8")
        if not complete:
            raise SystemExit(1)
