"""Measure how accurate the Copilot is: run each question, compare its result to a hand-written 'golden' SQL.

A question counts as correct when the generated query returns the same values as the golden query
(row order and column names ignored; numbers compared to 2 decimals).

Usage:   python -m benchmark.run_benchmark --provider openai
Output:  accuracy %, plus benchmark/results.csv listing every question, pass/fail and the SQL used.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile

import pandas as pd

from copilot import Copilot
from copilot.db import build_database, open_readonly
from copilot.llm import OpenAICompatibleLLM

HERE = os.path.dirname(__file__)


def _normalise(df: pd.DataFrame) -> list[tuple]:
    rows = []
    for row in df.itertuples(index=False):
        rows.append(tuple(round(v, 2) if isinstance(v, float) else v for v in row))
    return sorted(rows, key=lambda r: tuple(str(x) for x in r))


def same_result(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and _normalise(a) == _normalise(b)


def run(copilot: Copilot, golden: list[dict], db_path: str) -> pd.DataFrame:
    report = []
    for item in golden:
        res = copilot.ask(item["question"], narrate=False)
        copilot._history.clear()  # judge every question on its own, with no conversational help
        with open_readonly(db_path) as conn:
            expected = pd.read_sql_query(item["sql"], conn)
        passed = bool(res.ok and res.df is not None and same_result(res.df, expected))
        report.append({
            "question": item["question"], "passed": passed, "attempts": res.attempts,
            "generated_sql": res.sql, "error": res.error,
        })
        print(("PASS" if passed else "FAIL"), "-", item["question"])
    return pd.DataFrame(report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "gemini"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--csv", default=os.path.join(HERE, "..", "sample_data", "sample_sales.csv"))
    args = ap.parse_args()

    db_path = os.path.join(tempfile.mkdtemp(), "bench.db")
    table = build_database(pd.read_csv(args.csv), db_path, "sales")
    llm = OpenAICompatibleLLM(args.provider, model=args.model)
    with open(os.path.join(HERE, "golden_questions.json")) as f:
        golden = json.load(f)

    report = run(Copilot(llm, db_path, table), golden, db_path)
    report.to_csv(os.path.join(HERE, "results.csv"), index=False)
    acc = report["passed"].mean() * 100
    first_try = ((report["passed"]) & (report["attempts"] == 1)).mean() * 100
    print(f"\nAccuracy: {acc:.0f}% ({report['passed'].sum()}/{len(report)}) | first-attempt accuracy: {first_try:.0f}%")


if __name__ == "__main__":
    main()
