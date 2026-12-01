"""Text-to-SQL engine: question -> SQL -> validate -> run -> (self-correct) -> chart + insight."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from .db import describe_schema, open_readonly
from .guard import GuardError, extract_sql, validate
from .llm import LLMClient

SQL_SYSTEM = """You are a senior data analyst who writes SQLite SQL.
Rules:
- Use ONLY the table and columns in the schema below. Never invent columns.
- Output exactly ONE read-only SELECT query. No explanation, no comments, no semicolons.
- Dates are stored as 'YYYY-MM-DD' text: use strftime('%Y', col), strftime('%Y-%m', col), etc.
- Give computed columns clear aliases (e.g. total_sales, profit_margin_pct).
- For "top N" questions use ORDER BY ... DESC LIMIT N. Round money/percentages to 2 decimals.
- Profit margin = SUM(profit) / SUM(sales), never an average of row-level ratios.

{schema}
"""

FIX_PROMPT = """The previous query failed.
Question: {question}
Previous SQL:
{sql}
Error: {error}
Return a corrected single SELECT query only."""

INSIGHT_SYSTEM = """You are a business analyst briefing a manager. Given a question and the query result,
write 2-3 plain-English sentences: the direct answer first, then one notable pattern or caveat.
Use ONLY numbers that appear in the result. Do not speculate about causes. No bullet points."""


@dataclass
class Result:
    question: str
    sql: str = ""
    df: pd.DataFrame | None = None
    insight: str = ""
    chart: tuple[str, str, str] | None = None  # (kind, x, y)
    attempts: int = 1
    error: str = ""
    history_note: str = field(default="", repr=False)

    @property
    def ok(self) -> bool:
        return not self.error


def suggest_chart(df: pd.DataFrame) -> tuple[str, str, str] | None:
    """Pick a sensible chart from the result's shape: line for time series, bar for categories."""
    if df is None or df.empty or df.shape[1] < 2 or len(df) < 2:
        return None
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    other = [c for c in df.columns if c not in num_cols]
    if not num_cols:
        return None
    y = num_cols[-1]
    x = other[0] if other else df.columns[0]
    time_like = any(k in x.lower() for k in ("date", "month", "year", "quarter", "week", "day"))
    if time_like:
        return ("line", x, y)
    if len(df) <= 40:
        return ("bar", x, y)
    return None


class Copilot:
    def __init__(self, llm: LLMClient, db_path: str, table: str, max_retries: int = 2):
        self.llm = llm
        self.db_path = db_path
        self.table = table
        self.max_retries = max_retries
        with open_readonly(db_path) as conn:
            self.schema = describe_schema(conn, table)
        self._history: list[tuple[str, str]] = []  # (question, sql) for follow-up questions

    def _prompt(self, question: str) -> str:
        if not self._history:
            return question
        recent = "\n".join(f"Q: {q}\nSQL: {s}" for q, s in self._history[-3:])
        return f"Earlier in this conversation:\n{recent}\n\nNew question (may refer to the above): {question}"

    def _run(self, sql: str) -> tuple[str, pd.DataFrame]:
        safe = validate(sql)
        with open_readonly(self.db_path) as conn:
            return safe, pd.read_sql_query(safe, conn)

    def ask(self, question: str, narrate: bool = True) -> Result:
        system = SQL_SYSTEM.format(schema=self.schema)
        res = Result(question=question)
        sql = extract_sql(self.llm.complete(system, self._prompt(question)))
        last_error = ""
        for attempt in range(1, self.max_retries + 2):
            res.attempts = attempt
            res.sql = sql
            try:
                _, df = self._run(sql)  # keep the analyst-readable SQL, not the row-capped wrapper
                res.sql, res.df = extract_sql(sql).rstrip(";"), df
                last_error = ""
                break
            except (GuardError, sqlite3.Error, pd.errors.DatabaseError) as e:
                last_error = str(e)
                if attempt > self.max_retries:
                    break
                fix = FIX_PROMPT.format(question=question, sql=sql, error=last_error)
                sql = extract_sql(self.llm.complete(system, fix))  # self-correction loop
        if last_error:
            res.error = f"Could not produce a valid query: {last_error}"
            return res

        res.chart = suggest_chart(res.df)
        if narrate:
            sample = res.df.head(20).to_csv(index=False)
            res.insight = self.llm.complete(INSIGHT_SYSTEM, f"Question: {question}\nResult (CSV):\n{sample}").strip()
        self._history.append((question, res.sql))
        return res
