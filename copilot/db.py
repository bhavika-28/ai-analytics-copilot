"""Load a CSV into SQLite and describe its schema for the LLM."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing, contextmanager

import pandas as pd


def clean_name(name: str) -> str:
    """Make a column/table name SQL-friendly: 'Order Date' -> 'order_date'."""
    cleaned = re.sub(r"\W+", "_", str(name).strip()).strip("_").lower()
    return cleaned or "col"


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and convert date-like text columns to ISO dates (YYYY-MM-DD)."""
    df = df.copy()
    seen: dict[str, int] = {}
    new_cols = []
    for c in df.columns:
        base = clean_name(c)
        seen[base] = seen.get(base, 0) + 1
        new_cols.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    df.columns = new_cols

    for col in df.columns:
        is_text = pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])  # pandas 3 uses 'str'
        if is_text and any(k in col for k in ("date", "time", "day")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.9:  # only convert when it clearly is a date column
                df[col] = parsed.dt.strftime("%Y-%m-%d")
    return df


def build_database(df: pd.DataFrame, db_path: str, table: str = "sales") -> str:
    """Write the dataframe to a SQLite file and return the table name."""
    table = clean_name(table)
    df = prepare_dataframe(df)
    with closing(sqlite3.connect(db_path)) as conn:
        df.to_sql(table, conn, if_exists="replace", index=False)
        conn.commit()
    return table


@contextmanager
def open_readonly(db_path: str):
    """Open the database read-only (and always close it): a bad query slipping through still cannot write."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def describe_schema(conn: sqlite3.Connection, table: str, max_samples: int = 6) -> str:
    """Compact schema text: column types plus example values / ranges so the LLM grounds on real data."""
    cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    n_rows = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    lines = [f'Table "{table}" ({n_rows} rows). Columns:']
    for _, name, ctype, *_ in cols:
        n_distinct = conn.execute(f'SELECT COUNT(DISTINCT "{name}") FROM "{table}"').fetchone()[0]
        if ctype.upper() in ("TEXT", "") and n_distinct <= 12:
            vals = [r[0] for r in conn.execute(
                f'SELECT DISTINCT "{name}" FROM "{table}" WHERE "{name}" IS NOT NULL LIMIT {max_samples}')]
            hint = f"values e.g. {vals}"
        else:
            lo, hi = conn.execute(f'SELECT MIN("{name}"), MAX("{name}") FROM "{table}"').fetchone()
            hint = f"range {lo} to {hi}"
        lines.append(f'  - "{name}" {ctype or "TEXT"} ({n_distinct} distinct; {hint})')
    return "\n".join(lines)
