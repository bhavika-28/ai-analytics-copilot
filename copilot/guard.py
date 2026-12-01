"""SQL safety guard. LLM-generated SQL is untrusted input: only allow one read-only SELECT."""
from __future__ import annotations

import re


class GuardError(ValueError):
    """Raised when generated SQL is not a safe, single, read-only query."""


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|"
    r"truncate|grant|revoke|replace\s+into|load_extension)\b",
    re.IGNORECASE,
)


def extract_sql(text: str) -> str:
    """Pull SQL out of an LLM reply (handles ```sql fences and stray prose)."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    sql = fenced.group(1) if fenced else text
    return sql.strip()


def validate(sql: str, max_rows: int = 1000) -> str:
    """Return a safe version of the query (with a row cap) or raise GuardError."""
    s = extract_sql(sql).strip().rstrip(";").strip()
    if not s:
        raise GuardError("Empty query.")
    if ";" in s:
        raise GuardError("Only a single statement is allowed.")
    if "--" in s or "/*" in s:
        raise GuardError("SQL comments are not allowed.")
    if not re.match(r"^(select|with)\b", s, re.IGNORECASE):
        raise GuardError("Only SELECT queries are allowed.")
    bad = _FORBIDDEN.search(s)
    if bad:
        raise GuardError(f"Forbidden keyword: {bad.group(0)!r}.")
    if not re.search(r"\blimit\s+\d+\s*$", s, re.IGNORECASE):
        s = f"SELECT * FROM ({s}) LIMIT {int(max_rows)}"
    return s
