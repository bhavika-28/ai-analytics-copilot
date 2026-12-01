"""Tests that run without any API key or internet: the LLM is replaced by a scripted fake.

Run:  python -m unittest discover -s tests -v      (or: pytest)
"""
import os
import sqlite3
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.run_benchmark import run, same_result  # noqa: E402
from copilot import Copilot  # noqa: E402
from copilot.db import build_database, describe_schema, open_readonly, prepare_dataframe  # noqa: E402
from copilot.engine import suggest_chart  # noqa: E402
from copilot.guard import GuardError, validate  # noqa: E402

CSV = os.path.join(os.path.dirname(__file__), "..", "sample_data", "sample_sales.csv")


class FakeLLM:
    """Returns scripted replies in order; records every prompt it receives."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


class GuardTests(unittest.TestCase):
    def test_allows_select_and_adds_limit(self):
        self.assertIn("LIMIT 1000", validate("SELECT region FROM sales"))

    def test_strips_code_fence(self):
        self.assertIn("SELECT 1", validate("```sql\nSELECT 1;\n```"))

    def test_keeps_existing_limit(self):
        self.assertEqual(validate("SELECT a FROM t LIMIT 5"), "SELECT a FROM t LIMIT 5")

    def test_allows_cte(self):
        validate("WITH x AS (SELECT 1 AS a) SELECT a FROM x")

    def test_blocks_writes_and_ddl(self):
        for bad in ["DROP TABLE sales", "DELETE FROM sales", "UPDATE sales SET sales=0",
                    "INSERT INTO sales VALUES (1)", "SELECT 1; DROP TABLE sales",
                    "PRAGMA table_info(sales)", "ATTACH DATABASE 'x' AS y", "SELECT 1 -- hi"]:
            with self.assertRaises(GuardError, msg=bad):
                validate(bad)

    def test_column_names_containing_keywords_are_ok(self):
        validate("SELECT created_at, updated_at FROM t")


class DataTests(unittest.TestCase):
    def test_column_cleaning_and_dates(self):
        df = prepare_dataframe(pd.DataFrame({"Order Date": ["01/02/2024", "03/04/2024"], "Sub-Category": ["a", "b"]}))
        self.assertEqual(list(df.columns), ["order_date", "sub_category"])
        self.assertRegex(df["order_date"][0], r"^\d{4}-\d{2}-\d{2}$")

    def test_duplicate_columns_are_made_unique(self):
        df = prepare_dataframe(pd.DataFrame([[1, 2]], columns=["Sales", "sales"]))
        self.assertEqual(len(set(df.columns)), 2)

    def test_readonly_connection_cannot_write(self):
        path = os.path.join(tempfile.mkdtemp(), "t.db")
        build_database(pd.read_csv(CSV), path, "sales")
        with open_readonly(path) as conn, self.assertRaises(sqlite3.OperationalError):
            conn.execute("DELETE FROM sales")


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = os.path.join(tempfile.mkdtemp(), "t.db")
        cls.table = build_database(pd.read_csv(CSV), cls.db, "sales")

    def test_schema_contains_real_values(self):
        with open_readonly(self.db) as conn:
            schema = describe_schema(conn, self.table)
        self.assertIn('"region"', schema)
        self.assertIn("West", schema)

    def test_happy_path(self):
        llm = FakeLLM(["```sql\nSELECT region, SUM(sales) AS total_sales FROM sales GROUP BY region\n```",
                       "West leads."])
        res = Copilot(llm, self.db, self.table).ask("sales by region")
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 1)
        self.assertEqual(len(res.df), 4)
        self.assertEqual(res.insight, "West leads.")
        self.assertEqual(res.chart[0], "bar")

    def test_self_correction_after_bad_column(self):
        llm = FakeLLM(["SELECT SUM(revenue) FROM sales",  # no such column
                       "SELECT SUM(sales) AS total_sales FROM sales", "ok"])
        res = Copilot(llm, self.db, self.table).ask("total revenue")
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)
        self.assertIn("no such column", llm.prompts[1])  # the DB error was fed back to the model

    def test_malicious_sql_is_blocked_and_reported(self):
        llm = FakeLLM(["DROP TABLE sales"] * 3)
        res = Copilot(llm, self.db, self.table, max_retries=2).ask("delete everything")
        self.assertFalse(res.ok)
        self.assertIn("Only SELECT", res.error)
        with open_readonly(self.db) as conn:  # table is untouched
            self.assertGreater(conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0], 0)

    def test_follow_up_gets_conversation_context(self):
        llm = FakeLLM(["SELECT region FROM sales GROUP BY region", "i1",
                       "SELECT region FROM sales WHERE region='West' GROUP BY region", "i2"])
        cp = Copilot(llm, self.db, self.table)
        cp.ask("list regions")
        cp.ask("only the west one")
        self.assertIn("list regions", llm.prompts[2])

    def test_chart_suggestion(self):
        ts = pd.DataFrame({"month": ["2024-01", "2024-02"], "total": [1.0, 2.0]})
        self.assertEqual(suggest_chart(ts), ("line", "month", "total"))
        self.assertIsNone(suggest_chart(pd.DataFrame({"total": [1.0]})))


class BenchmarkTests(unittest.TestCase):
    def test_scoring_detects_right_and_wrong_answers(self):
        db = os.path.join(tempfile.mkdtemp(), "b.db")
        table = build_database(pd.read_csv(CSV), db, "sales")
        golden = [
            {"question": "total sales", "sql": "SELECT SUM(sales) AS s FROM sales"},
            {"question": "total profit", "sql": "SELECT SUM(profit) AS p FROM sales"},
        ]
        # first answer is right (alias differs: fine), second is wrong (returns sales, not profit)
        llm = FakeLLM(["SELECT SUM(sales) AS total FROM sales", "SELECT SUM(sales) AS total FROM sales"])
        report = run(Copilot(llm, db, table), golden, db)
        self.assertEqual(list(report["passed"]), [True, False])

    def test_same_result_ignores_row_order_and_names(self):
        a = pd.DataFrame({"x": ["a", "b"], "y": [1.001, 2.0]})
        b = pd.DataFrame({"k": ["b", "a"], "v": [2.0, 1.0]})
        self.assertTrue(same_result(a, b))

    def test_golden_sql_all_executes(self):
        """Every golden query must itself be valid against the sample data."""
        import json
        db = os.path.join(tempfile.mkdtemp(), "g.db")
        build_database(pd.read_csv(CSV), db, "sales")
        path = os.path.join(os.path.dirname(__file__), "..", "benchmark", "golden_questions.json")
        with open(path) as f, open_readonly(db) as conn:
            for item in json.load(f):
                df = pd.read_sql_query(item["sql"], conn)
                self.assertGreater(len(df), 0, item["question"])


if __name__ == "__main__":
    unittest.main()
