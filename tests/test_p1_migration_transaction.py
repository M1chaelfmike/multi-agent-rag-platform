"""Regression checks for P1-02 prior migration rollback bug."""
import ast
from pathlib import Path
import unittest

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]


class P1MigrationTransactionTests(unittest.TestCase):
    def test_alembic_env_uses_committing_transaction(self):
        env = (ROOT / "alembic" / "env.py").read_text(encoding="utf-8")
        tree = ast.parse(env)
        fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                  and n.name == "run_online")
        with_calls = [
            item.context_expr for n in ast.walk(fn) if isinstance(n, ast.AsyncWith)
            for item in n.items
        ]
        self.assertTrue(any(isinstance(e, ast.Call)
                            and isinstance(e.func, ast.Attribute)
                            and e.func.attr == "begin"
                            and isinstance(e.func.value, ast.Name)
                            and e.func.value.id == "engine" for e in with_calls))

    def test_sqlalchemy_connect_rolls_back_begin_commits(self):
        engine = create_engine("sqlite://", poolclass=StaticPool)
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE sample (v INTEGER)"))
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            conn.execute(text("INSERT INTO sample (v) VALUES (1)"))
            self.assertTrue(conn.in_transaction())
        with engine.connect() as conn:
            self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM sample")).scalar_one(), 0)
        with engine.begin() as conn:
            conn.execute(text("SELECT 1"))
            conn.execute(text("INSERT INTO sample (v) VALUES (2)"))
        with engine.connect() as conn:
            self.assertEqual(conn.execute(text("SELECT v FROM sample")).scalar_one(), 2)


if __name__ == "__main__":
    unittest.main()
