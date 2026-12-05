"""Create the ``customer_churn_db`` database, load the cleaned data and run the SQL analysis.

Backends
--------
sqlite (default) : zero setup - creates data/processed/customer_churn_db.sqlite
mysql            : needs a running MySQL 8 server and ``pip install pymysql``;
                   credentials come from MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD.

Usage:
  python src/database.py                       # SQLite
  python src/database.py --backend mysql       # MySQL
"""
from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src import data_cleaning

logger = logging.getLogger(__name__)

TABLE_COLUMNS = [*config.RAW_COLUMNS, *config.DERIVED_COLUMNS]


class DatabaseError(Exception):
    """Raised for connection or SQL problems with a user-friendly message."""


def get_connection(backend: str = "sqlite", db_path: Path | str | None = None):
    """Open a connection. For MySQL the database is created if it does not exist."""
    backend = backend.lower()
    if backend == "sqlite":
        path = Path(db_path) if db_path else config.SQLITE_DB_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(path)
    if backend == "mysql":
        try:
            import pymysql
        except ImportError as exc:
            raise DatabaseError("MySQL backend needs the 'pymysql' package: pip install pymysql") from exc
        try:
            conn = pymysql.connect(**config.MYSQL_SETTINGS, charset="utf8mb4", autocommit=True,
                                   local_infile=False)
            with conn.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS {config.DB_NAME} CHARACTER SET utf8mb4")
                cur.execute(f"USE {config.DB_NAME}")
            return conn
        except Exception as exc:
            raise DatabaseError(
                f"Could not connect to MySQL at {config.MYSQL_SETTINGS['host']}:{config.MYSQL_SETTINGS['port']} "
                f"as '{config.MYSQL_SETTINGS['user']}': {exc}. Check sql/import_instructions.md.") from exc
    raise DatabaseError(f"Unknown backend '{backend}' (use 'sqlite' or 'mysql').")


def _split_statements(sql_text: str) -> list[str]:
    """Split a SQL script into statements, dropping comments and blank lines."""
    lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def create_schema(conn, backend: str = "sqlite") -> None:
    """Create (or recreate) the customer_churn table."""
    path = config.SCHEMA_SQLITE_PATH if backend == "sqlite" else config.SCHEMA_MYSQL_PATH
    cur = conn.cursor()
    for stmt in _split_statements(path.read_text(encoding="utf-8")):
        if backend == "mysql" and stmt.upper().startswith(("CREATE DATABASE", "USE ")):
            continue  # already handled in get_connection
        cur.execute(stmt)
    conn.commit()
    logger.info("Schema created from %s", path.name)


def load_data(conn, backend: str = "sqlite", csv_path: Path | str | None = None) -> int:
    """Bulk-insert the cleaned CSV into customer_churn and return the row count."""
    df = data_cleaning.load_clean(csv_path)[TABLE_COLUMNS]
    placeholder = "?" if backend == "sqlite" else "%s"
    sql = (f"INSERT INTO {config.TABLE_NAME} ({', '.join(TABLE_COLUMNS)}) "
           f"VALUES ({', '.join([placeholder] * len(TABLE_COLUMNS))})")
    rows = [tuple(v.item() if hasattr(v, "item") else v for v in rec) for rec in df.itertuples(index=False, name=None)]
    cur = conn.cursor()
    cur.executemany(sql, rows)
    conn.commit()
    cur.execute(f"SELECT COUNT(*) FROM {config.TABLE_NAME}")
    n = int(cur.fetchone()[0])
    logger.info("Loaded %d rows into %s", n, config.TABLE_NAME)
    return n


def parse_queries(sql_path: Path | str | None = None) -> dict[str, str]:
    """Parse churn_analysis.sql into ``{'Q01: title': 'SELECT ...'}``."""
    text = Path(sql_path or config.ANALYSIS_SQL_PATH).read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    current, buf = None, []
    for line in text.splitlines():
        m = re.match(r"^--\s*(Q\d+[A-Z]?):\s*(.+)$", line.strip())
        if m:
            if current and buf:
                queries[current] = "\n".join(buf).strip().rstrip(";")
            current, buf = f"{m.group(1)}: {m.group(2)}", []
        elif current and not line.strip().startswith("--"):
            buf.append(line)
    if current and buf:
        queries[current] = "\n".join(buf).strip().rstrip(";")
    return queries


def fetch_df(conn, sql: str) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame (works for sqlite3 and pymysql connections)."""
    cur = conn.cursor()
    try:
        cur.execute(sql)
    except Exception as exc:
        raise DatabaseError(f"SQL failed: {exc}\n{sql[:200]}") from exc
    cols = [d[0] for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def run_analysis(conn, export_dir: Path | str | None = None, sql_path: Path | str | None = None) -> dict[str, pd.DataFrame]:
    """Execute every query in churn_analysis.sql and export each result to CSV."""
    export_dir = Path(export_dir) if export_dir else config.SQL_RESULTS_DIR
    export_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, sql in parse_queries(sql_path).items():
        df = fetch_df(conn, sql)
        results[name] = df
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]
        df.to_csv(export_dir / f"{slug}.csv", index=False, lineterminator="\n")
        logger.info("%-55s -> %d row(s)", name, len(df))
    return results


def build_database(backend: str = "sqlite", db_path: Path | str | None = None) -> dict[str, pd.DataFrame]:
    """End-to-end: connect, create schema, load data, run all analysis queries."""
    config.ensure_directories()
    conn = get_connection(backend, db_path)
    try:
        create_schema(conn, backend)
        load_data(conn, backend)
        return run_analysis(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    config.setup_logging()
    ap = argparse.ArgumentParser(description="Build customer_churn_db and run churn_analysis.sql")
    ap.add_argument("--backend", choices=["sqlite", "mysql"], default="sqlite")
    args = ap.parse_args()
    try:
        build_database(args.backend)
    except (DatabaseError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
