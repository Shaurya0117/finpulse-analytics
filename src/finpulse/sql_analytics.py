"""SQL query loader and executor against the FinPulse SQLite star schema."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from finpulse.config import DB_PATH, REPORTS_DIR, SQL_DIR, ensure_directories


def parse_named_queries(sql_path: Path = SQL_DIR / "analytics_queries.sql") -> dict[str, str]:
    """Parse `-- @query: <name>` blocks from a SQL file into an ordered dictionary."""
    content = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*@query:\s*([A-Za-z0-9_]+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(content))
    queries: dict[str, str] = {}

    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        sql_block = content[start:end].strip()
        if sql_block:
            queries[name] = sql_block
    return queries


def run_sql_analytics(
    db_path: Path = DB_PATH,
    sql_path: Path = SQL_DIR / "analytics_queries.sql",
    reports_dir: Path = REPORTS_DIR,
    export_csv: bool = True,
) -> dict[str, pd.DataFrame]:
    """Execute all named SQL analytics queries and optionally export CSV outputs."""
    ensure_directories()
    queries = parse_named_queries(sql_path)
    results: dict[str, pd.DataFrame] = {}

    with closing(sqlite3.connect(db_path)) as conn:
        for name, sql in queries.items():
            df = pd.read_sql_query(sql, conn)
            results[name] = df
            if export_csv:
                df.to_csv(reports_dir / f"sql_{name}.csv", index=False)

    return results
