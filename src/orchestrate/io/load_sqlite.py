from __future__ import annotations
import sqlite3
from pathlib import Path


def ro_connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON;")
    return con


def fetch_all(path: Path, sql: str, args: tuple = ()) -> list[dict]:
    con = ro_connect(path)
    try:
        rows = con.execute(sql, args).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()
