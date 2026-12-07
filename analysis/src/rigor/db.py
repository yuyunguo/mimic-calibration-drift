"""PostgreSQL access. Credentials come only from the environment (``analysis/.env``, gitignored)."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Sequence

import pandas as pd
import psycopg2
from dotenv import load_dotenv

from .config import ANALYSIS_ROOT

logger = logging.getLogger(__name__)

_REQUIRED = ("PG_HOST", "PG_PORT", "PG_USER", "PG_PASSWORD")


def connect(dbname_var: str) -> "psycopg2.extensions.connection":
    """Open a connection; ``dbname_var`` is ``MIMIC_DBNAME`` or ``EICU_DBNAME``."""
    load_dotenv(ANALYSIS_ROOT / ".env")
    missing = [k for k in (*_REQUIRED, dbname_var) if k not in os.environ]
    if missing:
        raise KeyError(f"Missing environment variables: {missing}. See analysis/.env.example")
    return psycopg2.connect(
        host=os.environ["PG_HOST"],
        port=int(os.environ["PG_PORT"]),
        user=os.environ["PG_USER"],
        password=os.environ["PG_PASSWORD"],
        dbname=os.environ[dbname_var],
        connect_timeout=30,
    )


def query_df(
    conn: "psycopg2.extensions.connection", sql: str, params: Optional[Sequence[Any]] = None
) -> pd.DataFrame:
    """Run a query and return a DataFrame (avoids pandas' DBAPI warning)."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    logger.info("query returned %d rows x %d cols", len(rows), len(cols))
    return pd.DataFrame(rows, columns=cols)
