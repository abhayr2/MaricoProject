"""Load Marico_Synthetic_Data.xlsx into SQLite and create the runtime tables.

Run:  python -m src.ingest            (rebuilds marico.db from scratch)
      python -m src.ingest --db x.db  (any other path, e.g. for tests)
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from . import config, db

DATA_SHEETS = [
    "Retailer_Master",
    "Product_Master",
    "Purchase_History",
    "Distributor_Inventory",
    "Retailer_Preferences",
    "Call_Scenarios",
]

RUNTIME_SCHEMA = """
CREATE TABLE IF NOT EXISTS call_sessions (
    session_id         TEXT PRIMARY KEY,
    retailer_id        TEXT NOT NULL,
    distributor_id     TEXT NOT NULL,
    identity_verified  INTEGER NOT NULL DEFAULT 0,   -- 0 = not yet, 1 = verified, -1 = wrong person
    cart_json          TEXT NOT NULL DEFAULT '{}',
    cart_version       INTEGER NOT NULL DEFAULT 0,
    readback_version   INTEGER,                      -- cart_version that was last read back
    readback_user_turn INTEGER,                      -- user turn index when it was read back
    user_turn          INTEGER NOT NULL DEFAULT 0,
    low_confidence_turn INTEGER NOT NULL DEFAULT 0,  -- 1 while the current user turn had poor ASR
    status             TEXT NOT NULL DEFAULT 'ACTIVE',
    outcome            TEXT,
    order_id           TEXT,
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at           TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id                TEXT PRIMARY KEY,
    session_id              TEXT NOT NULL,
    retailer_id             TEXT NOT NULL,
    distributor_id          TEXT NOT NULL,
    items_json              TEXT NOT NULL,
    total_billing_value_inr REAL NOT NULL,
    total_units             INTEGER NOT NULL,
    confirmation_status     TEXT NOT NULL,
    channel                 TEXT NOT NULL DEFAULT 'AI_TELECALL',
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS crm_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT,
    retailer_id   TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    notes         TEXT,
    callback_time TEXT,
    sku_id        TEXT,
    requested_qty INTEGER,
    available_qty INTEGER,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS call_turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,      -- 'agent' | 'retailer' | 'tool'
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE INDEX IF NOT EXISTS ix_ph_retailer ON Purchase_History(Retailer_ID);
CREATE UNIQUE INDEX IF NOT EXISTS ix_inv ON Distributor_Inventory(Distributor_ID, SKU_ID);
CREATE UNIQUE INDEX IF NOT EXISTS ix_rm ON Retailer_Master(Retailer_ID);
CREATE UNIQUE INDEX IF NOT EXISTS ix_pm ON Product_Master(SKU_ID);
CREATE UNIQUE INDEX IF NOT EXISTS ix_pref ON Retailer_Preferences(Retailer_ID);
CREATE INDEX IF NOT EXISTS ix_crm_session ON crm_events(session_id);
CREATE INDEX IF NOT EXISTS ix_turns_session ON call_turns(session_id);
"""


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("str"):
            df[col] = df[col].astype("string").str.strip()
    return df


def ingest(xlsx: Path = config.DATA_XLSX, db_path: Path = config.DB_PATH, verbose: bool = True) -> dict:
    db_path = Path(db_path)
    open_path = db.current_path()
    if open_path is not None and open_path.resolve() == db_path.resolve():
        db.close()  # release our own handle first, or Windows refuses to delete the file
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)

    sheets = pd.read_excel(xlsx, sheet_name=None, engine="openpyxl")
    missing = [s for s in DATA_SHEETS if s not in sheets]
    if missing:
        raise ValueError(f"Workbook is missing sheets: {missing}")

    conn = sqlite3.connect(db_path)
    counts: dict[str, int] = {}
    for name in DATA_SHEETS:
        df = _clean(sheets[name])
        df.to_sql(name, conn, index=False)
        counts[name] = len(df)

    conn.executescript(RUNTIME_SCHEMA)

    # Purchase_History's Days_Since_Last_Order is measured from a fixed snapshot date
    # (Order_Date + Days_Since_Last_Order is the same for every row). Store it so that
    # "days since" stays consistent no matter what day the demo runs.
    ph = sheets["Purchase_History"]
    as_of = (pd.to_datetime(ph["Order_Date"]) + pd.to_timedelta(ph["Days_Since_Last_Order"], unit="D")).max()
    conn.execute("INSERT INTO meta VALUES ('as_of_date', ?)", (as_of.date().isoformat(),))
    conn.commit()
    conn.close()

    if verbose:
        print(f"Built {db_path}")
        for k, v in counts.items():
            print(f"  {k:<24} {v:>5} rows")
        print(f"  data snapshot date       {as_of.date()}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", default=str(config.DATA_XLSX))
    ap.add_argument("--db", default=str(config.DB_PATH))
    args = ap.parse_args()
    counts = ingest(Path(args.xlsx), Path(args.db))
    expected = {"Retailer_Master": 100, "Product_Master": 20, "Purchase_History": 1000,
                "Distributor_Inventory": 200, "Retailer_Preferences": 100, "Call_Scenarios": 19}
    for k, v in expected.items():
        flag = "OK " if counts[k] == v else "!! "
        print(f"{flag} {k}: expected {v}, got {counts[k]}")


if __name__ == "__main__":
    main()
