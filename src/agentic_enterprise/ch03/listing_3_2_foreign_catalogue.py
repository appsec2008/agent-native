"""Listing 3.2 -- Foreign catalogue registration restricted to one identity.

Chapter context (section 3.2): catalogue administrators bind a Delta Sharing
credential to a namespace and grant USE to the procurement agent identity
alone. Queries from that agent stream supplier files in place, partition
filters travel to the remote storage so the engine reads only matching
ranges, and security teams can revoke the grant centrally. The Delta Sharing
/ Unity Catalog SQL text is in ``supplier-catalogue-registration.sql``.

Substitution: the "foreign" supplier catalogue is a separate SQLite database
file that stays in the supplier's custody (this module never copies its rows
into the local database). The local registry records the catalogue and its
grants; a federated query checks the grant first, ATTACHes the foreign file
read-only for the duration of the query, pushes the caller's filter and
column projection into the foreign side of the query, and joins the result
with a local demand table. Revoking the grant blocks the next query.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Sequence, Union

# Columns a caller may project from the foreign supplier_stock table.
# Whitelisting the projection is what makes pushdown safe to compose into SQL.
SUPPLIER_COLUMNS = ("sku", "supplier_id", "stock_units", "unit_price_cents", "region")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS catalogues (
    name         TEXT PRIMARY KEY,
    foreign_path TEXT NOT NULL,
    share_name   TEXT NOT NULL,
    registered_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS catalogue_grants (
    catalogue TEXT NOT NULL REFERENCES catalogues(name),
    identity  TEXT NOT NULL,
    privilege TEXT NOT NULL CHECK (privilege IN ('USE', 'SELECT')),
    granted_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (catalogue, identity, privilege)
);
CREATE TABLE IF NOT EXISTS local_demand (
    sku           TEXT PRIMARY KEY,
    warehouse     TEXT NOT NULL,
    reorder_point INTEGER NOT NULL,
    on_hand       INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS federation_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    identity TEXT NOT NULL,
    catalogue TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny')),
    detail   TEXT NOT NULL,
    at       TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def create_supplier_catalogue(path: Union[str, Path], rows: Sequence[dict]) -> Path:
    """Create the supplier-owned foreign database (the Delta share analogue).

    In production this file is the supplier's system; the buyer only ever
    receives a share credential. Tests and the demo use this helper to stand
    up a real, separate database file with its own ``supplier_stock`` table.
    """
    path = Path(path)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS supplier_stock ("
            " sku TEXT NOT NULL, supplier_id TEXT NOT NULL,"
            " stock_units INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL,"
            " region TEXT NOT NULL, PRIMARY KEY (sku, supplier_id, region))"
        )
        conn.executemany(
            "INSERT OR REPLACE INTO supplier_stock VALUES"
            " (:sku, :supplier_id, :stock_units, :unit_price_cents, :region)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return path


class ForeignCatalogueRegistry:
    """Local catalogue registry governing access to foreign supplier data."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- catalogue administration -------------------------------------------

    def register_catalogue(self, name: str, foreign_path: Union[str, Path],
                           share_name: str) -> None:
        if not Path(foreign_path).exists():
            raise FileNotFoundError(f"foreign catalogue file not found: {foreign_path}")
        with self._conn:
            self._conn.execute(
                "INSERT INTO catalogues (name, foreign_path, share_name) VALUES (?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET foreign_path = excluded.foreign_path,"
                " share_name = excluded.share_name",
                (name, str(foreign_path), share_name),
            )

    def grant_use(self, catalogue: str, identity: str) -> None:
        """Grant USE (and SELECT) on a catalogue to exactly one identity."""
        self._require_catalogue(catalogue)
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO catalogue_grants (catalogue, identity, privilege)"
                " VALUES (?, ?, ?)",
                [(catalogue, identity, "USE"), (catalogue, identity, "SELECT")],
            )

    def revoke_use(self, catalogue: str, identity: str) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM catalogue_grants WHERE catalogue = ? AND identity = ?",
                (catalogue, identity),
            )

    def has_use_grant(self, catalogue: str, identity: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM catalogue_grants"
            " WHERE catalogue = ? AND identity = ? AND privilege = 'USE'",
            (catalogue, identity),
        ).fetchone()
        return row is not None

    def upsert_local_demand(self, sku: str, warehouse: str,
                            reorder_point: int, on_hand: int) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO local_demand VALUES (?, ?, ?, ?)"
                " ON CONFLICT(sku) DO UPDATE SET warehouse = excluded.warehouse,"
                " reorder_point = excluded.reorder_point, on_hand = excluded.on_hand",
                (sku, warehouse, reorder_point, on_hand),
            )

    # -- federated query ------------------------------------------------------

    def federated_supplier_stock(
        self,
        identity: str,
        catalogue: str,
        region: Optional[str] = None,
        min_stock_units: int = 0,
        columns: Sequence[str] = SUPPLIER_COLUMNS,
        only_below_reorder: bool = False,
    ) -> list[dict]:
        """Join foreign supplier stock with local demand, grant-checked.

        The region/stock filter and the requested column projection are
        pushed into the foreign side of the query (the ``remote`` subquery
        reads the ATTACHed supplier file), so non-matching supplier rows
        never cross into the local engine -- the pushdown the chapter
        describes for catalogue connectors. ``only_below_reorder`` keeps
        SKUs whose local on-hand stock is at or under the reorder point.
        """
        unknown = [c for c in columns if c not in SUPPLIER_COLUMNS]
        if unknown:
            raise ValueError(f"columns not projectable from supplier_stock: {unknown}")
        if "sku" not in columns:
            raise ValueError("projection must include 'sku' for the local join")
        foreign_path = self._require_catalogue(catalogue)
        if not self.has_use_grant(catalogue, identity):
            self._audit(identity, catalogue, "deny", "no USE grant")
            raise PermissionError(
                f"identity {identity!r} holds no USE grant on catalogue {catalogue!r}"
            )

        projection = ", ".join(f"s.{c}" for c in columns)
        pushed_filter = "s.stock_units >= ?"
        params: list = [min_stock_units]
        if region is not None:
            pushed_filter += " AND s.region = ?"
            params.append(region)
        join_filter = " AND d.on_hand <= d.reorder_point" if only_below_reorder else ""
        sql = f"""
            SELECT {projection}, d.warehouse, d.reorder_point, d.on_hand,
                   (d.reorder_point - d.on_hand) AS shortfall
            FROM (SELECT {', '.join(columns)} FROM supplier.supplier_stock s
                  WHERE {pushed_filter}) AS remote
            JOIN local_demand d ON d.sku = remote.sku
            WHERE 1 = 1{join_filter}
            ORDER BY shortfall DESC, remote.sku
        """
        # The remote subquery above references alias s; rewrite projection
        # for the outer select to read from `remote`.
        outer_projection = ", ".join(f"remote.{c}" for c in columns)
        sql = sql.replace(projection, outer_projection, 1)

        # ATTACH read-only: the supplier keeps custody; we cannot write back.
        uri = f"file:{Path(foreign_path).resolve()}?mode=ro"
        self._conn.execute("ATTACH DATABASE ? AS supplier", (uri,))
        try:
            rows = [dict(r) for r in self._conn.execute(sql, params)]
        finally:
            self._conn.execute("DETACH DATABASE supplier")
        self._audit(identity, catalogue, "allow",
                    f"region={region} min_stock={min_stock_units} rows={len(rows)}")
        return rows

    def audit_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM federation_audit ORDER BY audit_id")]

    # -- internals ------------------------------------------------------------

    def _require_catalogue(self, name: str) -> str:
        row = self._conn.execute(
            "SELECT foreign_path FROM catalogues WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            raise KeyError(f"catalogue {name!r} is not registered")
        return row[0]

    def _audit(self, identity: str, catalogue: str, decision: str, detail: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO federation_audit (identity, catalogue, decision, detail)"
                " VALUES (?, ?, ?, ?)",
                (identity, catalogue, decision, detail),
            )
