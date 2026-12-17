"""Listing 3.8 -- CrewAI-style search tool over a governed endpoint.

Chapter context (section 3.9): CrewAI developers register a search tool that
queries live Delta tables through a governed endpoint. The properties that
decide whether context stays governed are identity propagation into the
catalogue, filter enforcement before ranking, freshness, and audit
completeness -- framework syntax matters less than those four.

Substitution: CrewAI is not available stdlib-only, so this module implements
the same tool shape directly -- a tool class with ``name``, ``description``,
a typed ``args_schema``, and a ``run`` entry point -- over a governed
endpoint function backed by SQLite. The module is self-contained (its own
tokeniser, TF-IDF statistics, and hashing embeddings). Two design points
carry the governance:

* The identity is bound when the tool is constructed by the harness, never
  supplied by the model as a tool argument, so prompt text cannot widen it.
* The endpoint applies the identity's organisation row filter in SQL before
  any ranking happens, and returns only projected columns (id, title,
  snippet, score) -- internal fields such as owner or raw clause text never
  reach the model. Every call is audit-logged with its decision.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-_]*")
_DIMENSIONS = 256

_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_documents (
    doc_id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    owner TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    term_freq TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_identities (
    identity TEXT PRIMARY KEY,
    org_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    identity TEXT NOT NULL,
    query TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny')),
    results_returned INTEGER NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _embed(tokens: Sequence[str], idf: dict[str, float]) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    for token, count in Counter(tokens).items():
        digest = hashlib.md5(token.encode()).digest()
        bucket = int.from_bytes(digest[:4], "little") % _DIMENSIONS
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * count * idf.get(token, 1.0)
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


@dataclass(frozen=True)
class ToolResult:
    doc_id: str
    title: str
    snippet: str
    score: float


class GovernedEndpoint:
    """The catalogue-side endpoint: identity filter first, ranking second."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def register_identity(self, identity: str, org_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO tool_identities VALUES (?, ?)"
                " ON CONFLICT(identity) DO UPDATE SET org_id = excluded.org_id",
                (identity, org_id),
            )

    def add_document(self, doc_id: str, org_id: str, title: str, body: str,
                     owner: str, status: str = "active") -> None:
        freq = Counter(_tokenize(f"{title} {body}"))
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO live_documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, org_id, title, body, owner, status,
                 json.dumps(dict(freq))),
            )

    def search(self, identity: str, query: str, top_k: int = 5) -> list[ToolResult]:
        who = self._conn.execute(
            "SELECT org_id FROM tool_identities WHERE identity = ?", (identity,)
        ).fetchone()
        if who is None:
            self._audit(identity, query, "deny", 0)
            raise PermissionError(f"unknown identity: {identity!r}")
        # Row filter in SQL, before ranking: other organisations' documents
        # are never scored, so they cannot leak through rank positions.
        candidates = [dict(r) for r in self._conn.execute(
            "SELECT doc_id, title, body, term_freq FROM live_documents"
            " WHERE org_id = ? AND status = 'active'",
            (who["org_id"],),
        )]
        # IDF over the caller's visible corpus only -- statistics from other
        # tenants' documents would themselves leak information.
        doc_freq: Counter = Counter()
        for doc in candidates:
            doc_freq.update(json.loads(doc["term_freq"]).keys())
        total = max(len(candidates), 1)
        idf = {t: math.log(1.0 + total / (1 + df)) + 1.0
               for t, df in doc_freq.items()}
        query_vector = _embed(_tokenize(query), idf)

        scored = []
        for doc in candidates:
            freq = json.loads(doc["term_freq"])
            tokens: list[str] = []
            for term, count in freq.items():
                tokens.extend([term] * count)
            doc_vector = _embed(tokens, idf)
            score = sum(a * b for a, b in zip(query_vector, doc_vector))
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["doc_id"]))
        results = [
            ToolResult(
                doc_id=doc["doc_id"],
                title=doc["title"],
                snippet=doc["body"][:160],
                score=round(score, 6),
            )
            for score, doc in scored[:top_k]
        ]
        self._audit(identity, query, "allow", len(results))
        return results

    def audit_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM tool_audit ORDER BY audit_id")]

    def _audit(self, identity: str, query: str, decision: str, returned: int) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO tool_audit (identity, query, decision, results_returned)"
                " VALUES (?, ?, ?, ?)",
                (identity, query, decision, returned),
            )


class GovernedSearchTool:
    """CrewAI-style tool: name, description, typed args, bound identity.

    In CrewAI this class would subclass ``BaseTool`` with a pydantic
    ``args_schema``; here the schema is a plain typed dict validated in
    ``run`` before the endpoint is touched. The identity is constructor
    state set by the harness -- deliberately absent from ``args_schema``.
    """

    name = "governed_lakehouse_search"
    description = (
        "Search live governed documents for passages relevant to a query. "
        "Results are restricted to the calling agent's organisation."
    )
    args_schema = {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "min_length": 1},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "additionalProperties": False,
    }

    def __init__(self, endpoint: GovernedEndpoint, identity: str) -> None:
        self._endpoint = endpoint
        self._identity = identity

    def run(self, query: str, top_k: int = 5) -> list[dict]:
        """Validate typed arguments, then call the governed endpoint."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        results = self._endpoint.search(self._identity, query, top_k=top_k)
        # Projected columns only: no org_id, owner, or full body.
        return [
            {"doc_id": r.doc_id, "title": r.title,
             "snippet": r.snippet, "score": r.score}
            for r in results
        ]

    # CrewAI tools expose _run; keep the alias so framework-shaped callers work.
    _run = run
