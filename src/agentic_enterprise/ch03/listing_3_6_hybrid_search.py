"""Listing 3.6 -- Hybrid vector search with filters, projection, latency budget.

Chapter context (section 3.6): dense retrieval misses exact identifiers, so
hybrid engines run a vector branch and a BM25 keyword branch in parallel and
fuse the rankings with reciprocal rank fusion,
``RRF(d) = sum_m w_m / (k + r_m(d))``. Metadata filters restrict results by
organisation and status before ranking, callers request only the columns the
agent needs, and platform teams profile recall and latency together against
a budget (the chapter sets an author-chosen 10 ms p99 design target for
interactive loops).

Substitution: no embedding model or vector database is available stdlib-only,
so embeddings are real local vectors computed in code -- signed feature
hashing of TF-IDF-weighted tokens plus character trigrams (which gives the
vector branch morphological fuzziness). That is a lexical embedding, not a
learned semantic one: it will not match pure synonyms the way a trained
model does, and the module says so rather than pretending otherwise. The
corpus, term statistics, and metadata live in SQLite; BM25 is implemented
from scratch; filters apply in SQL before either branch ranks; the result
carries measured elapsed time and whether it met the caller's budget.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-_]*")
DIMENSIONS = 1024
PROJECTABLE = ("doc_id", "title", "body", "org_id", "jurisdiction",
               "doc_date", "status")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    org_id TEXT NOT NULL,
    jurisdiction TEXT NOT NULL,
    doc_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    term_freq TEXT NOT NULL,
    doc_len INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS term_stats (
    term TEXT PRIMARY KEY,
    doc_freq INTEGER NOT NULL
);
"""


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _features(tokens: Sequence[str]) -> dict[str, tuple[float, str]]:
    """Word tokens (weight 1) plus character trigrams (weight 0.5).

    Each feature maps to (total weight, idf key): a trigram inherits the
    rarity of its parent token, so trigrams of common words stay cheap and
    trigrams of rare identifiers stay informative.
    """
    feats: dict[str, tuple[float, str]] = {}
    for token in tokens:
        weight, _ = feats.get(token, (0.0, token))
        feats[token] = (weight + 1.0, token)
        padded = f"#{token}#"
        for i in range(len(padded) - 2):
            trigram = "~" + padded[i:i + 3]
            weight, _ = feats.get(trigram, (0.0, token))
            feats[trigram] = (weight + 0.5, token)
    return feats


def _hash_bucket(feature: str, dimensions: int = DIMENSIONS) -> tuple[int, float]:
    digest = hashlib.md5(feature.encode()).digest()
    bucket = int.from_bytes(digest[:4], "little") % dimensions
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return bucket, sign


def embed(tokens: Sequence[str], idf: dict[str, float],
          dimensions: int = DIMENSIONS) -> list[float]:
    """TF-IDF-weighted signed hashing embedding, L2-normalised."""
    vector = [0.0] * dimensions
    for feature, (weight, idf_key) in _features(tokens).items():
        bucket, sign = _hash_bucket(feature, dimensions)
        vector[bucket] += sign * weight * idf.get(idf_key, 1.0)
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both sides L2-normalised


@dataclass(frozen=True)
class SearchHit:
    fields: dict          # only the projected columns
    fused_score: float
    vector_score: float
    bm25_score: float


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    elapsed_ms: float
    latency_budget_ms: float
    within_budget: bool
    candidates_considered: int  # after metadata filters, before ranking


class HybridSearchIndex:
    """SQLite corpus with hybrid (vector + BM25) reciprocal-rank fusion."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_document(self, doc_id: str, title: str, body: str, org_id: str,
                     jurisdiction: str, doc_date: str,
                     status: str = "active") -> None:
        tokens = tokenize(f"{title} {body}")
        freq = Counter(tokens)
        with self._conn:
            old = self._conn.execute(
                "SELECT term_freq FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if old:  # keep document frequencies exact on replacement
                for term in json.loads(old[0]):
                    self._conn.execute(
                        "UPDATE term_stats SET doc_freq = doc_freq - 1"
                        " WHERE term = ?", (term,))
                self._conn.execute(
                    "DELETE FROM term_stats WHERE doc_freq <= 0")
            self._conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, title, body, org_id, jurisdiction, doc_date, status,
                 json.dumps(dict(freq)), len(tokens)),
            )
            for term in freq:
                self._conn.execute(
                    "INSERT INTO term_stats VALUES (?, 1)"
                    " ON CONFLICT(term) DO UPDATE SET doc_freq = doc_freq + 1",
                    (term,),
                )

    def _idf(self) -> tuple[dict[str, float], int, float]:
        total, avg_len = self._conn.execute(
            "SELECT COUNT(*), COALESCE(AVG(doc_len), 0) FROM documents"
        ).fetchone()
        idf = {}
        for term, df in self._conn.execute("SELECT term, doc_freq FROM term_stats"):
            idf[term] = math.log(1.0 + (total - df + 0.5) / (df + 0.5)) + 1.0
        return idf, total, float(avg_len)

    def search(
        self,
        query: str,
        org_id: Optional[str] = None,
        jurisdiction: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        status: str = "active",
        columns: Sequence[str] = ("doc_id", "title"),
        top_k: int = 5,
        latency_budget_ms: float = 10.0,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
        min_vector_score: float = 0.05,
    ) -> SearchResult:
        """Hybrid search; metadata filters shape the candidate set pre-rank."""
        unknown = [c for c in columns if c not in PROJECTABLE]
        if unknown:
            raise ValueError(f"columns not projectable: {unknown}")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        start = time.perf_counter()

        # Filters first, in SQL: excluded documents are never ranked.
        sql = "SELECT * FROM documents WHERE status = ?"
        params: list = [status]
        for column, value, op in (("org_id", org_id, "="),
                                  ("jurisdiction", jurisdiction, "="),
                                  ("doc_date", date_from, ">="),
                                  ("doc_date", date_to, "<=")):
            if value is not None:
                sql += f" AND {column} {op} ?"
                params.append(value)
        candidates = [dict(r) for r in self._conn.execute(sql, params)]

        idf, _total, avg_len = self._idf()
        query_tokens = tokenize(query)
        query_vector = embed(query_tokens, idf)
        query_terms = Counter(query_tokens)

        vector_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        for doc in candidates:
            freq = json.loads(doc["term_freq"])
            doc_tokens: list[str] = []
            for term, count in freq.items():
                doc_tokens.extend([term] * count)
            vector_scores[doc["doc_id"]] = cosine(
                query_vector, embed(doc_tokens, idf))
            # BM25 (Robertson & Zaragoza) with standard k1/b saturation.
            score = 0.0
            for term in query_terms:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + 1.5 * (0.25 + 0.75 * doc["doc_len"] / max(avg_len, 1.0))
                score += idf.get(term, 1.0) * (tf * 2.5) / denom
            bm25_scores[doc["doc_id"]] = score

        def ranks(scores: dict[str, float]) -> dict[str, int]:
            ordered = sorted(scores, key=lambda d: (-scores[d], d))
            return {doc_id: i + 1 for i, doc_id in enumerate(ordered)}

        vector_ranks, bm25_ranks = ranks(vector_scores), ranks(bm25_scores)
        fused = {
            doc_id: vector_weight / (rrf_k + vector_ranks[doc_id])
            + bm25_weight / (rrf_k + bm25_ranks[doc_id])
            for doc_id in vector_scores
            # Relevance floor: signed hashing gives unrelated documents
            # small positive cosines from bucket collisions, so the vector
            # branch alone must clear a floor; an exact BM25 term match
            # always counts.
            if vector_scores[doc_id] >= min_vector_score
            or bm25_scores[doc_id] > 0
        }
        by_id = {d["doc_id"]: d for d in candidates}
        hits = [
            SearchHit(
                fields={c: by_id[doc_id][c] for c in columns},
                fused_score=fused[doc_id],
                vector_score=vector_scores[doc_id],
                bm25_score=bm25_scores[doc_id],
            )
            for doc_id in sorted(fused, key=lambda d: (-fused[d], d))[:top_k]
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SearchResult(
            hits=hits,
            elapsed_ms=elapsed_ms,
            latency_budget_ms=latency_budget_ms,
            within_budget=elapsed_ms <= latency_budget_ms,
            candidates_considered=len(candidates),
        )
