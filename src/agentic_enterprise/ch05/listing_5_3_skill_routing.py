"""Listing 5.3 -- Two-stage skill routing by domain, permission, similarity.

Chapter context (section 5.7): pasting every skill schema into one model
context wastes tokens and invites confusion between similar argument names,
so platform teams route first and load only the selected schemas. Stage one
embeds the request, compares it with domain centres for finance, legal,
operations, and infrastructure, and keeps the closest domains. Stage two
filters skills by the employee role and ranks skill descriptions by
similarity inside the chosen domain. The chapter sketches this with
NumPy-style arrays::

    def route(query_vec, domains, skills, allowed, top_k=3):
        domain_scores = domains.vectors @ query_vec
        domain = domains.names[int(domain_scores.argmax())]
        pool = [s for s in skills if s.domain == domain and s.name in allowed]
        ranked = sorted(pool, key=lambda s: float(s.vector @ query_vec),
                        reverse=True)
        return ranked[:top_k]

This module implements the same design with real local embeddings (signed
feature hashing of TF-IDF-weighted description tokens, computed in code --
a lexical embedding, so routing quality depends on description vocabulary,
which is why the chapter insists production teams need evaluation data
before trusting a similarity threshold). The skill registry persists in
SQLite, domain centres are the normalised mean of their skills' vectors and
are refreshed on every registration, permission filtering happens before
ranking, and a query whose best match falls under the threshold routes
nowhere instead of guessing -- the caller sees the scores and the reason.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-_]*")
_DIMENSIONS = 512
_STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it of on or the to with".split())

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routable_skills (
    name TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    description TEXT NOT NULL,
    required_roles TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS domain_centres (
    domain TEXT PRIMARY KEY,
    centre_json TEXT NOT NULL,
    skill_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS route_log (
    route_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    role TEXT NOT NULL,
    chosen_domain TEXT,
    best_score REAL,
    routed_to TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _embed(tokens: Sequence[str], idf: dict[str, float]) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    for token, count in Counter(tokens).items():
        digest = hashlib.md5(token.encode()).digest()
        bucket = int.from_bytes(digest[:4], "little") % _DIMENSIONS
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * (1.0 + math.log(count)) * idf.get(token, 1.0)
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalised


@dataclass(frozen=True)
class SkillMatch:
    name: str
    domain: str
    score: float


@dataclass(frozen=True)
class RouteResult:
    domain: Optional[str]
    domain_score: float
    matches: list[SkillMatch] = field(default_factory=list)
    below_threshold: bool = False
    reason: str = ""


class SkillRouter:
    """Persisted skill registry with two-stage domain-then-skill routing."""

    def __init__(self, db_path: Union[str, Path] = ":memory:",
                 similarity_threshold: float = 0.08) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.similarity_threshold = similarity_threshold

    def close(self) -> None:
        self._conn.close()

    def register_skill(self, name: str, domain: str, description: str,
                       required_roles: Sequence[str] = ()) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO routable_skills VALUES (?, ?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET domain = excluded.domain,"
                " description = excluded.description,"
                " required_roles = excluded.required_roles",
                (name, domain, description, json.dumps(list(required_roles))),
            )
        self._refresh_domain_centres()

    def _skills(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM routable_skills ORDER BY name")]

    def _idf(self, skills: list[dict]) -> dict[str, float]:
        doc_freq: Counter = Counter()
        for skill in skills:
            doc_freq.update(set(_tokenize(
                f"{skill['name']} {skill['domain']} {skill['description']}")))
        total = max(len(skills), 1)
        return {t: math.log(1.0 + total / (1 + df)) + 1.0
                for t, df in doc_freq.items()}

    def _skill_vector(self, skill: dict, idf: dict[str, float]) -> list[float]:
        return _embed(_tokenize(
            f"{skill['name']} {skill['domain']} {skill['description']}"), idf)

    def _refresh_domain_centres(self) -> None:
        skills = self._skills()
        idf = self._idf(skills)
        by_domain: dict[str, list[list[float]]] = {}
        for skill in skills:
            by_domain.setdefault(skill["domain"], []).append(
                self._skill_vector(skill, idf))
        with self._conn:
            self._conn.execute("DELETE FROM domain_centres")
            for domain, vectors in by_domain.items():
                centre = [sum(v[d] for v in vectors) / len(vectors)
                          for d in range(_DIMENSIONS)]
                norm = math.sqrt(sum(c * c for c in centre))
                if norm:
                    centre = [c / norm for c in centre]
                self._conn.execute(
                    "INSERT INTO domain_centres VALUES (?, ?, ?)",
                    (domain, json.dumps(centre), len(vectors)),
                )

    def domain_centres(self) -> dict[str, list[float]]:
        return {row["domain"]: json.loads(row["centre_json"])
                for row in self._conn.execute("SELECT * FROM domain_centres")}

    def route(self, query: str, role: str, top_k: int = 3,
              domains_to_keep: int = 1) -> RouteResult:
        """Route one request: closest domain(s), role filter, similarity rank.

        Permission filtering happens before ranking, so a skill the role may
        not use can neither be returned nor displace a permitted skill from
        the top-k. If the best permitted match scores under the threshold,
        the result is empty with ``below_threshold`` set -- route nowhere
        rather than load the wrong schemas into the model context.
        """
        skills = self._skills()
        if not skills:
            return RouteResult(None, 0.0, [], True, "no skills registered")
        idf = self._idf(skills)
        query_vector = _embed(_tokenize(query), idf)

        # Stage 1: closest domain centre(s).
        centres = self.domain_centres()
        domain_scores = sorted(
            ((domain, _cosine(query_vector, centre))
             for domain, centre in centres.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        chosen = [d for d, _ in domain_scores[:max(domains_to_keep, 1)]]
        best_domain, best_domain_score = domain_scores[0]

        # Stage 2: role/permission filter, then similarity ranking.
        pool = [
            skill for skill in skills
            if skill["domain"] in chosen
            and (not json.loads(skill["required_roles"])
                 or role in json.loads(skill["required_roles"]))
        ]
        ranked = sorted(
            (SkillMatch(skill["name"], skill["domain"],
                        _cosine(query_vector, self._skill_vector(skill, idf)))
             for skill in pool),
            key=lambda match: (-match.score, match.name),
        )
        matches = [m for m in ranked if m.score >= self.similarity_threshold]
        below = not matches
        result = RouteResult(
            domain=best_domain,
            domain_score=best_domain_score,
            matches=matches[:top_k],
            below_threshold=below,
            reason=("best permitted match under similarity threshold "
                    f"{self.similarity_threshold}" if below else
                    f"routed inside domain {best_domain}"),
        )
        with self._conn:
            self._conn.execute(
                "INSERT INTO route_log (query, role, chosen_domain, best_score,"
                " routed_to) VALUES (?, ?, ?, ?, ?)",
                (query, role, best_domain,
                 ranked[0].score if ranked else None,
                 json.dumps([m.name for m in result.matches])),
            )
        return result

    def route_log(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM route_log ORDER BY route_id")]
