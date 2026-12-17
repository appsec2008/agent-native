"""Listing 6.3 -- A writer-critic loop that publishes only after checks pass.

The critic is deterministic code, not a second prompt: it runs schema,
citation, banned-claim, length and numeric-consistency checks plus a text
analysis score (sentence length, lexical diversity, citation density).
The writer revises against the critic's structured rejection report.  The
loop is bounded; on expiry the draft escalates to a named human owner and
nothing is published.  Every verdict is recorded as a feedback row.
"""
from __future__ import annotations

import json
import re
import sqlite3
import statistics
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from .blocks import Block, BlockStore

BANNED_CLAIMS = [
    "guaranteed", "100% secure", "risk-free", "risk free", "never fails",
    "always works", "zero downtime guaranteed", "unhackable",
    "revolutionary", "world-class", "best-in-class", "seamless",
]
_CITATION_MARKER = re.compile(r"\[(\d+)\]")
_PERCENT_OF = re.compile(r"(\d+(?:\.\d+)?)\s+of\s+(\d+(?:\.\d+)?)"
                         r"((?:\s+[A-Za-z]+){0,3}?)\s*"
                         r"\(\s*(\d+(?:\.\d+)?)\s*%\s*\)")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_LABELLED_VALUE = re.compile(r"\b([a-z][a-z _-]{2,30}?):\s*(\d+(?:\.\d+)?)\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Draft:
    title: str
    body: str
    citations: list[str] = field(default_factory=list)
    block_id: str = ""
    block_type: str = "paragraph"
    owner: str = ""
    source_ref: str = ""
    readers: list[str] = field(default_factory=list)
    writers: list[str] = field(default_factory=list)


@dataclass
class Issue:
    code: str
    message: str
    evidence: str = ""
    severity: int = 15          # points deducted from the critic score


@dataclass
class Verdict:
    passed: bool
    score: float
    issues: list[Issue] = field(default_factory=list)

    @property
    def rejection_report(self) -> str:
        if self.passed:
            return ""
        return "\n".join(f"- [{i.code}] {i.message}"
                         + (f" (evidence: {i.evidence!r})" if i.evidence else "")
                         for i in self.issues)


class Critic:
    """Deterministic checks over a draft; no model call anywhere."""

    def __init__(self, min_words: int = 40, max_words: int = 2000,
                 min_score: float = 70.0,
                 banned: list[str] | None = None) -> None:
        self.min_words, self.max_words = min_words, max_words
        self.min_score = min_score
        self.banned = banned if banned is not None else BANNED_CLAIMS

    def check(self, draft: Draft) -> Verdict:
        issues: list[Issue] = []
        issues += self._schema(draft)
        issues += self._citations(draft)
        issues += self._banned(draft)
        issues += self._length(draft)
        issues += self._numeric(draft)
        score = self._score(draft, issues)
        blocking = [i for i in issues if i.severity >= 15]
        return Verdict(passed=not blocking and score >= self.min_score,
                       score=score, issues=issues)

    # -- individual checks ----------------------------------------------
    def _schema(self, d: Draft) -> list[Issue]:
        out = []
        for name in ("title", "body", "block_id", "owner", "source_ref"):
            if not str(getattr(d, name)).strip():
                out.append(Issue("schema", f"missing required field: {name}"))
        if d.block_type not in {"paragraph", "code", "parameter", "policy",
                                "step", "table_row"}:
            out.append(Issue("schema", f"unknown block_type {d.block_type!r}"))
        for cite in d.citations:
            if not (cite.startswith(("http://", "https://"))
                    or re.match(r"^[\w.-]+[:/][\w./#-]+$", cite)):
                out.append(Issue("schema", "citation is not a URL or source ref",
                                 evidence=cite))
        return out

    def _citations(self, d: Draft) -> list[Issue]:
        out = []
        markers = {int(m) for m in _CITATION_MARKER.findall(d.body)}
        if not d.citations:
            out.append(Issue("citation_missing",
                             "draft carries no citations at all"))
        for marker in sorted(markers):
            if marker < 1 or marker > len(d.citations):
                out.append(Issue("citation_dangling",
                                 f"marker [{marker}] has no matching citation"))
        for sentence in re.split(r"(?<=[.!?])\s+", d.body):
            if _NUMBER.search(sentence) and not _CITATION_MARKER.search(sentence):
                out.append(Issue(
                    "citation_missing",
                    "sentence states a number without a citation marker",
                    evidence=sentence.strip()[:120]))
        return out

    def _banned(self, d: Draft) -> list[Issue]:
        text = f"{d.title}\n{d.body}".lower()
        return [Issue("banned_claim", f"banned claim phrase: {phrase!r}",
                      evidence=phrase)
                for phrase in self.banned if phrase in text]

    def _length(self, d: Draft) -> list[Issue]:
        words = len(d.body.split())
        if words < self.min_words:
            return [Issue("too_short",
                          f"body has {words} words, minimum is {self.min_words}")]
        if words > self.max_words:
            return [Issue("too_long",
                          f"body has {words} words, maximum is {self.max_words}")]
        return []

    def _numeric(self, d: Draft) -> list[Issue]:
        out = []
        for part, whole, _words, stated in _PERCENT_OF.findall(d.body):
            part, whole, stated = float(part), float(whole), float(stated)
            if whole == 0:
                out.append(Issue("numeric", "percentage of zero is undefined"))
                continue
            actual = 100.0 * part / whole
            if abs(actual - stated) > 1.0:
                out.append(Issue(
                    "numeric",
                    f"{part:g} of {whole:g} is {actual:.1f}%, not {stated:g}%",
                    evidence=f"{part:g} of {whole:g} ({stated:g}%)"))
        for value in _PERCENT.findall(d.body):
            if float(value) > 100.0:
                out.append(Issue("numeric",
                                 f"percentage above 100: {value}%",
                                 evidence=f"{value}%"))
        seen: dict[str, float] = {}
        for label, value in _LABELLED_VALUE.findall(d.body.lower()):
            label, value = label.strip(), float(value)
            if label in seen and seen[label] != value:
                out.append(Issue(
                    "numeric",
                    f"conflicting values for {label!r}: {seen[label]:g} vs {value:g}"))
            seen[label] = value
        return out

    def _score(self, d: Draft, issues: list[Issue]) -> float:
        """Text-analysis score: deductions, readability, diversity, grounding."""
        score = 100.0 - sum(i.severity for i in issues)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", d.body) if s.strip()]
        words = re.findall(r"[a-z']+", d.body.lower())
        if sentences and words:
            avg_len = len(words) / len(sentences)
            if avg_len > 30:                      # hard-to-read sentences
                score -= min(15.0, (avg_len - 30) * 0.5)
            diversity = len(set(words)) / len(words)
            if diversity < 0.35:                  # repetitive filler
                score -= 10.0
            lengths = [len(s.split()) for s in sentences]
            if len(lengths) > 2 and statistics.pstdev(lengths) < 1.0:
                score -= 5.0                      # metronomic, likely padded
        if d.citations and sentences:
            density = len(_CITATION_MARKER.findall(d.body)) / len(sentences)
            if density < 0.2:
                score -= 5.0
        return max(0.0, min(100.0, round(score, 1)))


_REPLACEMENTS = {
    "guaranteed": "expected", "100% secure": "reviewed for security",
    "risk-free": "lower-risk", "risk free": "lower-risk",
    "never fails": "rarely fails", "always works": "works in tested cases",
    "unhackable": "hardened", "revolutionary": "new",
    "world-class": "measured", "best-in-class": "measured",
    "seamless": "documented", "zero downtime guaranteed": "high availability",
}


class Writer:
    """Deterministic reviser: fixes exactly what the critic flagged."""

    def revise(self, draft: Draft, verdict: Verdict) -> Draft:
        body, title = draft.body, draft.title
        citations = list(draft.citations)
        for issue in verdict.issues:
            if issue.code == "banned_claim":
                phrase = issue.evidence
                replacement = _REPLACEMENTS.get(phrase, "measured")
                body = re.sub(re.escape(phrase), replacement, body,
                              flags=re.IGNORECASE)
                title = re.sub(re.escape(phrase), replacement, title,
                               flags=re.IGNORECASE)
            elif issue.code == "numeric":
                body = self._fix_numeric(body)
            elif issue.code == "citation_missing":
                if not citations and draft.source_ref:
                    citations.append(draft.source_ref)
                body = self._cite_numeric_sentences(body, len(citations))
            elif issue.code == "citation_dangling":
                body = _CITATION_MARKER.sub(
                    lambda m: m.group(0)
                    if 1 <= int(m.group(1)) <= len(citations) else "[1]"
                    if citations else "", body)
            elif issue.code == "too_short":
                body = body.rstrip() + (
                    " Readers can verify each statement against the cited "
                    "source, and owners review this record whenever the "
                    "source system changes behaviour, limits, or ownership. "
                    "Operators repeat the check on a fixed schedule and "
                    "record the check date on the block itself.")
                if citations:
                    body += " [1]"
            elif issue.code == "too_long":
                body = " ".join(body.split()[:1500])
        return replace(draft, title=title, body=body, citations=citations)

    @staticmethod
    def _fix_numeric(body: str) -> str:
        def fix(match: re.Match) -> str:
            part, whole = float(match.group(1)), float(match.group(2))
            if whole == 0:
                return match.group(0)
            return (f"{part:g} of {whole:g}{match.group(3)} "
                    f"({100.0 * part / whole:.0f}%)")
        body = _PERCENT_OF.sub(fix, body)
        return _PERCENT.sub(
            lambda m: m.group(0) if float(m.group(1)) <= 100 else "100%", body)

    @staticmethod
    def _cite_numeric_sentences(body: str, citation_count: int) -> str:
        if citation_count == 0:
            return body
        out = []
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            if _NUMBER.search(sentence) and not _CITATION_MARKER.search(sentence):
                sentence = sentence.rstrip()
                if sentence.endswith((".", "!", "?")):
                    sentence = sentence[:-1] + f" [{citation_count}]" + sentence[-1]
                else:
                    sentence += f" [{citation_count}]"
            out.append(sentence)
        return " ".join(out)


class ReviewLog:
    """SQLite record of every verdict and escalation in the loop."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS review_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, block_id TEXT,
                    turn INTEGER, passed INTEGER, score REAL, issues TEXT,
                    recorded_at TEXT);
                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, block_id TEXT,
                    owner TEXT, reason TEXT, draft TEXT, recorded_at TEXT);""")

    def record_verdict(self, block_id: str, turn: int, verdict: Verdict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO review_feedback(block_id,turn,passed,score,issues,"
                "recorded_at) VALUES (?,?,?,?,?,?)",
                (block_id, turn, int(verdict.passed), verdict.score,
                 json.dumps([vars(i) for i in verdict.issues]), _now()))

    def record_escalation(self, draft: Draft, owner: str, reason: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO escalations(block_id,owner,reason,draft,recorded_at)"
                " VALUES (?,?,?,?,?)",
                (draft.block_id, owner, reason,
                 json.dumps(vars(draft)), _now()))

    def feedback(self, block_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM review_feedback WHERE block_id=? ORDER BY turn",
                (block_id,)).fetchall()
        return [dict(r) for r in rows]

    def escalations(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM escalations").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()


@dataclass
class PublishResult:
    status: str                 # "published" or "escalated"
    turns: int
    verdicts: list[Verdict]
    block: Block | None = None
    owner: str = ""             # escalation owner when status == "escalated"


def publish_checked(draft: Draft, writer: Writer, critic: Critic,
                    store: BlockStore, owner: str, max_turns: int = 3,
                    log: ReviewLog | None = None) -> PublishResult:
    """Listing 6.3 control flow: publish only after deterministic checks pass."""
    log = log or ReviewLog()
    verdicts: list[Verdict] = []
    current = draft
    for turn in range(1, max_turns + 1):
        verdict = critic.check(current)
        verdicts.append(verdict)
        log.record_verdict(current.block_id, turn, verdict)
        if verdict.passed:
            block = Block(
                block_id=current.block_id, block_type=current.block_type,
                body=f"# {current.title}\n\n{current.body}",
                owner=current.owner or owner, source_ref=current.source_ref,
                readers=current.readers, writers=current.writers or [owner],
                author="writer-agent")
            try:
                store.create(block, actor=owner)
            except ValueError:
                block = store.update(block.block_id, block.body, actor=owner,
                                     source_ref=block.source_ref)
            return PublishResult("published", turn, verdicts, block=block)
        current = writer.revise(current, verdict)
    log.record_escalation(current, owner,
                          f"critic still failing after {max_turns} turns")
    return PublishResult("escalated", max_turns, verdicts, owner=owner)
