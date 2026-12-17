"""Listing 8.3 -- Sentiment and repetition escalation trigger.

A second gate beside policy validation: support leaders track negative
sentiment, repeated questions and turn count, and the runtime escalates
to a person when a customer repeats the same request, expresses distress,
or carries a vulnerability signal (debt, fraud fear, bereavement).
Sentiment is a lexicon scorer implemented here -- weighted words,
intensifiers and negation -- so thresholds stay inspectable and testable.
Conversation state lives in SQLite; the human receives the transcript
summary, signals and escalation reasons, and the customer does not repeat
information after handoff.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

LEXICON: dict[str, float] = {
    # negative
    "angry": -0.8, "furious": -1.0, "frustrated": -0.8, "terrible": -0.9,
    "awful": -0.9, "horrible": -0.9, "useless": -0.8, "broken": -0.6,
    "wrong": -0.5, "bad": -0.6, "worst": -1.0, "hate": -0.9,
    "disappointed": -0.7, "annoyed": -0.6, "upset": -0.7, "worried": -0.6,
    "scared": -0.8, "afraid": -0.7, "desperate": -0.9, "stuck": -0.5,
    "terrified": -0.9, "distressed": -0.8, "panicking": -0.9,
    "hopeless": -0.9, "overwhelmed": -0.7,
    "waiting": -0.3, "slow": -0.4, "failed": -0.7, "failure": -0.7,
    "error": -0.4, "problem": -0.4, "issue": -0.3, "complaint": -0.6,
    "unacceptable": -0.9, "ridiculous": -0.8, "shame": -0.7,
    "lost": -0.5, "missing": -0.5, "charged": -0.3, "refund": -0.2,
    "help": -0.1, "please": 0.1, "urgent": -0.4, "emergency": -0.7,
    # positive
    "thanks": 0.7, "thank": 0.7, "great": 0.8, "excellent": 0.9,
    "perfect": 0.9, "happy": 0.8, "glad": 0.7, "good": 0.6, "nice": 0.6,
    "resolved": 0.8, "fixed": 0.7, "works": 0.5, "love": 0.9,
    "appreciate": 0.7, "helpful": 0.7, "wonderful": 0.9, "brilliant": 0.9,
}
INTENSIFIERS = {"very": 1.5, "really": 1.4, "extremely": 1.8, "so": 1.3,
                "absolutely": 1.6, "totally": 1.4}
NEGATIONS = {"not", "never", "no", "n't", "cannot", "can't", "dont", "don't"}

VULNERABILITY_SIGNALS: dict[str, list[str]] = {
    "debt": ["debt", "overdraft", "can't afford", "cannot afford",
             "behind on payments", "bailiff", "bankrupt", "arrears",
             "eviction", "homeless"],
    "fraud": ["fraud", "scam", "stolen", "unauthorised", "unauthorized",
              "hacked", "phishing", "identity theft", "emptied my account"],
    "bereavement": ["died", "passed away", "bereavement", "funeral",
                    "deceased", "widow", "widower", "lost my husband",
                    "lost my wife", "lost my mother", "lost my father"],
    "illness": ["hospital", "cancer", "terminal", "disabled", "disability",
                "mental health", "depression", "anxiety"],
}
# Signals that escalate on their own when sentiment is also negative.
HARD_SIGNALS = {"debt", "fraud", "bereavement"}


def sentiment_score(text: str) -> float:
    """Lexicon sentiment in [-1, 1]; negation flips, intensifiers scale."""
    tokens = re.findall(r"[a-z']+", text.lower())
    total, hits = 0.0, 0
    for i, token in enumerate(tokens):
        if token not in LEXICON:
            continue
        weight = LEXICON[token]
        window = tokens[max(0, i - 3):i]
        if any(w in NEGATIONS for w in window):
            weight = -weight * 0.9
        for w in window:
            if w in INTENSIFIERS:
                weight *= INTENSIFIERS[w]
        total += max(-1.2, min(1.2, weight))
        hits += 1
    if hits == 0:
        return 0.0
    return max(-1.0, min(1.0, total / max(1.0, hits ** 0.5)))


def vulnerability_signals(text: str) -> dict[str, list[str]]:
    lowered = text.lower()
    found: dict[str, list[str]] = {}
    for category, phrases in VULNERABILITY_SIGNALS.items():
        hits = [p for p in phrases if p in lowered]
        if hits:
            found[category] = hits
    return found


def shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def repetition_score(messages: list[str]) -> tuple[float, int]:
    """Max shingle-Jaccard of the latest message vs earlier ones, and how
    many earlier messages it near-duplicates (>= 0.8)."""
    if len(messages) < 2:
        return 0.0, 0
    latest = shingles(messages[-1])
    scores = [jaccard(latest, shingles(m)) for m in messages[:-1]]
    return max(scores), sum(1 for s in scores if s >= 0.8)


@dataclass
class EscalationDecision:
    escalate: bool
    reasons: list[str] = field(default_factory=list)
    avg_sentiment: float = 0.0
    latest_sentiment: float = 0.0
    max_repetition: float = 0.0
    repeat_count: int = 0
    signals: dict[str, list[str]] = field(default_factory=dict)
    turn_count: int = 0


@dataclass(frozen=True)
class Thresholds:
    negative_sentiment: float = -0.35     # mean over the recent window
    repetition: float = 0.8               # shingle Jaccard
    repeats_to_escalate: int = 2
    max_turns_without_progress: int = 8
    recent_window: int = 3


def assess_messages(customer_messages: list[str],
                    thresholds: Thresholds = Thresholds()) -> EscalationDecision:
    """Pure assessment over the customer's messages, oldest first."""
    if not customer_messages:
        return EscalationDecision(False, ["no customer messages yet"])
    scores = [sentiment_score(m) for m in customer_messages]
    recent = scores[-thresholds.recent_window:]
    avg = sum(recent) / len(recent)
    signals: dict[str, list[str]] = {}
    for message in customer_messages:
        for category, hits in vulnerability_signals(message).items():
            signals.setdefault(category, [])
            for hit in hits:
                if hit not in signals[category]:
                    signals[category].append(hit)
    max_rep, repeat_count = repetition_score(customer_messages)
    reasons: list[str] = []
    hard = HARD_SIGNALS & set(signals)
    if hard and min(scores[-2:]) <= 0:
        reasons.append(f"vulnerability signal with negative sentiment: "
                       f"{sorted(hard)}")
    if signals and avg <= thresholds.negative_sentiment:
        reasons.append(f"vulnerability signal {sorted(signals)} with mean "
                       f"sentiment {avg:.2f}")
    if max_rep >= thresholds.repetition \
            and repeat_count >= thresholds.repeats_to_escalate:
        reasons.append(f"customer repeated the same request "
                       f"{repeat_count + 1} times (similarity {max_rep:.2f})")
    if avg <= thresholds.negative_sentiment and len(customer_messages) >= 2:
        reasons.append(f"sustained negative sentiment: mean {avg:.2f} over "
                       f"the last {len(recent)} messages")
    if len(customer_messages) >= thresholds.max_turns_without_progress \
            and avg < 0:
        reasons.append(f"{len(customer_messages)} turns without resolution "
                       "and sentiment still negative")
    return EscalationDecision(
        escalate=bool(reasons), reasons=reasons or ["no escalation trigger met"],
        avg_sentiment=round(avg, 3), latest_sentiment=round(scores[-1], 3),
        max_repetition=round(max_rep, 3), repeat_count=repeat_count,
        signals=signals, turn_count=len(customer_messages))


class ConversationStore:
    """SQLite conversation state: messages, scores, signals, decisions."""

    def __init__(self, db_path: str = ":memory:",
                 thresholds: Thresholds = Thresholds()) -> None:
        self.thresholds = thresholds
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT, role TEXT, text TEXT,
                    sentiment REAL, signals TEXT, recorded_at TEXT);
                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT, reasons TEXT, signals TEXT,
                    avg_sentiment REAL, recorded_at TEXT);""")

    def add_message(self, conversation_id: str, role: str,
                    text: str) -> EscalationDecision:
        """Record one message and assess the conversation so far."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO messages(conversation_id,role,text,sentiment,"
                "signals,recorded_at) VALUES (?,?,?,?,?,?)",
                (conversation_id, role, text, sentiment_score(text),
                 json.dumps(vulnerability_signals(text)),
                 datetime.now(timezone.utc).isoformat()))
        decision = self.assess(conversation_id)
        if decision.escalate:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO escalations(conversation_id,reasons,signals,"
                    "avg_sentiment,recorded_at) VALUES (?,?,?,?,?)",
                    (conversation_id, json.dumps(decision.reasons),
                     json.dumps(decision.signals), decision.avg_sentiment,
                     datetime.now(timezone.utc).isoformat()))
        return decision

    def assess(self, conversation_id: str) -> EscalationDecision:
        with self._lock:
            rows = self._conn.execute(
                "SELECT text FROM messages WHERE conversation_id=?"
                " AND role='customer' ORDER BY id",
                (conversation_id,)).fetchall()
        return assess_messages([r["text"] for r in rows], self.thresholds)

    def transcript(self, conversation_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role,text,sentiment,signals,recorded_at FROM messages"
                " WHERE conversation_id=? ORDER BY id",
                (conversation_id,)).fetchall()
        return [dict(r) for r in rows]

    def escalations(self, conversation_id: str | None = None) -> list[dict]:
        with self._lock:
            if conversation_id:
                rows = self._conn.execute(
                    "SELECT * FROM escalations WHERE conversation_id=?"
                    " ORDER BY id", (conversation_id,)).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM escalations ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
