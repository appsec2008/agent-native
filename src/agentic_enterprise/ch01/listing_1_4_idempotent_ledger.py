"""Listing 1.4 (Chapter 1): idempotent ledger debit.

Chapter intent: execute the balance check, idempotency check, and debit
in one atomic server-side operation, in integer units, with each
idempotency key bound to its request cost; a duplicate returns the
original receipt and key reuse with a different cost is rejected.

The chapter shows this as a Redis Lua script (kept verbatim below as
``REDIS_LUA_DEBIT``). Redis is not a dependency of this repository, so
the runnable implementation reproduces exactly those semantics on SQLite:
``BEGIN IMMEDIATE`` serialises writers, the idempotency key is UNIQUE,
and check-plus-debit commit or roll back together. The concurrency tests
fire duplicate debits from many threads and assert a single debit.
"""
from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass

# The Listing 1.4 Redis Lua script. KEYS[1]=balance key, KEYS[2]=request
# record key; ARGV[1]=cost (integer milli-AWU), ARGV[2]=idempotency key.
# Returns {status, balance_after}: status 1=debited, 0=duplicate,
# -1=insufficient funds, -2=key reused with a different cost.
REDIS_LUA_DEBIT = """
local balance_key = KEYS[1]
local request_key = KEYS[2]
local cost = tonumber(ARGV[1])
local prior = redis.call('HGET', request_key, 'cost')
if prior then
  if tonumber(prior) ~= cost then
    return {-2, tonumber(redis.call('GET', balance_key) or '0')}
  end
  return {0, tonumber(redis.call('HGET', request_key, 'balance_after'))}
end
local balance = tonumber(redis.call('GET', balance_key) or '0')
if balance < cost then
  return {-1, balance}
end
local after = redis.call('DECRBY', balance_key, cost)
redis.call('HSET', request_key, 'cost', cost, 'balance_after', after)
return {1, after}
""".strip()


class LedgerError(Exception):
    """Base class for ledger rejections."""


class InsufficientFunds(LedgerError):
    def __init__(self, account_id: str, balance: int, cost: int) -> None:
        super().__init__(
            f"account {account_id}: balance {balance} < cost {cost} milli-AWU")
        self.balance, self.cost = balance, cost


class IdempotencyConflict(LedgerError):
    """Key reused with a different account or cost."""


@dataclass(frozen=True)
class DebitReceipt:
    idempotency_key: str
    account_id: str
    cost_milli_awu: int
    balance_after_milli_awu: int
    duplicate: bool = False


class IdempotentLedger:
    """SQLite implementation of the Listing 1.4 Lua semantics."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._local = threading.local()
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS awu_accounts(
                    account_id TEXT PRIMARY KEY,
                    balance_milli_awu INTEGER NOT NULL
                        CHECK (balance_milli_awu >= 0));
                CREATE TABLE IF NOT EXISTS awu_debits(
                    idempotency_key TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL, cost_milli_awu INTEGER NOT NULL,
                    balance_after_milli_awu INTEGER NOT NULL);
                """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def open_account(self, account_id: str, balance_milli_awu: int) -> None:
        if balance_milli_awu < 0:
            raise ValueError("opening balance must be >= 0")
        with self._connect() as conn:
            conn.execute("INSERT INTO awu_accounts VALUES (?,?)",
                         (account_id, balance_milli_awu))

    def balance(self, account_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT balance_milli_awu FROM awu_accounts WHERE account_id=?",
                (account_id,)).fetchone()
        if row is None:
            raise LedgerError(f"unknown account {account_id!r}")
        return int(row[0])

    def debit(self, account_id: str, cost_milli_awu: int,
              idempotency_key: str) -> DebitReceipt:
        """Atomically check idempotency + balance, then debit (or replay)."""
        if isinstance(cost_milli_awu, bool) or not isinstance(cost_milli_awu, int):
            raise TypeError("cost must be integer milli-AWU")
        if cost_milli_awu <= 0:
            raise ValueError("cost must be positive")
        if not idempotency_key or len(idempotency_key) > 255:
            raise ValueError("idempotency_key must be 1-255 characters")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")  # one writer at a time
            prior = conn.execute(
                "SELECT * FROM awu_debits WHERE idempotency_key=?",
                (idempotency_key,)).fetchone()
            if prior is not None:
                if (prior["account_id"] != account_id
                        or prior["cost_milli_awu"] != cost_milli_awu):
                    raise IdempotencyConflict(
                        f"key {idempotency_key!r} already bound to account "
                        f"{prior['account_id']} cost {prior['cost_milli_awu']}")
                conn.execute("COMMIT")
                return DebitReceipt(idempotency_key, account_id, cost_milli_awu,
                                    int(prior["balance_after_milli_awu"]),
                                    duplicate=True)
            row = conn.execute(
                "SELECT balance_milli_awu FROM awu_accounts WHERE account_id=?",
                (account_id,)).fetchone()
            if row is None:
                raise LedgerError(f"unknown account {account_id!r}")
            balance = int(row[0])
            if balance < cost_milli_awu:
                raise InsufficientFunds(account_id, balance, cost_milli_awu)
            after = balance - cost_milli_awu
            conn.execute("UPDATE awu_accounts SET balance_milli_awu=?"
                         " WHERE account_id=?", (after, account_id))
            conn.execute("INSERT INTO awu_debits VALUES (?,?,?,?)",
                         (idempotency_key, account_id, cost_milli_awu, after))
            conn.execute("COMMIT")
            return DebitReceipt(idempotency_key, account_id, cost_milli_awu, after)
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
