# The Agentic Native Enterprise — Companion Code

Fully functional implementations of every code listing in *The Agentic Native
Enterprise*. No listing is a placeholder or a demo stub: each module implements
the real logic its chapter describes, connected to real components — SQLite
databases with real transactions, HTTP servers and clients over localhost
sockets, HMAC signing and verification, SHA-256 hash chains and Merkle trees,
an AST security visitor, a Modbus TCP client and server speaking the wire
protocol, and Linux sandboxing (Bubblewrap and Landlock) where the host
supports it.

The code is Python 3.12, standard library only. There are no third-party
dependencies to install.

## Run the tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

195 tests cover every module: idempotent debits under thread contention,
forged-webhook rejection, change-feed crash/restart without duplicates or
loss, audit-chain tamper location, Merkle inclusion proofs, rate-limiter
contention, Modbus write refusal, watchdog trips and recovery, and more.

## Run the examples

Each chapter with listings has a runnable example that executes the real flow
against temporary databases and prints verifiable results:

```sh
PYTHONPATH=src python3 examples/ch01_demo.py
PYTHONPATH=src python3 examples/ch02_demo.py
PYTHONPATH=src python3 examples/ch03_demo.py
PYTHONPATH=src python3 examples/ch05_demo.py
PYTHONPATH=src python3 examples/ch06_demo.py
PYTHONPATH=src python3 examples/ch07_demo.py
PYTHONPATH=src python3 examples/ch08_demo.py
PYTHONPATH=src python3 examples/ch10_demo.py
```

Chapters 4, 9, 11, and 12 contain no code listings.

## Listing map

### Chapter 1 — The Agentic Business Model

| Listing | File | Implements |
|---|---|---|
| 1.1 | `src/agentic_enterprise/ch01/listing_1_1_awu.py` | Deterministic AWU calculation: weighted tokens, runtime-normalised latency, tool complexity, state-mutation risk multiplier, integer milli-AWU, Decimal tariff pricing |
| 1.2 | `src/agentic_enterprise/ch01/listing_1_2_refund_tool.py` | Refund tool JSON Schema, a working schema validator, and an idempotent SQLite refund service |
| 1.3 | `src/agentic_enterprise/ch01/listing_1_3_awu_estimate_tool.py` | Read-only AWU estimate tool over a SQLite usage ledger opened in read-only mode; never debits |
| 1.4 | `src/agentic_enterprise/ch01/listing_1_4_idempotent_ledger.py` | Idempotent ledger debit: atomic balance + idempotency check + debit, integer units, key bound to cost; ships the equivalent Redis Lua script |
| 1.5 | `src/agentic_enterprise/ch01/listing_1_5_state_binding.py` (+ `listing_1_5_apex.cls`) | Deterministic state binding: per-agent object/field permissions, parameterised queries, transition guards, commit + audit in one transaction; Apex source mirrors the logic |
| 1.6 | `src/agentic_enterprise/ch01/listing_1_6_webhook_receiver.py` | Authenticated webhook receiver: HMAC over exact bytes, replay window, typed payload, idempotent commit; signing client included |

### Chapter 2 — The Agentic Security Perimeter

| Listing | File | Implements |
|---|---|---|
| 2.1 | `src/agentic_enterprise/ch02/listing_2_1_query_tool.py` | Database query tool schema and safe executor over allowlisted SQLite views only |
| 2.2 | `src/agentic_enterprise/ch02/listing_2_2_ast_security.py` | AST security visitor (import allowlist, blocked calls/attributes) and a safe arithmetic evaluator |
| 2.3 | `src/agentic_enterprise/ch02/listing_2_3_policy_engine.py` (+ `policy.rego`) | Default-deny policy for agent tool calls; Rego text plus a Python engine with identical semantics |
| 2.4 | `src/agentic_enterprise/ch02/listing_2_4_state_machine.py` | State-machine validator with transitions, preconditions, and audited rejections |
| 2.5 | `src/agentic_enterprise/ch02/listing_2_5_bubblewrap.py` | Bubblewrap sandbox command builder, mount validation, and runner |
| 2.6 | `src/agentic_enterprise/ch02/listing_2_6_landlock.py` | Landlock ruleset planner and ctypes self-restriction via raw syscalls |

### Chapter 3 — The Agentic Context Fabric

| Listing | File | Implements |
|---|---|---|
| 3.1 | `src/agentic_enterprise/ch03/listing_3_1_change_data_feed.py` (+ `credit-ledger-change-data-feed.sql`) | Credit ledger with row-level change data feed written in the same transaction |
| 3.2 | `src/agentic_enterprise/ch03/listing_3_2_foreign_catalogue.py` (+ `supplier-catalogue-registration.sql`) | Foreign catalogue registry with per-identity grants and filter/projection pushdown |
| 3.3 | `src/agentic_enterprise/ch03/listing_3_3_streaming_job.py` | Checkpointed change-feed streaming indexer; restart resumes without duplicates or loss |
| 3.4 | `src/agentic_enterprise/ch03/listing_3_4_row_filter_mask.py` (+ `unity-catalog-row-filter.sql`) | Row filter and dynamic column masking enforced before results return, with audit |
| 3.5 | `src/agentic_enterprise/ch03/listing_3_5_ontology_action.py` (+ `palantir-ontology-action.ts`) | Ontology action catalogue with validation, preconditions, and transactional write-back |
| 3.6 | `src/agentic_enterprise/ch03/listing_3_6_hybrid_search.py` | Hybrid vector + BM25 search with metadata filters, narrow projection, latency budget |
| 3.7 | `src/agentic_enterprise/ch03/listing_3_7_drift_monitor.py` | Semantic drift monitor: centroid shift, Kolmogorov–Smirnov, population stability index |
| 3.8 | `src/agentic_enterprise/ch03/listing_3_8_governed_search_tool.py` | Governed search tool; identity bound at construction, filters before ranking |

### Chapter 5 — The Agentic Operational Harness

| Listing | File | Implements |
|---|---|---|
| 5.1 | `src/agentic_enterprise/ch05/listing_5_1_skill_manifest.py` (+ `invoice-reconcile.yaml`) | Skill manifest parser/validator, SQLite registry with version discipline, gateway tool allowlist |
| 5.2 | `src/agentic_enterprise/ch05/listing_5_2_spend_policy.py` | Market-aware spend policy with hard cap, leniency factor, audited decisions |
| 5.3 | `src/agentic_enterprise/ch05/listing_5_3_skill_routing.py` | Two-stage skill routing by domain centre, role permission, and similarity |
| 5.4 | `src/agentic_enterprise/ch05/listing_5_4_audit_log.py` | Append-only SHA-256 hash-chained audit log with tamper location |

### Chapter 6 — The Agentic Knowledge Mesh

| Listing | File | Implements |
|---|---|---|
| 6.1 | `src/agentic_enterprise/ch06/blocks.py` | Typed knowledge blocks with provenance, ACLs, content hash, version history in SQLite |
| 6.2 | `src/agentic_enterprise/ch06/webhook.py` | Signed webhook receiver with immediate acknowledgement and a deduplicating job queue |
| 6.3 | `src/agentic_enterprise/ch06/writer_critic.py` | Writer–critic loop publishing only after deterministic checks pass |

### Chapter 7 — The Sovereign Agentic Enterprise

| Listing | File | Implements |
|---|---|---|
| 7.1 | `src/agentic_enterprise/ch07/policy.py` (+ `policy.rego`) | Human-oversight policy: risk tiers, signed approval tokens, no self-approval, audited decisions |
| 7.2 | `src/agentic_enterprise/ch07/merkle.py` | Merkle audit trail with inclusion proofs, signed roots, append-only store |

### Chapter 8 — The Deflationary Agentic Enterprise

| Listing | File | Implements |
|---|---|---|
| 8.1 | `src/agentic_enterprise/ch08/edge.py` (+ `edge_limiter.go`) | Token-bucket edge rate limiter and sticky session router; Go implementation included |
| 8.2 | `src/agentic_enterprise/ch08/refund.py` | Versioned refund policy engine with logged decisions and historical replay |
| 8.3 | `src/agentic_enterprise/ch08/escalation.py` | Sentiment, repetition, and vulnerability escalation trigger over conversation state |
| 8.4 | `src/agentic_enterprise/ch08/fraud.py` | Dispute fraud risk scoring with explained contributions, bands, fairness check |
| 8.5 | `src/agentic_enterprise/ch08/arbitration.py` | Triage/arbitration crew with policy and human gates before money movement on a double-entry ledger |

### Chapter 10 — The Cyber-Physical Agentic Enterprise

| Listing | File | Implements |
|---|---|---|
| 10.1 | `src/agentic_enterprise/ch10/modbus_bridge.py` | Read-only Modbus TCP telemetry bridge (real wire protocol) plus a local Modbus server |
| 10.2 | `src/agentic_enterprise/ch10/edge_inference.py` | Edge inference loop: ridge regression on stored history, deterministic setpoint clamping |
| 10.3 | `src/agentic_enterprise/ch10/auction.py` | Quality-adjusted reverse auction scoring with full cost breakdowns and sensitivity |
| 10.4 | `src/agentic_enterprise/ch10/watchdog.py` | Hardware watchdog heartbeat supervisor with validation, trips, and recovery |

## Design notes and substitutions

Where a chapter names an external platform, the module implements the same
logic against a real local component with the same interface, and ships the
platform artefact (SQL, Rego, TypeScript, Apex, Go, YAML) alongside:

- **Redis (Listing 1.4):** the Lua script ships verbatim; identical atomic
  semantics run on SQLite (`BEGIN IMMEDIATE`, unique idempotency key).
- **Salesforce Apex (Listing 1.5):** Apex cannot run outside Salesforce, so
  the Python service is the executable form and the `.cls` file mirrors it.
- **CrewAI (Listings 1.3, 3.8, 8.5):** tools and roles keep the CrewAI shape
  (`name`, `description`, typed args, `run`) without the dependency; the
  arbitration crew uses deterministic role classes instead of LLM agents.
- **Open Policy Agent (Listings 2.3, 7.1):** Rego ships as written; a Python
  engine implements identical semantics with decision reasons.
- **Delta Lake / Unity Catalog / Palantir (Chapter 3):** change data feed,
  foreign catalogue, row filters, masks, and ontology actions run on SQLite
  with the same transactional guarantees; the SQL/TypeScript artefacts ship
  alongside.
- **Embeddings (Listings 3.6, 3.8, 5.3):** TF-IDF signed-hashing vectors are
  computed in code. They are lexical, not semantic: they do not match
  synonyms the way a learned embedding model does.
- **YAML (Listing 5.1):** the standard library has no YAML parser, so the
  module includes a purpose-built parser for the manifest shape that rejects
  anything outside it rather than misreading it.
- **Hardware-backed keys (Listings 7.1, 7.2):** HMAC keys stand in for
  hardware security module keys; SQLite triggers stand in for write-once
  storage.
- **Distributed counters (Listing 8.1):** an atomic SQLite counter store sits
  behind the same interface a Redis counter would use. The Go implementation
  mirrors the tested Python semantics.
- **Seccomp (Listing 2.5):** generating a BPF filter needs libseccomp, so the
  builder accepts a caller-supplied filter file descriptor and passes it to
  Bubblewrap; it never fabricates a filter.

Money is integer minor units (cents, milli-AWU) throughout; floats never carry
a balance. Every module documents its listing, intent, and substitutions in
its docstring.

## Layout

```
src/agentic_enterprise/   one package per chapter, one module per listing
tests/                    unittest suite, one file per chapter
examples/                 runnable end-to-end example per chapter
pyproject.toml            packaging metadata; no dependencies
```
