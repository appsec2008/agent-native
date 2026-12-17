"""Tests for Chapter 6 listings 6.1-6.3."""
import json
import unittest
import urllib.request

from agentic_enterprise.ch06.blocks import Block, BlockStore
from agentic_enterprise.ch06.webhook import (JobQueue, analyse_payload,
                                             process_jobs, sign, start_server,
                                             verify_signature)
from agentic_enterprise.ch06.writer_critic import (Critic, Draft, ReviewLog,
                                                   Writer, publish_checked)

GOOD_BODY = (
    "The payments service retries failed webhooks 3 times before it parks "
    "the event in a dead letter queue [1]. Operators inspect the queue "
    "each morning and replay events after the receiving service recovers. "
    "Engineers record the retry budget in the service block so readers "
    "and agents share one checked value instead of separate guesses.")


def make_block(**overrides):
    fields = dict(block_id="svc-payments", block_type="paragraph",
                  body="Payments retries webhooks three times.",
                  owner="payments-team", source_ref="commit:abc123",
                  author="agent-7", readers=["support", "payments-team"],
                  writers=["payments-team"])
    fields.update(overrides)
    return Block(**fields)


class TestBlocks(unittest.TestCase):
    def setUp(self):
        self.store = BlockStore()

    def tearDown(self):
        self.store.close()

    def test_create_and_permission_checked_retrieval(self):
        block = self.store.create(make_block(), actor="payments-team")
        self.assertTrue(block.verify_hash())
        fetched = self.store.get("svc-payments", {"support"})
        self.assertEqual(fetched.author, "agent-7")
        with self.assertRaises(PermissionError):
            self.store.get("svc-payments", {"marketing"})

    def test_public_readers_when_acl_empty(self):
        self.store.create(make_block(block_id="open", readers=[]),
                          actor="payments-team")
        self.assertEqual(self.store.get("open", {"anyone"}).block_id, "open")

    def test_update_versions_and_supersedes(self):
        self.store.create(make_block(), actor="payments-team")
        v2 = self.store.update("svc-payments", "Payments retries 5 times.",
                               actor="payments-team",
                               source_ref="commit:def456")
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.supersedes, "svc-payments@v1")
        self.assertTrue(v2.verify_hash())
        history = self.store.history("svc-payments", {"support"})
        self.assertEqual([h["version"] for h in history], [1, 2])
        self.assertNotEqual(history[0]["hash"], history[1]["hash"])

    def test_writer_acl_enforced(self):
        self.store.create(make_block(), actor="payments-team")
        with self.assertRaises(PermissionError):
            self.store.update("svc-payments", "hijack", actor="marketing")
        with self.assertRaises(PermissionError):
            self.store.create(make_block(block_id="x"), actor="marketing")

    def test_duplicate_and_validation(self):
        self.store.create(make_block(), actor="payments-team")
        with self.assertRaises(ValueError):
            self.store.create(make_block(), actor="payments-team")
        with self.assertRaises(ValueError):
            make_block(block_type="essay")
        with self.assertRaises(ValueError):
            make_block(source_ref="")

    def test_search_filters_by_acl(self):
        self.store.create(make_block(), actor="payments-team")
        self.store.create(make_block(block_id="secret", readers=["legal"],
                                     body="Payments litigation hold notes."),
                          actor="payments-team")
        hits = self.store.search("Payments", {"support"})
        self.assertEqual([b.block_id for b in hits], ["svc-payments"])


class TestWebhook(unittest.TestCase):
    SECRET = b"test-secret"

    def setUp(self):
        self.queue = JobQueue()
        self.store = BlockStore()
        self.server, self.thread, self.url = start_server(self.SECRET,
                                                          self.queue)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.queue.close()
        self.store.close()

    def post(self, payload, event_id="delivery-1", secret=None, sign_it=True):
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json",
                   "X-GitHub-Event": "push", "X-GitHub-Delivery": event_id}
        if sign_it:
            headers["X-Hub-Signature-256"] = sign(secret or self.SECRET, body)
        request = urllib.request.Request(self.url, data=body, headers=headers,
                                         method="POST")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_signature_verification(self):
        body = b'{"a": 1}'
        self.assertTrue(verify_signature(self.SECRET, body,
                                         sign(self.SECRET, body)))
        self.assertFalse(verify_signature(self.SECRET, body, "sha256=deadbeef"))
        self.assertFalse(verify_signature(self.SECRET, body, ""))

    def test_accept_queue_dedup_and_process(self):
        payload = {"action": "merged",
                   "pull_request": {"title": "Fix PAY-123 webhook retries",
                                    "body": "Retries retries retries for "
                                            "the payments webhook queue. "
                                            "Contact ops@example.com"}}
        status, reply = self.post(payload)
        self.assertEqual(status, 202)
        self.assertEqual(reply["status"], "queued")
        # Duplicate delivery: acknowledged again, queued once.
        status, reply = self.post(payload)
        self.assertEqual(status, 202)
        self.assertEqual(reply["status"], "duplicate")
        self.assertEqual(self.queue.counts(), {"pending": 1})

        results = process_jobs(self.queue, self.store)
        self.assertEqual(len(results), 1)
        self.assertIn("PAY-123", results[0]["entities"]["tickets"])
        self.assertIn("ops@example.com", results[0]["entities"]["emails"])
        self.assertIn("retries", results[0]["keywords"])
        self.assertEqual(self.queue.counts(), {"done": 1})
        block = self.store.get("webhook-delivery-1", {"anyone"})
        self.assertIn("PAY-123", block.body)
        self.assertEqual(block.source_ref, "webhook:delivery-1")

    def test_bad_signature_rejected_and_not_queued(self):
        status, _ = self.post({"x": 1}, secret=b"wrong-secret")
        self.assertEqual(status, 401)
        status, _ = self.post({"x": 1}, sign_it=False)
        self.assertEqual(status, 401)
        self.assertEqual(self.queue.counts(), {})

    def test_analyse_payload_entities(self):
        analysis = analyse_payload(
            {"title": "Ada Lovelace reviewed OPS-42",
             "body": "See https://example.com/runbook for details"})
        self.assertEqual(analysis["entities"]["tickets"], ["OPS-42"])
        self.assertIn("Ada Lovelace", analysis["entities"]["names"])
        self.assertGreater(analysis["word_count"], 5)


class TestWriterCritic(unittest.TestCase):
    def draft(self, body=GOOD_BODY, **overrides):
        fields = dict(title="Webhook retries", body=body,
                      citations=["commit:abc123"], block_id="doc-retries",
                      owner="payments-team", source_ref="commit:abc123",
                      writers=["payments-team"])
        fields.update(overrides)
        return Draft(**fields)

    def test_good_draft_passes_and_publishes(self):
        store, log = BlockStore(), ReviewLog()
        result = publish_checked(self.draft(), Writer(), Critic(), store,
                                 owner="payments-team", log=log)
        self.assertEqual(result.status, "published")
        self.assertEqual(result.turns, 1)
        self.assertGreaterEqual(result.verdicts[0].score, 70)
        block = store.get("doc-retries", {"anyone"})
        self.assertIn("Webhook retries", block.body)

    def test_critic_catches_banned_numeric_and_citation_faults(self):
        body = ("Our seamless platform is guaranteed to work. "
                "Adoption reached 30 of 50 teams (90%) last quarter. "
                "Uptime hit 140% in the same period, which readers "
                "should treat as a plain drafting error in this record.")
        verdict = Critic().check(self.draft(body=body, citations=[]))
        codes = {i.code for i in verdict.issues}
        self.assertFalse(verdict.passed)
        self.assertIn("banned_claim", codes)
        self.assertIn("numeric", codes)
        self.assertIn("citation_missing", codes)

    def test_writer_repairs_and_loop_publishes(self):
        body = ("Our seamless retry service is guaranteed to recover. "
                "The queue replayed 30 of 50 events (90%) during the "
                "incident review last week [1]. Operators now inspect "
                "the dead letter queue every morning before standup, "
                "and engineers record each replay in the service block.")
        store, log = BlockStore(), ReviewLog()
        result = publish_checked(self.draft(body=body), Writer(), Critic(),
                                 store, owner="payments-team", max_turns=3,
                                 log=log)
        self.assertEqual(result.status, "published")
        self.assertGreaterEqual(result.turns, 2)
        published = store.get("doc-retries", {"anyone"}).body
        self.assertNotIn("seamless", published.lower())
        self.assertIn("(60%)", published)
        feedback = log.feedback("doc-retries")
        self.assertEqual(len(feedback), result.turns)
        self.assertEqual(feedback[-1]["passed"], 1)

    def test_unfixable_draft_escalates_without_publishing(self):
        # Schema fault the writer cannot repair: no source reference.
        store, log = BlockStore(), ReviewLog()
        result = publish_checked(self.draft(source_ref=""), Writer(),
                                 Critic(), store, owner="payments-team",
                                 max_turns=2, log=log)
        self.assertEqual(result.status, "escalated")
        self.assertEqual(result.owner, "payments-team")
        self.assertEqual(store.count(), 0)
        self.assertEqual(len(log.escalations()), 1)

    def test_conflicting_labelled_values_flagged(self):
        body = GOOD_BODY + " Retry budget: 3 attempts. Retry budget: 7 attempts."
        verdict = Critic().check(self.draft(body=body))
        self.assertIn("numeric", {i.code for i in verdict.issues})


if __name__ == "__main__":
    unittest.main()
