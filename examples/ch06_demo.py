"""Chapter 6 demo: typed blocks (6.1), webhook receiver (6.2),
writer-critic loop (6.3).  Run: PYTHONPATH=src python3 examples/ch06_demo.py
"""
import json
import os
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agentic_enterprise.ch06.blocks import Block, BlockStore
from agentic_enterprise.ch06.webhook import (JobQueue, process_jobs, sign,
                                             start_server)
from agentic_enterprise.ch06.writer_critic import (Critic, Draft, ReviewLog,
                                                   Writer, publish_checked)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = BlockStore(os.path.join(tmp, "blocks.db"))

        # 6.1 -- typed block with provenance, ACLs, version history.
        store.create(Block(
            block_id="svc-payments", block_type="paragraph",
            body="Payments retries failed webhooks 3 times [1].",
            owner="payments-team", source_ref="commit:abc123",
            author="agent-7", readers=["support", "payments-team"],
            writers=["payments-team"]), actor="payments-team")
        v2 = store.update("svc-payments",
                          "Payments retries failed webhooks 5 times [1].",
                          actor="payments-team", source_ref="commit:def456")
        assert v2.version == 2 and v2.supersedes == "svc-payments@v1"
        assert v2.verify_hash()
        try:
            store.get("svc-payments", {"marketing"})
            raise AssertionError("ACL should have denied marketing")
        except PermissionError:
            pass
        print(f"6.1 block svc-payments at v{v2.version}, "
              f"hash {v2.hash[:12]}..., ACL enforced, "
              f"history versions {[h['version'] for h in store.history('svc-payments', {'support'})]}")

        # 6.2 -- signed webhook -> 202 -> queue -> worker -> block.
        secret = b"demo-secret"
        queue = JobQueue(os.path.join(tmp, "jobs.db"))
        server, _thread, url = start_server(secret, queue)
        payload = {"action": "merged",
                   "pull_request": {
                       "title": "Fix PAY-123 webhook retries",
                       "body": "Retries for the payments webhook queue; "
                               "contact ops@example.com"}}
        body = json.dumps(payload).encode()
        for attempt in (1, 2):        # second delivery is a duplicate
            request = urllib.request.Request(
                url, data=body, method="POST",
                headers={"X-Hub-Signature-256": sign(secret, body),
                         "X-GitHub-Event": "pull_request",
                         "X-GitHub-Delivery": "demo-delivery-1"})
            with urllib.request.urlopen(request, timeout=5) as response:
                reply = json.loads(response.read())
                print(f"6.2 delivery {attempt}: HTTP {response.status} "
                      f"{reply['status']}")
                assert response.status == 202
        server.shutdown()
        server.server_close()
        assert queue.counts() == {"pending": 1}, queue.counts()
        results = process_jobs(queue, store)
        assert results[0]["entities"]["tickets"] == ["PAY-123"]
        assert queue.counts() == {"done": 1}
        print(f"6.2 worker extracted keywords={results[0]['keywords'][:4]} "
              f"tickets={results[0]['entities']['tickets']} "
              f"-> block {results[0]['block_id']}")

        # 6.3 -- writer-critic loop repairs, then publishes.
        draft = Draft(
            title="Webhook retry policy",
            body=("Our seamless retry service is guaranteed to recover. "
                  "The queue replayed 30 of 50 events (90%) during the "
                  "incident review last week [1]. Operators now inspect "
                  "the dead letter queue every morning before standup, "
                  "and engineers record each replay in the service block."),
            citations=["commit:def456"], block_id="doc-retry-policy",
            owner="payments-team", source_ref="commit:def456",
            writers=["payments-team"])
        log = ReviewLog(os.path.join(tmp, "reviews.db"))
        result = publish_checked(draft, Writer(), Critic(), store,
                                 owner="payments-team", max_turns=3, log=log)
        assert result.status == "published", result.verdicts[-1].issues
        assert "(60%)" in result.block.body
        print(f"6.3 published after {result.turns} turns; scores "
              f"{[v.score for v in result.verdicts]}; "
              f"feedback rows {len(log.feedback('doc-retry-policy'))}")
        print("ch06 demo OK")


if __name__ == "__main__":
    main()
