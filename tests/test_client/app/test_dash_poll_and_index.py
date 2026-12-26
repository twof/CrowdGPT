"""Tests for Dash.poll() endpoint error isolation and indexed journal builders."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.app import dash as cd  # noqa: E402


class DashPollErrorIsolationTests(unittest.TestCase):
    def _make_dash(self, tmp):
        return cd.Dash(tmp, push=lambda *a: None, server_fn=lambda: "http://coord.invalid", user_fn=lambda: "me")

    def test_timeout_on_stats_or_pending_or_daily_does_not_abort_remaining_polls(self):
        with tempfile.TemporaryDirectory() as tmp:
            dash = self._make_dash(tmp)
            dash.journal.add("task", ts=time.time() - 600, taskId="t1", pool="p_ok", chunk=7, round=3, poolSize=2)
            dash.journal.add("task_end", ts=time.time() - 300, taskId="t1", result="submitted")

            def fake_get(path, **params):
                if path == "/api/stats":
                    raise TimeoutError("stats timed out")
                if path == "/api/public_log" and params.get("type") == "submission":
                    raise TimeoutError("submission log timed out")
                if path == "/api/public_log" and params.get("type") == "pool_passed":
                    return {"events": [{"ts": time.time() - 10, "pool": "p_ok", "clients": 2, "submitted": 2, "survivors": 2}]}
                if path == "/api/public_log":
                    return {"events": []}
                if path == "/api/loss_history" and params.get("rounds") == 6:
                    raise TimeoutError("pending timed out")
                if path == "/api/loss_history":
                    return {"rounds": [{"round": 10, "ts": 1000, "loss": 3.5}], "pools": []}
                if path == "/api/leaderboard/daily" and params.get("days") == 7:
                    return {"leaderboard": [{"username": "me", "tokens": 500, "submissions": 2}], "totalTokens": 1000}
                if path == "/api/leaderboard/daily":
                    raise TimeoutError("daily timed out")
                if path == "/api/leaderboard":
                    return [{"username": "me", "totalTokens": 5000, "contributions": 42}]
                return None

            with mock.patch.object(dash, "_get", side_effect=fake_get):
                dash.poll()

            # Later endpoints still ran and succeeded despite earlier timeouts.
            self.assertEqual([r["round"] for r in dash.rounds], [10])
            self.assertEqual(dash.week_total, 1000)
            self.assertEqual(dash.cache.get("contributions"), 42)
            # Outcome still recorded even though submission log timed out.
            outcomes = [e for e in dash.journal.snapshot() if e.get("kind") == "outcome"]
            self.assertEqual([o["pool"] for o in outcomes], ["p_ok"])
            # Timed-out periodic endpoints recorded exponential backoff failures.
            self.assertEqual(dash._fails.get("pending"), 1)
            self.assertEqual(dash._fails.get("daily"), 1)

    def test_timeout_on_alltime_records_backoff_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            dash = self._make_dash(tmp)

            def fake_get(path, **params):
                if path == "/api/leaderboard":
                    raise TimeoutError("alltime timed out")
                if path == "/api/leaderboard/daily" and "days" not in params:
                    return {"leaderboard": [{"username": "me", "tokens": 100, "submissions": 1}]}
                return None

            with mock.patch.object(dash, "_get", side_effect=fake_get):
                dash.poll()

            self.assertEqual(dash._fails.get("alltime"), 1)
            self.assertEqual(len(dash.daily_rows or []), 1)

    def test_poll_exits_promptly_when_stop_is_signaled_mid_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            dash = self._make_dash(tmp)
            seen = []

            def fake_get(path, **params):
                seen.append(path)
                dash.stop()
                raise TimeoutError("stopping")

            with mock.patch.object(dash, "_get", side_effect=fake_get):
                dash.poll()
            self.assertEqual(seen, ["/api/stats"])


class DashJournalIndexTests(unittest.TestCase):
    def _build_large_journal(self, n_tasks=400, base_ts=1_700_000_000.0):
        items = []
        t = base_ts
        for i in range(n_tasks):
            items.append({"ts": t, "kind": "status", "s": "waiting"})
            items.append({"ts": t + 5, "kind": "waitnote", "text": "⏳ Pool matchmaking 1/2 (waiting for peers)"})
            t += 400
            tid = f"t{i}"
            pid = f"p{i}"
            items.append({"ts": t, "kind": "task", "taskId": tid, "pool": pid, "chunk": i, "steps": 480, "round": 10 + i // 10, "poolSize": 2})
            items.append({"ts": t + 1, "kind": "status", "s": "training"})
            if i % 7 == 0:
                items.append({"ts": t + 60, "kind": "log", "k": "bad",
                              "text": f"Round {10 + i // 10} ended before local training finished. Partial progress was not submitted."})
                items.append({"ts": t + 62, "kind": "status", "s": "waiting"})
            elif i % 11 == 0:
                items.append({"ts": t + 60, "kind": "status", "s": "idle"})
            else:
                items.append({"ts": t + 100, "kind": "status", "s": "uploading"})
                items.append({"ts": t + 105, "kind": "status", "s": "waiting"})
                items.append({"ts": t + 110, "kind": "task_end", "taskId": tid, "result": "submitted"})
                if i < n_tasks - 2:
                    items.append({"ts": t + 120, "kind": "outcome", "pool": pid, "chunk": i,
                                  "passed": (i % 5 != 0), "clients": 2, "submitted": 2, "survivors": 2 if i % 5 != 0 else 0})
            t += 200
        return items, t + 100

    def test_indexed_helpers_match_unindexed_helpers_on_mixed_journal(self):
        items, now = self._build_large_journal(n_tasks=80)
        idx = cd._JournalIndex(items)
        spans = cd.task_intervals(items, now, _idx=idx)
        self.assertEqual(len(spans), 80)
        for t, s, e, ended in spans:
            self.assertEqual(cd.task_result(t, items, now, _idx=idx), cd.task_result(t, items, now))
            self.assertEqual(cd.round_cut(items, s, e, _idx=idx), cd.round_cut(items, s, e))
            self.assertEqual(cd.short_reason(t, items, _idx=idx), cd.short_reason(t, items))
            self.assertEqual(cd._unsettled_upload(t, items, s, e, now, _idx=idx), cd._unsettled_upload(t, items, s, e, now))

        self.assertEqual(cd.build_tasks(items, now, limit=25, _idx=idx), cd.build_tasks(items, now, limit=25))
        self.assertEqual(cd.build_tasks(items, now, limit=0, _idx=idx), [])
        self.assertEqual(cd.build_strip(items, now, window=12 * 3600, _idx=idx), cd.build_strip(items, now, window=12 * 3600))
        self.assertEqual(cd.build_activity(items, now, limit=40, _idx=idx), cd.build_activity(items, now, limit=40))
        self.assertEqual(cd.build_last(items, now, _idx=idx), cd.build_last(items, now))
        self.assertEqual(cd.build_prev(items, now, _idx=idx), cd.build_prev(items, now))

    def test_indexed_helpers_match_unindexed_on_retries_and_equal_timestamps(self):
        items = [
            {"ts": 100.0, "kind": "task", "taskId": "t1", "pool": "p1", "chunk": 1},
            {"ts": 100.0, "kind": "status", "s": "training"},
            {"ts": 150.0, "kind": "status", "s": "idle"},
            {"ts": 200.0, "kind": "task", "taskId": "t1", "pool": "p1", "chunk": 1},
            {"ts": 210.0, "kind": "status", "s": "uploading"},
            {"ts": 220.0, "kind": "status", "s": "waiting"},
            {"ts": 220.0, "kind": "task_end", "taskId": "t1", "result": "submitted"},
            {"ts": 230.0, "kind": "outcome", "pool": "p1", "chunk": 1, "passed": True, "clients": 2, "submitted": 2, "survivors": 2},
        ]
        idx = cd._JournalIndex(items)
        spans = cd.task_intervals(items, 500.0, _idx=idx)
        self.assertEqual([(s, e, ended) for _, s, e, ended in spans], [(100.0, 150.0, True), (200.0, 220.0, True)])
        self.assertEqual(cd.task_result(spans[0][0], items, 500.0, _idx=idx), "abort")
        self.assertEqual(cd.task_result(spans[0][0], items, 500.0), "abort")
        self.assertEqual(cd.task_result(spans[1][0], items, 500.0, _idx=idx), "ok")
        self.assertEqual(cd.task_result(spans[1][0], items, 500.0), "ok")

    def test_large_14_day_journal_builds_quickly_without_quadratic_blowup(self):
        items, now = self._build_large_journal(n_tasks=500)
        t0 = time.perf_counter()
        idx = cd._JournalIndex(items)
        strip = cd.build_strip(items, now, window=12 * 3600, _idx=idx)
        tasks = cd.build_tasks(items, now, limit=60, _idx=idx)
        act = cd.build_activity(items, now, limit=60, _idx=idx)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(tasks), 60)
        self.assertEqual(len(act), 60)
        self.assertGreater(len(strip["segs"]), 10)
        # 500 tasks (~3,500 journal rows) should finish well under 1 s even on slow CI runners.
        self.assertLess(elapsed, 2.0, f"journal index took {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main()
