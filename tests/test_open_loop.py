import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bench.arrivals import generate
from bench.replay import drive, dump_lines, load_trace, score, stats


class FakeEngine:
    def __init__(self, step_time=.2):
        self.now = 10.
        self.step_time = step_time
        self.request_records = []
        self.step_records = []
        self.pending = []
        self.arrivals = []

    def sleep(self, dt):
        self.now += dt

    def is_finished(self):
        return not self.pending

    def add_request(self, *, arrival_time):
        sid = len(self.arrivals)
        self.arrivals.append(arrival_time)
        self.pending.append(sid)
        return sid

    def step(self):
        self.now += self.step_time
        for sid in reversed(self.pending):
            self.request_records.append(SimpleNamespace(seq_id=sid, token_times=[self.now],
                                                        finish_reason="length"))
        self.step_records.append(SimpleNamespace(seq_ids=self.pending, waiting_size=0,
                                                 running_size=0, kv_usage=0))
        self.pending = []
        return [], 1


class TestReplay(unittest.TestCase):
    def test_generation(self):
        for profile, n in zip(("steady", "wave", "shift", "burst"), (600, 597, 599, 603)):
            rows = list(generate(101, 10, profile, 60))
            self.assertEqual(len(rows), n)
            self.assertEqual(rows, list(generate(101, 10, profile, 60)))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"input.jsonl"
                dump_lines(path, reversed(rows))
                self.assertEqual(load_trace(path, 60)[0], rows)
                dump_lines(path, rows + rows[:1])
                with self.assertRaises(ValueError):
                    load_trace(path, 60)

    def test_due_time_and_burst(self):
        e = FakeEngine()
        rows = [dict(rid=i, arrival_s=t, output_len=1, group="chat")
                for i,t in enumerate([.1,.15,.2,.2,.95])]
        r, elapsed, _ = drive(e, rows, [()]*5, 1, lambda:e.now, e.sleep)
        self.assertEqual([s.seq_ids for s in e.step_records], [[0],[1,2,3],[4]])
        self.assertAlmostEqual(e.arrivals[1], 10.15)
        self.assertAlmostEqual(r[1]["enqueue_s"], .3)
        self.assertAlmostEqual(r[1]["ttft_ms"], 350)
        self.assertAlmostEqual(r[2]["ttft_ms"], 300)
        self.assertAlmostEqual(elapsed, 1.15)
        report = stats(r, 1, elapsed)
        self.assertEqual(report["within"], 4)
        self.assertEqual(report["goodput"], 5)

    def test_timeout_and_slo(self):
        e = FakeEngine(4)
        rows = [dict(arrival_s=t, output_len=1, group="chat") for t in [0,.9]]
        r, elapsed, _ = drive(e, rows, [()]*2, 1, lambda:e.now, e.sleep)
        self.assertEqual(stats(r, 1, elapsed)["goodput"], 0)
        row = dict(arrival_s=0, output_len=2, group="document")
        self.assertFalse(score(row, [.1], "length", 3)["ok"])
        self.assertFalse(score(row, [.1,.12], "abort", 3)["ok"])
        self.assertFalse(score(row, [.1,.14], "length", 3)["ok"])
        self.assertTrue(score(row, [.7,.74], "length", 3)["relaxed"])
