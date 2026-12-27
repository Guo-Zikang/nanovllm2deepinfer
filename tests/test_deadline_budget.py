"""Decision tests with an explicit monotonic clock, no GPU required."""
import runpy
import unittest
from pathlib import Path

cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2_1.py")))
ns = cpu["Scheduler"].__init__.__globals__
Sequence = cpu["Sequence"]


class TestDeadline(unittest.TestCase):
    def setUp(self):
        table = Path(__file__).resolve().parents[1] / "bench/h100_qwen3_06b.json"
        self.policy = ns["DeadlineBudget"](ns["LatencyPredictor"](table))
        self.a = Sequence([1])
        self.a.token_times = [9.999]
        self.b = Sequence([2]*2000)
        self.b.arrival_time = 10.

    def choose(self, d=256):
        return self.policy.choose([self.a]*d, [self.b], 10.)

    def test_ttft_and_tbt(self):
        self.assertEqual(self.choose(224)[0], 1024)
        self.b.arrival_time = 9.55
        self.assertEqual(self.choose(224)[0], 2048)
        self.a.token_times = [9.99]
        self.assertEqual(self.choose(224)[0], 1024)

    def test_earliest_and_preempted(self):
        old = Sequence([5])
        old.token_times = [9.98]
        self.b.token_times = [9.95]
        _, _, info = self.policy.choose([self.a, old], [self.b], 10.)
        self.assertAlmostEqual(info["decode_left_ms"], 10)
        self.assertLess(info["min_slack_ms"], -20)

    def test_urgent_cooldown(self):
        self.b.arrival_time = 9.54
        cap, _, info = self.choose()
        self.assertEqual((cap, info["reason"]), (2048, "urgent"))
        self.policy.allow_urgent = False
        self.assertEqual(self.choose()[0], 1024)
        self.policy.allow_urgent = True
        self.policy.committed(info, 2048)
        for _ in range(31):
            cap, _, info = self.choose()
            self.assertEqual(cap, 1024)
            self.policy.committed(info, 1024)
        self.assertEqual(self.choose()[0], 2048)
        self.assertEqual(self.choose(300)[:2], (1024, None))

    def test_chunk_remaining_and_fifo(self):
        self.b.num_cached_tokens = 1900
        other = Sequence([6]*800)
        other.arrival_time = 10.
        _, _, info = self.policy.choose([self.a]*256, [self.b, other], 10.)
        self.assertAlmostEqual(info["min_slack_ms"], 500-2*23.5779)
        self.assertEqual(self.choose()[2]["reason"], "fits_small")
