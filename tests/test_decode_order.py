"""CPU regression tests for stable Longest scheduling and sort reuse."""
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

_cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2_1.py")))
Sequence = _cpu["Sequence"]


class TestDecodeOrder(unittest.TestCase):
    def setUp(self):
        self.s = _cpu["make_scheduler"](512)
        self.seqs = [Sequence([i + 1]) for i in range(3)]
        for seq in self.seqs:
            self.s.add(seq)
        self.step()

    def step(self):
        plan = self.s.schedule_plan()
        self.s.postprocess(plan.seqs, [1] * len(plan.seqs), plan.use_varlen, plan.n_decode)
        return plan.seqs

    def test_full_decode_and_removal_preserve_order(self):
        a, b, c = self.seqs
        with patch("builtins.sorted", wraps=sorted) as sort:
            self.assertEqual(self.step(), [a, b, c])
            self.s.abort([b.seq_id])
            self.assertEqual(self.step(), [a, c])
            self.assertEqual(self.step(), [a, c])
            self.assertEqual(sort.call_count, 1)

    def test_mixed_admission_then_partial_decode(self):
        a, b, c = self.seqs
        self.step()
        d = Sequence([4])
        self.s.add(d)
        self.assertEqual(self.step(), [a, b, c, d])
        self.s.mixed_token_budget = 2
        self.assertEqual(self.step(), [d, a])
        self.assertEqual(self.step(), [d, b])
        # Equal lengths keep queue order: c was waiting ahead of d.
        self.assertEqual(self.step(), [c, d])

    def test_longest_victim_after_new_admission(self):
        a, b, c = self.seqs
        self.step()
        d = Sequence([4])
        self.s.add(d)
        self.step()
        with patch.object(self.s.block_manager, "try_append", side_effect=[False, True, True, True]):
            self.assertEqual(self.step(), [d, a, b])
        self.assertEqual(self.s.preempted, [c.seq_id])
        self.assertIs(self.s.waiting[0], c)

    def test_tail_does_not_sort(self):
        self.s.preemption_policy = "tail"
        with patch("builtins.sorted", wraps=sorted) as sort:
            self.assertEqual(self.step(), self.seqs)
            sort.assert_not_called()
