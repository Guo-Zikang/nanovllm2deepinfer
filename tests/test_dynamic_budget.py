import runpy
import unittest
from pathlib import Path

cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2_1.py")))
Controller = cpu["Scheduler"].__init__.__globals__["BudgetController"]
Sequence = cpu["Sequence"]


class TestBudget(unittest.TestCase):
    def test_hysteresis(self):
        c = Controller(2048, 512)
        c.observe(512, .060)
        self.assertEqual(c.current, 2048)
        c.observe(1536, .025)
        self.assertEqual(c.current, 1024)
        for _ in range(7):
            c.observe(1024, .015)
        self.assertEqual(c.current, 1024)
        c.observe(1024, .020)
        for _ in range(7):
            c.observe(1024, .016)
        self.assertEqual(c.current, 1024)
        c.observe(1024, .016)
        self.assertEqual(c.current, 2048)

    def test_decrease_during_partial_prefill(self):
        s = cpu["make_scheduler"](2048)
        self.assertIsNone(s.controller)
        s.controller = Controller(2048, 512)
        a, b = Sequence([1]*16), Sequence([2]*3500)
        s.add(a)
        p = s.schedule_plan()
        s.postprocess(p.seqs, [3], True)
        s.add(b)
        for expected in [2047, 1023, 430]:
            p = s.schedule_plan()
            self.assertEqual(p.q_lens, (1, expected))
            self.assertEqual(p.seqs, [a,b])
            s.postprocess(p.seqs, [4,5], True, p.n_decode)
            s.controller.observe(p.num_tokens, .029)
        self.assertEqual(b.num_completion_tokens, 1)
        self.assertEqual(b.num_cached_tokens, 3500)
        self.assertEqual(s.controller.current, 1024)

    def test_decode_floor(self):
        c = Controller(2048, 1024)
        c.observe(2048, .045)
        self.assertGreater(c.current, 1024)
