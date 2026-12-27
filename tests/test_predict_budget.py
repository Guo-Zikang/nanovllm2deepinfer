import runpy
import unittest
from pathlib import Path

cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2_1.py")))
Predictor = cpu["Scheduler"].__init__.__globals__["LatencyPredictor"]
Sequence = cpu["Sequence"]


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.model = Predictor(Path(__file__).resolve().parents[1]/"bench/h100_qwen3_06b.json")

    def test_pressure_recovery_and_unknown(self):
        waiting = [Sequence([11]*3000)]
        self.assertEqual(self.model.choose(255, waiting)[0], 2048)
        self.assertEqual(self.model.choose(256, waiting)[0], 1024)
        self.assertEqual(self.model.choose(300, waiting), (1024, None))
        self.assertEqual(self.model.choose(128, waiting)[0], 2048)
        waiting[0].num_cached_tokens = 2700
        self.assertEqual(self.model.choose(256, waiting)[0], 2048)

    def test_mixed_plan_and_resume(self):
        s = cpu["make_scheduler"](2048)
        s.predictor = self.model
        for i in range(256):
            s.add(Sequence([i]))
        p = s.schedule_plan()
        s.postprocess(p.seqs, [99]*256, True)
        prompt = Sequence([11]*1700)
        s.add(prompt)
        for length in [768, 768, 164]:
            p = s.schedule_plan()
            self.assertEqual(p.n_decode, 256)
            self.assertEqual(p.q_lens[-1], length)
            self.assertLessEqual(p.num_tokens, s.step_budget)
            s.postprocess(p.seqs, [88]*257, True, p.n_decode)
        self.assertEqual(prompt.num_completion_tokens, 1)
        self.assertEqual(prompt.num_cached_tokens, 1700)
