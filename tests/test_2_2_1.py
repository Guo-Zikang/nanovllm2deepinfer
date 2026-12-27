"""CPU checks for mixed scheduling, independent of GPU execution."""
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

_cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2.py")))
Scheduler = _cpu["Scheduler"]
Sequence = _cpu["Sequence"]


def make_scheduler(budget):
    s = Scheduler(SimpleNamespace(
        max_num_seqs=512, max_num_batched_tokens=16384, max_model_len=4096,
        eos=0, kvcache_block_size=256, num_kvcache_blocks=1024,
        prefill_attempt_interval=70, prefill_watermark=0.9,
        scheduler_policy="sarathi", mixed_token_budget=budget,
    ))
    s.block_manager.compute_hash = lambda ids, prefix=-1: hash((tuple(ids), prefix))
    return s


class TestMixed(unittest.TestCase):
    def check_chunks(self, budget, expected):
        s = make_scheduler(budget)
        old = [Sequence([i + 1]) for i in range(128)]
        for seq in old:
            s.add(seq)
        first = s.schedule_plan()
        self.assertEqual(first.kind, "prefill")
        s.postprocess(first.seqs, [1] * 128, first.use_varlen)
        prompt = Sequence([42] * 3072)
        s.add(prompt)
        for i, size in enumerate(expected):
            p = s.schedule_plan()
            self.assertEqual(p.kind, "mixed")
            self.assertEqual(p.seqs, old + [prompt])
            self.assertEqual(p.n_decode, 128)
            self.assertEqual(p.q_lens, (1,) * 128 + (size,))
            self.assertLessEqual(p.num_tokens, budget)
            s.postprocess(p.seqs, [1] * 129, p.use_varlen)
            self.assertEqual(prompt.num_cached_tokens, sum(expected[:i+1]))
            self.assertEqual(prompt.num_completion_tokens, int(i == len(expected)-1))
            self.assertTrue(all(q.num_completion_tokens == i + 2 for q in old))
        self.assertEqual(s.schedule_plan().n_decode, 129)

    def test_budget_512(self):
        self.check_chunks(512, [384] * 8)

    def test_budget_1024(self):
        self.check_chunks(1024, [896] * 3 + [384])

    def test_budget_2048(self):
        self.check_chunks(2048, [1920, 1152])


class TestMixedMetrics(unittest.TestCase):
    def test_phase_accounting(self):
        from bench.metrics import summarize_steps
        record = runpy.run_path(str(Path(__file__).parents[1] / "nanovllm/engine/stats.py"))["StepRecord"]
        steps = [
            record(kind == "prefill", bs, p + d, wall, 0, 0, 0, 0, 0, 0, 0,
                   kind=kind, prefill_tokens=p, decode_tokens=d, output_tokens=o)
            for kind, bs, p, d, o, wall in [
                ("prefill", 4, 2048, 0, 4, .020),
                ("mixed", 131, 800, 128, 130, .010),
                ("decode", 130, 0, 130, 130, .005),
            ]
        ]
        result = summarize_steps(steps)
        self.assertAlmostEqual(sum(r["total_wall"] for r in result.values()), .035)
        self.assertEqual(sum(r["output_tokens"] for r in result.values()), 264)
        self.assertEqual(result["mixed"]["throughput"], 92800)
        self.assertEqual(result["mixed"]["output_throughput"], 13000)
