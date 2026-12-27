"""CPU regression for the single-card Fixed policy and TP compatibility."""
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
cpu = runpy.run_path(str(root / "tests/test_2_2_1.py"))


class FakeAutoConfig:
    @staticmethod
    def from_pretrained(_):
        return SimpleNamespace(max_position_embeddings=4096)


with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoConfig=FakeAutoConfig)}):
    Config = runpy.run_path(str(root / "nanovllm/config.py"))["Config"]


class TestFixedDefaults(unittest.TestCase):
    def test_single_card(self):
        cfg = Config(str(root), num_kvcache_blocks=64)
        s = cpu["Scheduler"](cfg)
        s.block_manager.compute_hash = lambda ids, prefix=-1: hash((tuple(ids), prefix))
        self.assertEqual(s.scheduler_policy, "sarathi")
        self.assertEqual((s.controller, s.predictor, s.deadline), (None, None, None))
        s.add(cpu["Sequence"]([1]))
        p = s.schedule_plan()
        s.postprocess(p.seqs, [9], True)
        s.add(cpu["Sequence"]([2]*3072))
        for q in (2047, 1025):
            p = s.schedule_plan()
            self.assertEqual((p.kind, s.step_budget, p.q_lens), ("mixed", 2048, (1, q)))
            s.postprocess(p.seqs, [9, 9], True, p.n_decode)

    def test_alternate(self):
        self.assertEqual(Config(str(root), tensor_parallel_size=2).scheduler_policy, "alternate")
        self.assertEqual(Config(str(root), scheduler_policy="alternate").scheduler_policy, "alternate")
        with self.assertRaises(ValueError):
            Config(str(root), scheduler_policy="sarathi", tensor_parallel_size=2)
