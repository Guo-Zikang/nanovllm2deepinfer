"""CPU-only request lifecycle tests. No CUDA or model weights required."""
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

# Isolate imports so CPU tests do not initialize the CUDA model runner.
package = ModuleType("nanovllm")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "nanovllm")]
stubs = {name: MagicMock() for name in (
    "nanovllm.config", "nanovllm.engine.model_runner", "torch",
    "torch.multiprocessing", "transformers", "tqdm.auto", "xxhash", "numpy",
)}
with patch.dict(sys.modules, {"nanovllm": package, **stubs}):
    for name in list(sys.modules):
        if name.startswith("nanovllm.") and name not in stubs:
            del sys.modules[name]
    from nanovllm.engine.sequence import Sequence
    from nanovllm.engine.llm_engine import LLMEngine, Scheduler, SamplingParams


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        e = self.engine = object.__new__(LLMEngine)
        e.scheduler = self.s = Scheduler(SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=2048, max_model_len=1536,
            eos=0, kvcache_block_size=256, num_kvcache_blocks=4, prefill_attempt_interval=1,
            prefill_watermark=1.0, scheduler_policy="alternate", mixed_token_budget=1024,
        ))
        self.b = self.s.block_manager
        self.b.compute_hash = lambda ids, prefix=-1: hash((tuple(ids), prefix))
        e.trace = None
        e.step_records, e.request_records = [], []
        e.total_recomputed_tokens = 0
        e.model_runner = SimpleNamespace(
            call=lambda op, seqs, prefill: [1] * len(seqs),
            last_timing=dict.fromkeys(("cpu_prepare", "cpu_launch", "cpu_sample_wait",
                                       "gpu_forward", "gpu_sample"), 0.0),
        )

    def add(self, n, limit=2, token=5):
        self.engine.add_request([token] * n, SamplingParams(max_tokens=limit))
        return self.s.waiting[-1]

    def drain(self):
        outputs = []
        for _ in range(12):
            if self.engine.is_finished():
                break
            outputs.extend(self.engine.step()[0])
            free, used = set(self.b.free_block_ids), self.b.used_block_ids
            self.assertFalse(free & used)
            self.assertEqual(free | used, set(range(4)))
        self.assertTrue(self.engine.is_finished())
        self.assertEqual(len(self.b.free_block_ids), 4)
        self.assertFalse(self.b.used_block_ids)
        return outputs

    def test_reject_and_continue(self):
        for n in (1024, 1025, 1536):
            self.add(n)
        self.add(10)
        self.assertEqual([r for _, _, r in self.drain()],
                         ["prompt_length_exceeded"] * 3 + ["length"])

    def test_later(self):
        self.add(513)
        q = self.add(257, token=6)
        self.engine.step()
        self.assertIn(q, self.s.waiting)
        self.assertEqual(len(self.drain()), 2)

    def test_abort_waiting(self):
        q = self.add(10)
        self.s.abort([q.seq_id])
        self.assertEqual(self.drain(), [(q.seq_id, [], "abort")])
        self.assertFalse(self.engine.step_records)

    def test_only_dirty_queues_are_scanned_once(self):
        active = self.add(10, limit=4)
        self.engine.step()
        waiting = [self.add(10, token=i) for i in (6, 7, 8)]
        with patch.object(self.s, "_drain_finished", wraps=self.s._drain_finished) as drain:
            self.s._remove_finished()
            drain.assert_not_called()
            self.s.abort([waiting[1].seq_id])
            self.s._remove_finished()
            self.s._remove_finished()
            drain.assert_called_once()
            self.assertIs(drain.call_args.args[0], self.s.waiting)
        self.assertEqual(list(self.s.running), [active])
        self.assertEqual(list(self.s.waiting), [waiting[0], waiting[2]])
        self.assertEqual(self.s.finished, [waiting[1]])
        self.assertEqual(len(self.drain()), 4)

    def test_consecutive_aborts_preserve_completion_order_and_release_fork(self):
        parent = self.add(10, limit=4)
        self.engine.step()
        child = self.s.fork(parent)
        rejected = self.add(1536)
        waiting = self.add(10)
        self.s.abort([child.seq_id, waiting.seq_id])
        self.s.abort([parent.seq_id])
        self.s.abort([parent.seq_id])
        outputs = self.drain()
        self.assertEqual([sid for sid, _, _ in outputs], [
            parent.seq_id, rejected.seq_id, waiting.seq_id, child.seq_id,
        ])
        self.assertEqual([reason for _, _, reason in outputs], [
            "abort", "prompt_length_exceeded", "abort", "abort",
        ])

    def test_abort_running(self):
        q = self.add(300)
        self.engine.step()
        self.s.abort([q.seq_id])
        self.assertEqual(self.drain(), [(q.seq_id, [1], "abort")])
        self.assertEqual(len(self.engine.step_records), 1)

    def test_abort_after_schedule(self):
        q = self.add(10)
        seqs, prefill = self.s.schedule()
        self.s.abort([q.seq_id])
        self.s.postprocess(seqs, [0], prefill)
        self.assertEqual(self.drain(), [(q.seq_id, [], "abort")])

    def test_model_limit(self):
        self.s.max_model_len = 512
        for limit in (1, 8):
            q = self.add(511, limit)
            self.assertEqual(self.drain(), [(q.seq_id, [1], "length")])

    def test_eos_priority(self):
        q = self.add(10, 1)
        self.engine.model_runner.call = lambda *args: [0]
        self.engine.step()
        self.s.abort([q.seq_id])
        self.assertEqual(self.drain(), [(q.seq_id, [0], "stop")])


if __name__ == "__main__":
    unittest.main()
