"""Run the real step and run methods with CPU stand-ins for CUDA and model weights."""
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_cpu = runpy.run_path(str(Path(__file__).with_name("test_2_1.py")))
LLMEngine = _cpu["LLMEngine"]
SamplingParams = _cpu["SamplingParams"]
_runner_path = Path(__file__).resolve().parents[1] / "nanovllm/engine/model_runner.py"
with patch.dict(sys.modules, {name: MagicMock() for name in (
    "torch", "torch.distributed", "nanovllm.config", "nanovllm.engine.sequence",
    "nanovllm.models.qwen3", "nanovllm.layers.sampler", "nanovllm.utils.context",
    "nanovllm.utils.loader", "nanovllm.engine.input_buffer", "nanovllm.engine.metadata",
)}):
    ModelRunner = runpy.run_path(str(_runner_path))["ModelRunner"]


class TestMetadataOverlap(unittest.TestCase):
    def make_engine(self, overlap, mode="double_pool"):
        config = SimpleNamespace(
            model="mock", tensor_parallel_size=1, max_num_seqs=8, max_model_len=1536,
            kvcache_block_size=256, num_kvcache_blocks=8, max_num_batched_tokens=2048,
            prefill_attempt_interval=1, prefill_watermark=1.0, scheduler_policy="alternate",
            mixed_token_budget=1024,
        )
        runner = object.__new__(ModelRunner)
        runner.config = config
        runner.rank, runner.world_size = 0, 1
        runner.use_packed_decode, runner.used_cuda_graph = True, False
        runner.prepare_packed_decode = lambda seqs, meta: (seqs, None, None)
        runner.prepare_prefill = lambda seqs: (seqs, None)
        runner.prepare_sample = lambda seqs: None
        runner.run_model = lambda seqs, *args: seqs
        runner.forward_start, runner.forward_end, runner.sample_end = [MagicMock() for _ in range(3)]
        runner.forward_start.elapsed_time.return_value = 0
        runner.forward_end.elapsed_time.return_value = 0
        self.events = []
        runner.sample_end.record.side_effect = lambda: self.events.append("record")

        def sample(seqs, temperatures):
            def tolist():
                self.events.append("sync")
                return [1] * len(seqs)
            return SimpleNamespace(tolist=tolist)

        runner.sampler = sample
        with patch.dict(os.environ, METADATA_MODE=mode, METADATA_OVERLAP=str(overlap)), patch.dict(
            LLMEngine.__init__.__globals__, fields=lambda _: [], Config=lambda _: config,
            ModelRunner=lambda *args: runner, atexit=MagicMock(),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(eos_token_id=0)),
        ):
            engine = LLMEngine("mock")
        engine.add_request([5] * 8, SamplingParams(max_tokens=6))
        return engine

    def test_release_order_and_prefill(self):
        for overlap in (0, 1):
            with self.subTest(overlap=overlap):
                e = self.make_engine(overlap)
                p = e.scheduler.double_pool
                e.step()  # prefill
                e.step()  # decode A
                self.assertIs(p.pending, p.pools[0])
                release = p.release_pending

                def trace_release():
                    self.events.append("release")
                    release()

                p.release_pending = trace_release
                expected = ["record", "release", "sync"] if overlap else ["record", "sync", "release"]
                self.events.clear()
                e.step()  # decode B
                self.assertEqual(self.events, expected)
                self.assertEqual([pool.num_used for pool in p.pools], [0, 1])
                self.assertIsNotNone(p.pending._items[0].seq)
                e.add_request([7] * 8, SamplingParams(max_tokens=1))
                self.events.clear()
                e.step()  # prefill must release B without deferring A
                self.assertEqual(e.step_records[-1].kind, "prefill")
                self.assertEqual(self.events, expected)
                self.assertIsNone(p.pending)
                self.assertEqual(p.current_idx, 0)
                for _ in range(10):
                    if e.is_finished():
                        break
                    e.step()
                self.assertTrue(e.is_finished())
                self.assert_clean(p)

    def assert_clean(self, p):
        self.assertIsNone(p.pending)
        self.assertTrue(all(not pool.num_used for pool in p.pools))
        self.assertTrue(all(m.seq is None for pool in p.pools for m in pool._items))

    def test_reset_rebinds_release(self):
        for overlap in (0, 1):
            e = self.make_engine(overlap)
            e.reset_scheduler(e.model_runner.config)
            p = e.scheduler.double_pool
            self.assertIsNotNone(p)
            e.add_request([5] * 8, SamplingParams(max_tokens=6))
            e.step()
            e.step()
            e.step()
            self.assertEqual([pool.num_used for pool in p.pools], [0, 1])

    def test_mixed_releases_previous_decode(self):
        e = self.make_engine(1)
        e.scheduler.scheduler_policy = "sarathi"
        e.step()
        e.step()
        p = e.scheduler.double_pool
        self.assertIsNotNone(p.pending)
        e.add_request([7] * 8, SamplingParams(max_tokens=2))
        e.step()
        self.assertEqual(e.step_records[-1].kind, "mixed")
        self.assert_clean(p)

    def test_error_before_callback(self):
        e = self.make_engine(1)
        e.step()
        e.step()
        e.model_runner.sampler = MagicMock(side_effect=RuntimeError("sampling failed"))
        with self.assertRaisesRegex(RuntimeError, "sampling failed"):
            e.step()
        self.assert_clean(e.scheduler.double_pool)

    def test_empty_step(self):
        e = self.make_engine(1)
        e.step()
        e.step()
        e.scheduler.abort([e.scheduler.running[0].seq_id])
        self.events.clear()
        self.assertEqual(e.step()[1], 0)
        self.assertEqual(self.events, [])
        self.assert_clean(e.scheduler.double_pool)

    def test_other_modes_ignore_switch(self):
        for mode in ("direct", "new", "pool"):
            e = self.make_engine(1, mode)
            self.assertIsNone(e.pre_sync_callback)
            e.step()
            e.step()
            self.assertEqual(e.scheduler.metadata_pool.num_used, 0)
