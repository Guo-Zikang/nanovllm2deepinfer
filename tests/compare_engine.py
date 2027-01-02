"""CPU integration: real engine, both schedulers, deterministic stand-in for the model."""
import unittest
from types import SimpleNamespace

from tests.test_metadata_overlap import LLMEngine, SamplingParams, ModelRunner


def engine(backend, policy, blocks=16, stop=False, victim="longest"):
    cfg = SimpleNamespace(
        scheduler_backend=backend, scheduler_policy=policy, max_num_seqs=8,
        max_model_len=1536, max_num_batched_tokens=512, mixed_token_budget=256,
        num_kvcache_blocks=blocks, kvcache_block_size=256, eos=0,
        prefill_attempt_interval=1, prefill_watermark=1.,
        preemption_policy=victim, stop_preempted_request=stop,
    )
    e = object.__new__(LLMEngine)
    e.metadata_mode, e.metadata_overlap = "direct", False
    e.reset_scheduler(cfg)
    if backend == "python":
        e.scheduler.block_manager.compute_hash = lambda ids, prefix=-1: hash((tuple(ids), prefix))
    e.total_recomputed_tokens = 0
    e.step_records, e.request_records, e.copies = [], [], []
    e.trace = None

    def call(op, *args):
        if op == "clone_blocks":
            e.copies.extend(args[0])
            return
        if op == "run":
            return [7] * len(args[0])
        assert op == "run_native"
        native, bs, varlen = args
        buf = bytearray(32768)
        if varlen:
            assert native.prepare_varlen(buf)[1] == bs
        else:
            assert native.prepare_decode(buf, 0, 6)[0] == bs
        return [7] * bs

    e.model_runner = SimpleNamespace(call=call, last_timing=dict.fromkeys(
        ("cpu_prepare", "cpu_launch", "cpu_sample_wait", "gpu_forward", "gpu_sample"), 0.))
    return e


class TestBackend(unittest.TestCase):
    def compare(self, prompts, **kwargs):
        def run(backend):
            e = engine(backend, **kwargs)
            for i, (length, n) in enumerate(prompts):
                e.add_request([i+1]*length, SamplingParams(max_tokens=4, n=n), arrival_time=0.)
            steps, outputs = [], []
            for _ in range(100):
                if e.is_finished():
                    break
                batch, signed = e.step()
                steps.append(signed)
                outputs.extend((tokens, reason) for _, tokens, reason in batch)
            self.assertTrue(e.is_finished())
            self.assertEqual(len(outputs), len(e.request_records))
            for r in e.request_records:
                self.assertEqual(len(r.token_times), r.num_completion_tokens)
                self.assertEqual(r.arrival_time, 0.)
            return e, (steps, outputs, len(e.copies), e.total_recomputed_tokens, [
                (s.kind, s.prefill_tokens, s.decode_tokens, s.output_tokens,
                 len(s.finished), len(s.preempted), s.kv_usage, s.waiting_size, s.running_size)
                for s in e.step_records])
        _, expected = run("python")
        e, actual = run("cpp")
        self.assertEqual(expected, actual)
        return e

    def test_mixed(self):
        e = self.compare([(5, 1), (513, 1), (4, 1)], policy="sarathi")
        self.assertIn("mixed", [s.kind for s in e.step_records])

    def test_fork(self):
        e = self.compare([(256, 3)], policy="alternate")
        self.assertEqual(len(e.copies), 2)

    def test_preemption(self):
        for stop in (True, False):
            for victim in ("tail", "longest"):
                e = self.compare([(256, 1)]*3, policy="alternate", blocks=4, stop=stop, victim=victim)
                self.assertTrue(any(s.preempted for s in e.step_records))
                self.assertEqual(e.total_recomputed_tokens > 0, not stop)

    def test_empty_drain(self):
        e = engine("cpp", "alternate")
        req = e.add_request([1], SamplingParams())
        e.scheduler.abort([req])
        e.add_request([2]*1536, SamplingParams())
        outputs, tokens = e.step()
        self.assertEqual([r for _, _, r in outputs], ["abort", "prompt_length_exceeded"])
        self.assertTrue(e.is_finished())
        self.assertEqual((tokens, e.step_records), (0, []))

    def test_runner_graph_padding(self):
        runner = object.__new__(ModelRunner)
        runner.graph_direct_input, runner.graph_bs = True, [1, 2, 4]
        runner.packed_decode_buf = SimpleNamespace(
            prepare_native=lambda obj, rows: self.assertEqual(rows, 4),
            bs=4, upload=lambda: (range(4),)*6)
        runner._execute = lambda t, ids, pos, temp, varlen, cb: (len(ids), len(pos), len(temp))
        self.assertEqual(runner.run_native(None, 3, False), (3, 3, 3))


if __name__ == "__main__":
    unittest.main()
