"""Run alone, with the compiled extension and a single H100."""
import os
from random import Random
import unittest
from unittest.mock import patch


class TestCppGPU(unittest.TestCase):
    def test_backend_logits(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from nanovllm import LLM, SamplingParams

        path = os.path.expanduser(os.getenv("NANOVLLM_TEST_MODEL", "~/huggingface/Qwen3-0.6B"))
        with patch.dict(os.environ, METADATA_MODE="direct", PACKED_DECODE="1", GRAPH_DIRECT_INPUT="1"):
            engine = LLM(path, scheduler_backend="cpp", scheduler_policy="sarathi",
                         mixed_token_budget=512, max_num_seqs=16, max_model_len=4096,
                         kv_blocks_override=64, gpu_memory_utilization=.5)
        runner = engine.model_runner
        rng = Random(42)
        prompts = [[rng.randrange(100, 10000) for _ in range(n)] for n in (256, 255, 513)]

        def capture(backend, policy):
            cfg = runner.config
            cfg.scheduler_backend, cfg.scheduler_policy = backend, policy
            engine.reset_scheduler(cfg)
            engine.step_records.clear()
            engine.request_records.clear()
            runner.kv_cache.zero_()
            rows, ids = [], []

            def teacher(logits, temperatures):
                rows.append(logits.detach().float().cpu())
                # Different rows and steps get different, reproducible continuations.
                return torch.arange(len(logits), device=logits.device) + 100 * len(rows)

            with patch.object(runner, "sampler", teacher):
                for i, prompt in enumerate(prompts):
                    ids.append(engine.add_request(prompt, SamplingParams(
                        max_tokens=5-i, ignore_eos=True)))
                    if i == 0:
                        engine.step()
                for _ in range(16):
                    if engine.is_finished():
                        break
                    engine.step()
            self.assertTrue(engine.is_finished())
            self.assertEqual(len(rows), len(engine.step_records))
            self.assertEqual(sorted(r.num_completion_tokens for r in engine.request_records), [3, 4, 5])
            signature = [(r.kind, [ids.index(x) for x in r.seq_ids], r.decode_tokens,
                          r.prefill_tokens, r.output_tokens, r.used_cuda_graph)
                         for r in engine.step_records]
            kinds = {s[0] for s in signature}
            self.assertEqual(kinds, {"prefill", "decode", "mixed"} if policy == "sarathi"
                             else {"prefill", "decode"})
            return signature, rows

        with torch.inference_mode():
            for policy in ("alternate", "sarathi"):
                expected, ref = capture("python", policy)
                actual, got = capture("cpp", policy)
                self.assertEqual(expected, actual)
                for i, (x, y) in enumerate(zip(ref, got)):
                    self.assertEqual(x.shape, y.shape)
                    self.assertEqual(len(x), len(expected[i][1]))
                    cos = torch.nn.functional.cosine_similarity(x, y, dim=1).min().item()
                    err = (x-y).abs().max().item()
                    matches = (x.argmax(1) == y.argmax(1)).sum().item()
                    print(f"{policy} step={i} {actual[i][0]} min_cos={cos:.7f} "
                          f"max_abs={err:.5f} top1={matches}/{len(x)}")
                    self.assertGreater(cos, .999)
                    self.assertLessEqual(err, .5)
