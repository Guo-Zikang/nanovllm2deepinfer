"""Run separately from test_1_1.py (one distributed engine per process)."""
import os
from random import Random
import unittest


class TestMixedGPU(unittest.TestCase):
    def test_logits_and_isolation(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

        from nanovllm import LLM, SamplingParams
        from nanovllm.engine.scheduler import Scheduler
        from nanovllm.engine.sequence import Sequence
        from nanovllm.utils.context import reset_context

        path = os.path.expanduser(os.getenv("NANOVLLM_TEST_MODEL", "~/huggingface/Qwen3-0.6B"))
        engine = LLM(path, scheduler_policy="sarathi", mixed_token_budget=512,
                     max_num_seqs=16, max_model_len=4096, gpu_memory_utilization=.5)
        runner = engine.model_runner
        rng = Random(42)
        a, b, c = [[rng.randrange(100, 10000) for _ in range(n)] for n in (256, 255, 513)]
        forced = 77

        def capture(last):
            engine.reset_scheduler(runner.config)
            engine.step_records.clear()
            rows = []

            def teacher(logits, temperatures):
                rows.append(logits.detach().float().cpu().clone())
                return torch.full((len(logits),), forced, device=logits.device, dtype=torch.long)

            original = runner.sampler
            runner.sampler = teacher
            seq_ids = []

            try:
                seq_ids.append(
                    engine.add_request(
                        a,
                        SamplingParams(
                            max_tokens=4,
                            ignore_eos=True,
                        ),
                    )
                )

                engine.step()

                for ids, limit in [(b, 3), (last, 2)]:
                    seq_ids.append(
                        engine.add_request(
                            ids,
                            SamplingParams(
                                max_tokens=limit,
                                ignore_eos=True,
                            ),
                        )
                    )

                for _ in range(6):
                    if engine.is_finished():
                        break

                    engine.step()

            finally:
                runner.sampler = original
            self.assertTrue(engine.is_finished())
            self.assertEqual([(r.kind, r.decode_tokens, r.prefill_tokens, r.output_tokens)
                              for r in engine.step_records], [
                ("prefill", 0, 256, 1), ("mixed", 1, 511, 2),
                ("mixed", 2, 257, 3), ("decode", 3, 0, 3)])
            self.assertFalse(engine.scheduler.block_manager.used_block_ids)
            self.assertEqual(len(rows), 4)

            # 按照原始请求顺序对齐 logits
            aligned_rows = []

            for record, logits in zip(engine.step_records, rows):
                # 当前 Batch 中 seq_id 到 logits 行号的映射
                row_map = {
                    seq_id: i
                    for i, seq_id in enumerate(record.seq_ids)
                }

                # 第一步只有 A，后续三步都有 A、B、C
                expected_ids = (
                    seq_ids[:1]
                    if record.kind == "prefill"
                    else seq_ids
                )

                self.assertCountEqual(
                    record.seq_ids,
                    expected_ids,
                )

                indices = [
                    row_map[seq_id]
                    for seq_id in expected_ids
                ]

                aligned_rows.append(logits[indices])

            return aligned_rows

        def reference(ids):
            # Rebuild the entire prefix without sharing any cached history.
            seq = Sequence(ids)
            Scheduler(runner.config).block_manager.allocate(seq, 0)
            seq.num_scheduled_tokens = len(ids)
            try:
                inputs, pos = runner.prepare_prefill([seq])
                return runner.run_model(inputs, pos, True)[0].float().cpu()
            finally:
                reset_context()

        with torch.inference_mode():
            base = capture(c)
            changed = capture([x + 1 for x in c])
            for i in (1, 2, 3):
                torch.testing.assert_close(base[i][:2], changed[i][:2], rtol=0, atol=0)
                self.assertFalse(torch.equal(base[i][2], changed[i][2]))
            prefixes = [
                [a], [a + [forced], b, c[:256]],
                [a + [forced]*2, b + [forced], c],
                [a + [forced]*3, b + [forced]*2, c + [forced]],
            ]
            for i, group in enumerate(prefixes):
                ref = torch.stack([reference(ids) for ids in group])
                self.assertEqual(base[i].shape, ref.shape)
                for j, (x, y) in enumerate(zip(base[i], ref)):
                    err = (x - y).abs()
                    cosine = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
                    print(f"step={i} row={j} max_abs={err.max():.5f} "
                          f"cos={cosine:.6f} top1_match={bool(x.argmax()==y.argmax())}")
                    self.assertTrue(torch.isfinite(x).all().item())
                    self.assertGreater(cosine, .999)
