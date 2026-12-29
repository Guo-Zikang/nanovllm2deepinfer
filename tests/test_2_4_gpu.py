import os
import unittest
from random import Random


class TestForkGPU(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")

        from nanovllm import LLM

        path = os.path.expanduser(
            os.getenv(
                "NANOVLLM_TEST_MODEL",
                "~/huggingface/Qwen3-0.6B",
            )
        )

        cls.engine = LLM(
            path,
            scheduler_policy="alternate",
            max_num_seqs=16,
            max_model_len=4096,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.5,
        )

        cls.runner = cls.engine.model_runner

    def test_clone_blocks(self):
        import torch

        runner = self.runner
        kv = runner.kv_cache

        with torch.inference_mode():
            # 初始化源 Block
            kv[:, :, 0].normal_()
            kv[:, :, 1].normal_()

            # 保存原始数据
            src0 = kv[:, :, 0].clone()
            src1 = kv[:, :, 1].clone()

            # 初始化目标 Block
            kv[:, :, 2:5].zero_()

            # 执行批量复制
            runner.clone_blocks([
                (0, 2),
                (0, 3),
                (1, 4),
            ])

            # 验证复制结果
            self.assertTrue(
                torch.equal(kv[:, :, 2], src0)
            )

            self.assertTrue(
                torch.equal(kv[:, :, 3], src0)
            )

            self.assertTrue(
                torch.equal(kv[:, :, 4], src1)
            )

            # 验证源 Block 未被修改
            self.assertTrue(
                torch.equal(kv[:, :, 0], src0)
            )

            # 修改目标 Block
            kv[:, :, 2].zero_()

            # 验证其他 Block 不受影响
            self.assertTrue(
                torch.equal(kv[:, :, 0], src0)
            )

            self.assertTrue(
                torch.equal(kv[:, :, 3], src0)
            )

    def capture(
        self,
        prompt,
        use_fork,
        teacher_tokens=None,
        output_len=8,
    ):
        import torch

        from nanovllm import SamplingParams
        from nanovllm.engine.scheduler import Scheduler

        engine = self.engine
        runner = self.runner

        # 重置调度器，消除前一次实验的逻辑 KV 映射
        engine.scheduler = Scheduler(runner.config)
        engine.step_records.clear()
        engine.request_records.clear()
        engine.total_recomputed_tokens = 0

        # 保存每个分支的 logits 和 Token
        all_logits = [[] for _ in range(4)]
        all_tokens = [[] for _ in range(4)]

        # seq_id 到逻辑分支编号的映射
        branch_map = {}

        params = SamplingParams(
            temperature=1.0,
            max_tokens=output_len,
            ignore_eos=True,
            n=4 if use_fork else 1,
        )

        if use_fork:
            seq_id = engine.add_request(prompt, params)
            branch_map[seq_id] = 0

        else:
            for i in range(4):
                seq_id = engine.add_request(prompt, params)
                branch_map[seq_id] = i

        original_run = runner.run
        original_sampler = runner.sampler

        active_seqs = []

        def wrapped_run(seqs, use_varlen):
            active_seqs[:] = seqs
            return original_run(seqs, use_varlen)

        def capture_sampler(logits, temperatures):
            self.assertEqual(
                len(active_seqs),
                logits.size(0),
            )

            # 在采样前保存 logits
            saved_logits = (
                logits.detach().float().cpu().clone()
            )

            if teacher_tokens is None:
                # 方法 A：正常随机采样
                sampled = original_sampler(
                    logits,
                    temperatures,
                )

            else:
                # 方法 B：使用方法 A 的采样结果
                forced = []

                for seq in active_seqs:
                    branch = branch_map[seq.seq_id]
                    pos = seq.num_completion_tokens

                    forced.append(
                        teacher_tokens[branch][pos]
                    )

                sampled = torch.tensor(
                    forced,
                    dtype=torch.long,
                    device=logits.device,
                )

            token_ids = sampled.tolist()

            for row, seq in enumerate(active_seqs):
                branch = branch_map[seq.seq_id]
                pos = seq.num_completion_tokens

                self.assertEqual(
                    len(all_logits[branch]),
                    pos,
                )

                all_logits[branch].append(
                    saved_logits[row]
                )

                all_tokens[branch].append(
                    token_ids[row]
                )

            return sampled

        runner.run = wrapped_run
        runner.sampler = capture_sampler

        try:
            with torch.inference_mode():
                for _ in range(output_len + 8):
                    if engine.is_finished():
                        break

                    engine.step()

                    # Parent 首次 Prefill 后注册 Child
                    if use_fork:
                        for child in engine.scheduler.prompted:
                            if child.seq_id not in branch_map:
                                branch_map[child.seq_id] = (
                                    len(branch_map)
                                )

        finally:
            runner.run = original_run
            runner.sampler = original_sampler

        self.assertTrue(engine.is_finished())

        self.assertEqual(len(branch_map), 4)

        self.assertEqual(
            len(engine.request_records),
            4,
        )

        for branch in range(4):
            self.assertEqual(
                len(all_logits[branch]),
                output_len,
            )

            self.assertEqual(
                len(all_tokens[branch]),
                output_len,
            )

        # 所有物理 Block 最终归还
        self.assertFalse(
            engine.scheduler.block_manager.used_block_ids
        )

        return all_logits, all_tokens

    def test_fork_logits(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)

        rng = Random(42)

        for prompt_len in (256, 257, 2048, 2049):

            prompt = [
                rng.randint(100, 10000)
                for _ in range(prompt_len)
            ]

            # 方法 A：4 个独立请求
            ref_logits, ref_tokens = self.capture(
                prompt,
                use_fork=False,
            )

            # 方法 B：Fork + Teacher Forcing
            fork_logits, fork_tokens = self.capture(
                prompt,
                use_fork=True,
                teacher_tokens=ref_tokens,
            )

            # 确保输入历史完全一致
            self.assertEqual(
                ref_tokens,
                fork_tokens,
            )

            min_cosine = 1.0
            max_error = 0.0
            top1_matches = 0
            total = 0

            for branch in range(4):
                for pos in range(8):

                    ref = ref_logits[branch][pos]
                    out = fork_logits[branch][pos]

                    self.assertTrue(
                        torch.isfinite(out).all().item()
                    )

                    cosine = F.cosine_similarity(
                        ref,
                        out,
                        dim=0,
                    ).item()

                    error = (
                        ref - out
                    ).abs().max().item()

                    min_cosine = min(
                        min_cosine,
                        cosine,
                    )

                    max_error = max(
                        max_error,
                        error,
                    )

                    top1_matches += int(
                        ref.argmax() == out.argmax()
                    )

                    total += 1

                    self.assertGreater(
                        cosine,
                        0.999,
                        msg=(
                            f"prompt_len={prompt_len} "
                            f"branch={branch} "
                            f"pos={pos} "
                            f"cos={cosine:.6f} "
                            f"err={error:.5f}"
                        ),
                    )

            print(
                f"prompt_len={prompt_len} "
                f"min_cos={min_cosine:.6f} "
                f"max_abs={max_error:.5f} "
                f"top1_match={top1_matches}/{total}"
            )

    def test_fork_isolation(self):
        import torch

        rng = Random(123)

        prompt = [
            rng.randint(100, 10000)
            for _ in range(600)
        ]

        # 给四个分支指定不同的生成历史
        tokens = [
            [100 + i] * 8
            for i in range(4)
        ]

        base_logits, _ = self.capture(
            prompt,
            use_fork=True,
            teacher_tokens=tokens,
        )

        # 只修改 Child 1
        changed_tokens = [
            row.copy() for row in tokens
        ]

        changed_tokens[1] = [999] * 8

        changed_logits, _ = self.capture(
            prompt,
            use_fork=True,
            teacher_tokens=changed_tokens,
        )

        # 其他三个分支必须不受影响
        for branch in (0, 2, 3):
            for pos in range(8):
                torch.testing.assert_close(
                    base_logits[branch][pos],
                    changed_logits[branch][pos],
                    rtol=0,
                    atol=0,
                )

        # Child 1 的首个 logits 尚未受到强制 Token 影响
        torch.testing.assert_close(
            base_logits[1][0],
            changed_logits[1][0],
            rtol=0,
            atol=0,
        )

        # 下一步开始应该出现差异
        self.assertFalse(
            torch.equal(
                base_logits[1][1],
                changed_logits[1][1],
            )
        )