"""H100 integration test. Run in a separate process (one NCCL engine)."""
import os
from random import Random
from unittest.mock import patch

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler


@torch.inference_mode()
def test_padded_graph():
    engine = LLM(os.path.expanduser("~/huggingface/Qwen3-0.6B"), scheduler_policy="sarathi",
                 mixed_token_budget=1024,
                 max_model_len=4096, gpu_memory_utilization=.6)
    runner = engine.model_runner
    graphs = runner.varlen_graphs

    def run(length, enabled):
        engine.scheduler = Scheduler(runner.config)
        rng = Random(length)
        rows = []
        def add(n):
            engine.add_request(rng.choices(range(100, 30000), k=n),
                               SamplingParams(max_tokens=32, ignore_eos=True))
        def teacher(logits, temperatures):
            rows.append(logits.cpu())
            return torch.full((len(logits),), 77, device=logits.device, dtype=torch.long)

        with patch.object(runner, "varlen_graphs", graphs if enabled else None), \
             patch.object(runner, "sampler", teacher):
            for _ in range(128):
                add(64)
            while engine.scheduler.waiting:
                engine.step()
            rows.clear()
            start = len(engine.step_records)
            add(length)
            while engine.scheduler.waiting:
                engine.step()
            engine.step()
        steps = engine.step_records[start:]
        assert steps[-1].kind == "decode" and steps[-1].used_cuda_graph
        assert all(s.kind == "mixed" and s.used_cuda_graph == enabled for s in steps[:-1])
        return rows

    def prefill(length, enabled):
        engine.scheduler = Scheduler(runner.config)
        engine.step_records.clear()
        rows = []
        def teacher(logits, temperatures):
            rows.append(logits.float().cpu())
            return torch.full((len(logits),), 77, device=logits.device, dtype=torch.long)

        with patch.object(runner, "varlen_graphs", graphs if enabled else None), \
             patch.object(runner, "sampler", teacher):
            engine.add_request(Random(length).choices(range(100, 30000), k=length),
                               SamplingParams(max_tokens=2, ignore_eos=True))
            while not engine.is_finished():
                engine.step()
        steps = engine.step_records
        assert steps[-1].kind == "decode"
        for step in steps[:-1]:
            assert step.kind == "prefill"
            assert step.used_cuda_graph == (enabled and step.num_tokens >= 64)
        return rows

    for length in (32, 100, 1024, 1796):
        ref = prefill(length, False)
        got = prefill(length, True)
        for a, b in zip(ref, got, strict=True):
            cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item()
            print(f"prefill={length} cosine={cos:.6f}")
            assert cos > .999

    for length in (772, 3072, 256, 32):
        ref = run(length, False)
        got = run(length, True)
        for a, b in zip(ref, got, strict=True):
            assert a.shape[0] == 129
            if length == 32:  # newly padded 160 -> 256 changes GEMM shape
                assert torch.nn.functional.cosine_similarity(a.float(), b.float()).min() > .999
            else:
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        print(f"prompt={length} checked steps={len(got)}")
    assert not runner.kv_cache[:, :, -1].count_nonzero().item()
