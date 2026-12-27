"""Single-shape mixed graph feasibility probe. Run with python -m bench.mixed_graph."""
import os
from random import Random
from statistics import mean
from unittest.mock import patch

import torch

from bench.run import warmup
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.utils.context import get_context, set_context


class MixedGraph:
    """One TP=1 paged varlen shape. Outputs are overwritten on replay."""
    def __init__(self, runner, eager, ids, pos):
        self.runner = runner
        self.eager = eager
        c = get_context()
        self.ids = ids.clone()
        self.pos = pos.clone()
        self.q = c.cu_seqlens_q.clone()
        self.k = c.cu_seqlens_k.clone()
        self.slots = c.slot_mapping.clone()
        self.limit = runner.config.max_model_len
        width = (self.limit + runner.block_size - 1) // runner.block_size
        self.tables = c.block_tables.new_zeros((len(self.q)-1, width))
        self.tables[:, :c.block_tables.size(1)].copy_(c.block_tables)
        self.graph = torch.cuda.CUDAGraph()
        try:
            set_context(True, self.q, self.k, len(ids), self.limit, self.slots, None, self.tables)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    eager(self.ids, self.pos, True)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = eager(self.ids, self.pos, True)
        finally:
            set_context(True, c.cu_seqlens_q, c.cu_seqlens_k, c.max_seqlen_q,
                        c.max_seqlen_k, c.slot_mapping, c.context_lens, c.block_tables)

    def replay(self, ids, pos):
        c = get_context()
        self.ids.copy_(ids)
        self.pos.copy_(pos)
        self.q.copy_(c.cu_seqlens_q)
        self.k.copy_(c.cu_seqlens_k)
        self.slots.copy_(c.slot_mapping)
        self.tables.zero_()
        self.tables[:, :c.block_tables.size(1)].copy_(c.block_tables)
        self.graph.replay()
        return self.out


@torch.inference_mode()
def main():
    engine = LLM(os.path.expanduser("~/huggingface/Qwen3-0.6B"), scheduler_policy="sarathi",
                 mixed_token_budget=1024, max_model_len=4096, gpu_memory_utilization=.6)
    warmup(engine)
    runner = engine.model_runner
    runner.varlen_graphs = None  # isolate this independent fixed-shape probe
    eager = runner.run_model
    graph = None
    hits = 0

    def dispatch(ids, pos, use_varlen):
        nonlocal graph, hits
        c = get_context()
        if (not use_varlen or c.block_tables is None or len(ids) != 1024
                or len(c.cu_seqlens_q) != 130 or c.max_seqlen_k > 4096):
            return eager(ids, pos, use_varlen)
        if graph is None:
            graph = MixedGraph(runner, eager, ids, pos)
        hits += 1
        return graph.replay(ids, pos)

    def run(n, replay, check, seed):
        nonlocal hits
        hits = 0
        rng = Random(seed)
        engine.scheduler = Scheduler(runner.config)
        engine.step_records.clear()
        rows = []
        def add(length):
            engine.add_request(rng.choices(range(100, 30000), k=length),
                               SamplingParams(max_tokens=32, ignore_eos=True))
        def teacher(logits, temperatures):
            rows.append(logits.cpu())
            return torch.full((len(logits),), 77, device=logits.device, dtype=torch.long)

        with patch.object(runner, "run_model", dispatch if replay else eager), \
             patch.object(runner, "sampler", teacher if check else runner.sampler):
            for _ in range(n):
                add(64)
            while engine.scheduler.waiting:
                engine.step()
            for _ in range(3):
                engine.step()
            rows.clear()
            if n == 127:
                add(300)
            add(3072)
            for _ in range(5):
                engine.step()
        steps = engine.step_records[-5:]
        if [s.kind for s in steps] != ["mixed"]*4 + ["decode"] or hits != (3 if replay else 0):
            raise RuntimeError((hits, [(s.kind, s.batch_size, s.num_tokens) for s in steps]))
        return rows, steps[:3]

    for n in (128, 127):
        ref, _ = run(n, False, True, n)
        got, _ = run(n, True, True, n)
        for i, (a, b) in enumerate(zip(ref, got, strict=True)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            print(f"decode={n} step={i} exact logits {tuple(a.shape)}")
    for replay in (False, True):
        samples = [s for seed in range(3) for s in run(128, replay, False, seed)[1]]
        print(f"graph={replay} steps={len(samples)}", *[
            f"{key}={mean(getattr(s,key) for s in samples)*1000:.3f}ms"
            for key in ("wall", "cpu_launch", "gpu_forward")])


if __name__ == "__main__":
    main()
