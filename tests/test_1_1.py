"""1.1 benchmark regression tests. Run from the repo root with python -m pytest."""
import json
import math
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench.correctness import compare, greedy_match, teacher_forced_nll
from bench.metrics import percentile, summarize_requests, summarize_steps
from bench.trace import TraceWriter
from bench.workloads import Request, kv_pressure, many_small, mixed_long_short, steady_decode

# Importing nanovllm eagerly imports FlashAttention. Keep CPU tests independent.
stats = runpy.run_path(str(Path(__file__).parents[1] / "nanovllm/engine/stats.py"))
StepRecord = stats["StepRecord"]
RequestRecord = stats["RequestRecord"]


def step(wall, forward, sample=0.0, prefill=False):
    return StepRecord(
        is_prefill=prefill, batch_size=1, num_tokens=1, wall=wall,
        cpu_schedule=0, cpu_prepare=0, cpu_launch=0, cpu_sample_wait=0,
        cpu_postprocess=0, gpu_forward=forward, gpu_sample=sample,
    )


def test_gpu_busy():
    assert step(.01, .007, .001).gpu_busy == pytest.approx(.8)
    assert step(0, 0).gpu_busy == 0


def test_weighted_steps():
    report = summarize_steps([step(.01, .005), step(.03, .027), step(.1, .01, prefill=True)])
    assert report["decode"]["gpu_busy"] == pytest.approx(.8)
    assert report["decode"]["throughput"] == pytest.approx(50)
    assert report["prefill"]["num_steps"] == 1
    assert summarize_steps([])["decode"]["gpu_busy"] == 0


def test_request_metrics():
    a = RequestRecord(0, 5, 3, 0, [.1, .11, .12], 2)
    b = RequestRecord(1, 5, 2, .2, [.3, .4], 0)
    c = RequestRecord(2, 5, 1, 0, [.1], 0)
    r = summarize_requests([a, b, c])
    assert r["ttft"]["mean"] == pytest.approx(.1)
    assert r["tbt"]["mean"] == pytest.approx(.04)
    assert r["tpot"]["mean"] == pytest.approx(.055)
    assert r["tpot"]["count"] == 2
    assert (r["num_preemptions"], r["num_preempted_requests"]) == (2, 1)


def test_percentile():
    assert percentile([100, 10, 20, 40, 30], 90) == pytest.approx(76)
    assert percentile([3], 99) == 3
    assert percentile([], 50) == 0
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_steady_decode():
    reqs = steady_decode(0)
    assert len(reqs) == 256 and reqs == steady_decode(0)
    assert reqs != steady_decode(1)
    assert all(r.arrival_step == 0 for r in reqs)
    assert sum(len(r.prompt_token_ids) for r in reqs) == 142827
    assert sum(r.max_tokens for r in reqs) == 133966


def test_stress_workloads():
    mixed = mixed_long_short()
    assert [r.arrival_step for r in mixed] == [0] * 128 + list(range(100, 500, 20))
    assert all(len(r.prompt_token_ids) == 3072 for r in mixed[128:])
    for reqs, lo, hi, minimum, maximum in (
        (kv_pressure(), 100, 1024, 768, 1024), (many_small(), 16, 32, 32, 64)
    ):
        assert len(reqs) == 512
        assert all(r.arrival_step == 0 and lo <= len(r.prompt_token_ids) <= hi
                   and minimum <= r.max_tokens <= maximum for r in reqs)


def test_trace(tmp_path):
    path = tmp_path / "out" / "steps.jsonl"
    with TraceWriter(path) as writer:
        writer(step(.01, .005))
        writer(step(.02, .014, .002))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 1]
    assert [row["gpu_busy"] for row in rows] == pytest.approx([.5, .8])


def test_greedy_match():
    assert greedy_match([1, 2, 3], [1, 0, 3]) == 1
    assert greedy_match([1, 2], [1]) == 1
    assert greedy_match([], [1]) == 0


def test_teacher_forced_nll():
    class NextToken:
        device = "cpu"

        def __call__(self, x):
            logits = torch.nn.functional.one_hot((x + 1) % 7, 7).bfloat16() * 5
            return SimpleNamespace(logits=logits)

    model = NextToken()
    expected = math.log(1 + 6 * math.exp(-5))
    assert teacher_forced_nll(model, [0, 1], [2, 3]) == pytest.approx(expected, abs=1e-6)
    # Only the first prediction misses. The second must condition on the actual 4.
    assert teacher_forced_nll(model, [0, 1], [4, 5]) == pytest.approx(expected + 2.5)
    with pytest.raises(ValueError):
        teacher_forced_nll(model, [0], [])


def test_compare():
    golden = dict(greedy_match=20, nll=.5)
    assert not compare(dict(greedy_match=10, nll=.8), golden)
    assert len(compare(dict(greedy_match=9, nll=.81), golden)) == 2
    invalid = dict(greedy_match=math.nan, nll=math.inf)
    assert len(compare(invalid, golden)) == 2
    with pytest.raises(ValueError):
        compare(golden, invalid)


@pytest.fixture(scope="module")
def model():
    from nanovllm import LLM

    path = os.path.expanduser(os.getenv("NANOVLLM_TEST_MODEL", "~/huggingface/Qwen3-0.6B"))
    return LLM(path, gpu_memory_utilization=.5, max_model_len=4096)


@pytest.fixture
def engine(model):
    model.trace = None
    while not model.is_finished():
        model.step()
    model.step_records.clear()
    model.request_records.clear()
    yield model
    model.trace = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Qwen3-0.6B")
class TestGPU:
    def test_step_records(self, engine):
        from bench.run import drive

        elapsed = drive(engine, [Request(0, [10, 11], 3), Request(0, [12], 2)])
        steps = engine.step_records
        assert [s.is_prefill for s in steps] == [True, False, False]
        assert [s.batch_size for s in steps] == [2, 2, 1]
        assert sum(s.wall for s in steps) <= elapsed
        for s in steps:
            assert 0 < s.gpu_forward < s.wall and 0 < s.gpu_sample < s.wall
            assert all(getattr(s, key) >= 0 for key in (
                "cpu_schedule", "cpu_prepare", "cpu_launch", "cpu_sample_wait", "cpu_postprocess"
            ))
        assert sorted(i for s in steps for i in s.finished) == sorted(steps[0].seq_ids)
        assert sorted(len(r.token_times) for r in engine.request_records) == [2, 3]

    def test_chunked_prefill(self, engine, monkeypatch):
        from bench.run import drive

        monkeypatch.setattr(engine.scheduler, "max_num_batched_tokens", 4)
        drive(engine, [Request(0, list(range(10)), 2)])
        assert [s.num_tokens for s in engine.step_records] == [4, 4, 2, 1]
        assert len(engine.request_records[0].token_times) == 2

    def test_preemption(self, engine, monkeypatch):
        from bench.run import drive

        # Force a single allocation failure independent of available VRAM.
        bm = engine.scheduler.block_manager
        original = bm.can_append
        def fail_once(seq):
            monkeypatch.setattr(bm, "can_append", original)
            return False

        monkeypatch.setattr(bm, "can_append", fail_once)
        drive(engine, [Request(0, [11], 3), Request(0, [12], 3)])
        victims = [i for s in engine.step_records for i in s.preempted]
        assert len(victims) == 1
        assert victims == [r.seq_id for r in engine.request_records if r.num_preemptions]
        assert sum(r.num_preemptions for r in engine.request_records) == 1
        assert all(len(r.token_times) == 3 for r in engine.request_records)

    def test_drive(self, engine):
        from bench.run import drive

        seen = []
        engine.trace = seen.append
        drive(engine, [Request(0, [1], 1), Request(10, [2], 3)], num_steps=2)
        assert len(seen) == 2 and seen == engine.step_records
        assert len(engine.request_records) == 1 and not engine.is_finished()

    def test_warmup(self, engine):
        from bench.run import warmup

        warmup(engine)
        assert engine.is_finished()
        assert not engine.step_records and not engine.request_records
