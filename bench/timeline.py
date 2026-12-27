import argparse
import os
from pathlib import Path

import torch
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function,
)

from nanovllm import LLM, SamplingParams
from bench.workloads import steady_decode
from bench.run import warmup


def capture(engine: LLM, phase: str, path: Path):
    activities = [
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ]

    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:

        for i in range(3):
            with record_function(f"{phase} step {i}"):
                engine.step()

            record = engine.step_records[-1]
            assert record.kind == phase

    prof.export_chrome_trace(str(path))

    print(f"Saved trace to {path}")


def probe(engine, case, out):
    from random import Random
    from unittest.mock import patch
    from bench.kernel_trace import report

    rng = Random(42)
    mixed = case == "mixed"
    def add(length):
        engine.add_request(rng.choices(range(100, 30000), k=length),
                           SamplingParams(temperature=0.6, max_tokens=32, ignore_eos=True))

    def prepare():
        for _ in range(128):
            add(64)
        while engine.scheduler.waiting:
            engine.step()
        for _ in range(3):
            engine.step()
        if mixed:
            add(3072)

    def sample():
        engine.step()
        r = engine.step_records[-1]
        expected = ("mixed", 128, 896) if mixed else ("decode", 128, 0)
        actual = (r.kind, r.decode_tokens, r.prefill_tokens)
        if actual != expected:
            raise RuntimeError(f"{case}: expected {expected}, got {actual}")
        print(f"{case} wall={r.wall*1000:.3f} launch={r.cpu_launch*1000:.3f} "
              f"forward={r.gpu_forward*1000:.3f} ms")

    # Fresh token IDs on each pass prevent prefix-cache hits.
    prepare()
    print("Unprofiled")
    for _ in range(3):
        sample()
    while not engine.is_finished():
        engine.step()
    prepare()
    torch.cuda.synchronize()
    runner = engine.model_runner
    forward = runner.run_model
    names = []

    def marked(*args, **kwargs):
        names.append(f"{case} forward {len(names)}")
        with record_function(names[-1]):
            return forward(*args, **kwargs)

    print("Profiled")
    with patch.object(runner, "run_model", marked), profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(3):
            sample()
    path = out / f"forward_{case}.json"
    prof.export_chrome_trace(str(path))
    report(path, names)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["steady_decode"],
        default="steady_decode",
    )

    parser.add_argument(
        "--model",
        default="~/huggingface/Qwen3-0.6B",
    )

    parser.add_argument("--probe", choices=["graph", "eager", "mixed"])
    args = parser.parse_args()
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    if args.probe:
        engine = LLM(os.path.expanduser(args.model), max_model_len=4096,
                     scheduler_policy="sarathi", mixed_token_budget=1024,
                     enforce_eager=args.probe in ("eager", "mixed"))
        warmup(engine)
        return probe(engine, args.probe, out)

    engine = LLM(
        os.path.expanduser(args.model),
        max_model_len=4096,
        scheduler_policy="alternate",  # legacy trace expects three pure prefill steps
    )

    warmup(engine)

    requests = steady_decode(seed=0)

    for req in requests:
        params = SamplingParams(
            temperature=0.6,
            max_tokens=req.max_tokens,
            ignore_eos=True,
        )

        engine.add_request(
            req.prompt_token_ids,
            params,
        )

    capture(
        engine,
        "prefill",
        out / "steady_decode_prefill.json",
    )

    while engine.scheduler.waiting:
        engine.step()

    capture(
        engine,
        "decode",
        out / "steady_decode_decode.json",
    )


if __name__ == "__main__":
    main()
