import argparse
import json
import os

from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from torch.cuda import nvtx, profiler

from nanovllm import LLM, SamplingParams
from bench.workloads import Request, SCENARIOS
from bench.metrics import (
    summarize_steps,
    summarize_requests,
    format_report,
)
from bench.trace import TraceWriter


def drive(
    engine: LLM,
    requests: list[Request],
    num_steps: int | None = None,
) -> float:
    i = 0
    tick = 0
    executed = 0

    start = perf_counter()

    while num_steps is None or executed < num_steps:

        while i < len(requests) and requests[i].arrival_step <= tick:
            req = requests[i]

            params = SamplingParams(
                temperature=0.6,
                ignore_eos=True,
                max_tokens=req.max_tokens,
            )

            engine.add_request(req.prompt_token_ids, params)
            i += 1

        if engine.is_finished():
            if i == len(requests):
                break

            tick = requests[i].arrival_step
            continue

        with nvtx.range(f"step {tick}"):
            _, num_tokens = engine.step()

        if num_tokens == 0:
            continue

        executed += 1
        tick += 1

    return perf_counter() - start


def warmup(engine: LLM):
    params = SamplingParams(
        temperature=0.6,
        max_tokens=16,
        ignore_eos=True,
    )

    for batch_size in (1, 32):
        engine.generate(
            ["Benchmark: "] * batch_size,
            params,
            use_tqdm=False,
        )

    torch.cuda.synchronize()

    engine.step_records.clear()
    engine.request_records.clear()


def measure(engine: LLM, requests: list[Request], args) -> dict:
    trace = TraceWriter(args.trace) if args.trace else nullcontext()

    with trace as writer:
        engine.trace = writer

        try:
            with profiler.profile():
                elapsed = drive(engine, requests, args.num_steps)
        finally:
            engine.trace = None

    request_stats = summarize_requests(engine.request_records)
    step_stats = summarize_steps(engine.step_records)
    groups = {}
    if args.scenario == "mixed_long_short":
        groups = {
            "short": summarize_requests([
                r for r in engine.request_records if 32 <= r.num_prompt_tokens <= 128
            ]),
            "long": summarize_requests([
                r for r in engine.request_records if r.num_prompt_tokens == 3072
            ]),
        }

    complete = request_stats["num_requests"] == len(requests)

    throughput = (
        request_stats["num_output_tokens"] / elapsed
        if complete and elapsed > 0
        else None
    )

    return {
        "scenario": args.scenario,
        "model": args.model,
        "seed": args.seed,
        "prefill_attempt_interval": engine.scheduler.prefill_attempt_interval,
        "prefill_watermark": engine.scheduler.prefill_watermark,
        "request_groups": groups,
        "elapsed": elapsed,
        "total_requests": len(requests),
        "throughput": throughput,
        "steps": step_stats,
        "requests": request_stats,
        "preemptions": sum(
            len(s.preempted) for s in engine.step_records
        ),
        "scheduler_policy": engine.scheduler.scheduler_policy,
        "mixed_token_budget": engine.scheduler.mixed_token_budget,
        "enforce_eager": args.enforce_eager,
        "num_kvcache_blocks": len(
            engine.scheduler.block_manager.blocks
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=SCENARIOS.keys(),
        required=True,
    )

    parser.add_argument(
        "--model",
        default="~/huggingface/Qwen3-0.6B",
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--json", type=str)
    parser.add_argument("--trace", type=str)
    parser.add_argument("--prefill-attempt-interval", type=int, default=70)
    parser.add_argument("--prefill-watermark", type=float, default=0.9)

    parser.add_argument(
        "--scheduler-policy",
        choices=["alternate", "sarathi"],
        default="sarathi",
    )

    parser.add_argument(
        "--mixed-token-budget",
        type=int,
        default=2048,
    )

    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=16384,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
    )
    parser.add_argument("--latency-profile")
    parser.add_argument("--deadline-aware", action="store_true")
    parser.add_argument("--dynamic-budget", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable all CUDA graphs")


    args = parser.parse_args()
    if args.prefill_attempt_interval < 1 or not 0 < args.prefill_watermark <= 1:
        parser.error("Require interval >= 1 and 0 < watermark <= 1")

    args.model = os.path.expanduser(args.model)

    requests = SCENARIOS[args.scenario](seed=args.seed)

    engine = LLM(
        args.model,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        dynamic_budget=args.dynamic_budget,
        latency_profile=args.latency_profile,
        deadline_aware=args.deadline_aware,
        prefill_attempt_interval=args.prefill_attempt_interval,
        prefill_watermark=args.prefill_watermark,

        scheduler_policy=args.scheduler_policy,
        mixed_token_budget=args.mixed_token_budget,
    )

    warmup(engine)

    report = measure(engine, requests, args)

    for phase, stats in report["steps"].items():
        if stats["num_steps"]:
            print(f"{phase} graph hits={stats['graph_hits']}/{stats['num_steps']}")
    report["dynamic_budget"] = args.dynamic_budget
    report["latency_profile"] = args.latency_profile
    report["deadline_aware"] = args.deadline_aware
    print(format_report(report))

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
