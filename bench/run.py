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
from bench.gc_probe import GCProbe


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
                temperature=req.temperature,
                ignore_eos=True,
                max_tokens=req.max_tokens,
                n=req.n,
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
    engine.total_recomputed_tokens = 0


def measure(engine: LLM, requests: list[Request], args) -> dict:
    trace = TraceWriter(args.trace) if args.trace else nullcontext()

    with trace as writer:
        engine.trace = writer

        probe = GCProbe() if getattr(args, "gc_probe", False) else None

        try:
            with profiler.profile():
                with probe if probe is not None else nullcontext():
                    elapsed = drive(engine, requests, args.num_steps)
        finally:
            engine.trace = None

        if probe is not None:
            probe.report(elapsed)
            probe.report_steps(engine.step_records)
            probe.report_tbt(
                engine.request_records,
                engine.step_records,
            )

    records = engine.request_records

    # 正常完成的请求
    successful = [
        r for r in records
        if r.finish_reason in {"stop", "length"}
    ]

    # 所有非正常完成的终态请求
    failed = [
        r for r in records
        if r.finish_reason not in {"stop", "length"}
    ]

    # 因抢占而被直接终止的请求
    stopped = [
        r for r in failed
        if r.finish_reason == "insufficient_system_resource"
    ]

    # 请求延迟只统计正常完成的请求
    request_stats = summarize_requests(successful)
    step_stats = summarize_steps(engine.step_records)

    groups = {}

    if args.scenario == "mixed_long_short":
        groups = {
            "short": summarize_requests([
                r for r in successful
                if 32 <= r.num_prompt_tokens <= 128
            ]),
            "long": summarize_requests([
                r for r in successful
                if r.num_prompt_tokens == 3072
            ]),
        }

    # 输入请求数量
    num_input_requests = len(requests)

    # 预期输出分支数量
    expected_outputs = sum(
        req.n for req in requests
    )

    # 所有预期分支是否都已进入终态
    complete = len(records) == expected_outputs

    # 成功请求产生的 Token
    successful_tokens = request_stats["num_output_tokens"]

    # 失败请求已经产生的 Token
    failed_tokens = sum(
        r.num_completion_tokens for r in failed
    )

    # 所有终态请求产生的 Token
    total_generated_tokens = successful_tokens + failed_tokens

    # 请求成功率
    success_rate = (
        len(successful) / expected_outputs
        if complete and expected_outputs > 0
        else None
    )

    # 成功请求吞吐量
    throughput = (
        successful_tokens / elapsed
        if complete and elapsed > 0
        else None
    )

    # 总生成吞吐量
    raw_throughput = (
        total_generated_tokens / elapsed
        if complete and elapsed > 0
        else None
    )

    # 重计算量
    recomputed_tokens = engine.total_recomputed_tokens

    # 重计算比例
    recompute_ratio = (
        recomputed_tokens / successful_tokens
        if complete and successful_tokens > 0
        else None
    )

    # KV Cache 峰值占用
    num_blocks = engine.model_runner.config.num_kvcache_blocks

    peak_kv_blocks = max(
        (
            round(step.kv_usage * num_blocks)
            for step in engine.step_records
        ),
        default=0,
    )

    return {
        "scenario": args.scenario,
        "model": args.model,
        "seed": args.seed,
        "prefill_attempt_interval": engine.scheduler.prefill_attempt_interval,
        "prefill_watermark": engine.scheduler.prefill_watermark,
        "request_groups": groups,
        "elapsed": elapsed,
        "num_input_requests": num_input_requests,
        "total_requests": expected_outputs,
        "throughput": throughput,
        "steps": step_stats,
        "requests": request_stats,
        "preemptions": (
            sum(r.num_preemptions for r in records)
            if complete
            else sum(len(s.preempted) for s in engine.step_records)
        ),
        "scheduler_backend": engine.scheduler_backend,
        "scheduler_policy": engine.scheduler.scheduler_policy,
        "mixed_token_budget": engine.scheduler.mixed_token_budget,
        "enforce_eager": args.enforce_eager,
        "num_kvcache_blocks": num_blocks,
        "preemption_policy": engine.scheduler.preemption_policy,
        "stop_preempted_request": (
            engine.scheduler.stop_preempted_request
        ),
        "terminal_requests": len(records),
        "success_rate": success_rate,

        "num_failed_requests": len(failed),
        "num_stopped_preemptions": len(stopped),

        "failed_output_tokens": failed_tokens,
        "total_generated_tokens": total_generated_tokens,

        "raw_throughput": raw_throughput,

        "recomputed_tokens": recomputed_tokens,
        "recompute_ratio": recompute_ratio,

        "peak_kv_blocks": peak_kv_blocks,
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
    parser.add_argument(
        "--preemption-policy",
        choices=["tail", "longest"],
        default="longest",
    )

    parser.add_argument(
        "--stop-preempted-request",
        action="store_true",
    )

    parser.add_argument(
        "--kv-blocks-override",
        type=int,
        default=None,
    )
    parser.add_argument("--gc-probe", action="store_true")
    parser.add_argument("--scheduler-backend", choices=["python", "cpp"], default="python")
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

        scheduler_backend=args.scheduler_backend,
        scheduler_policy=args.scheduler_policy,
        mixed_token_budget=args.mixed_token_budget,
        preemption_policy=args.preemption_policy,
        stop_preempted_request=args.stop_preempted_request,
        kv_blocks_override=args.kv_blocks_override,
    )

    print(f"Scheduler backend: {args.scheduler_backend}")
    warmup(engine)

    report = measure(engine, requests, args)

    for phase, stats in report["steps"].items():
        if stats["num_steps"]:
            print(f"{phase} graph hits={stats['graph_hits']}/{stats['num_steps']}")
    report["dynamic_budget"] = args.dynamic_budget
    report["latency_profile"] = args.latency_profile
    report["deadline_aware"] = args.deadline_aware
    print(f"Preemption policy: {args.preemption_policy}")
    print(f"Stop preempted: {args.stop_preempted_request}")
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
