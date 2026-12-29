from statistics import mean


def percentile(values: list[float], p: float) -> float:
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")

    if not values:
        return 0.0

    values = sorted(values)

    pos = (len(values) - 1) * p / 100
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)

    weight = pos - lo

    return values[lo] * (1 - weight) + values[hi] * weight


def summarize_values(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": mean(values) if values else 0.0,
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
        "max": max(values, default=0.0),
    }


TIMING_FIELDS = (
    "wall",
    "cpu_schedule",
    "cpu_prepare",
    "cpu_launch",
    "cpu_sample_wait",
    "cpu_postprocess",
    "gpu_forward",
    "gpu_sample",
)


def summarize_steps(records: list) -> dict:
    result = {}

    for phase in ("prefill", "decode", "mixed"):
        steps = [
            record for record in records
            if (
                record.kind
                or ("prefill" if record.is_prefill else "decode")
            ) == phase
        ]

        total_wall = sum(s.wall for s in steps)

        total_gpu = sum(
            s.gpu_forward + s.gpu_sample
            for s in steps
        )

        total_tokens = sum(s.num_tokens for s in steps)

        prefill_tokens = sum(s.prefill_tokens for s in steps)
        decode_tokens = sum(s.decode_tokens for s in steps)
        output_tokens = sum(s.output_tokens for s in steps)

        result[phase] = {
            "num_steps": len(steps),
            "graph_hits": sum(s.used_cuda_graph for s in steps),
            "num_tokens": total_tokens,

            "prefill_tokens": prefill_tokens,
            "decode_tokens": decode_tokens,
            "output_tokens": output_tokens,

            "total_wall": total_wall,

            "gpu_busy": (
                total_gpu / total_wall
                if total_wall else 0.0
            ),

            "throughput": (
                total_tokens / total_wall
                if total_wall else 0.0
            ),

            "output_throughput": (
                output_tokens / total_wall
                if total_wall else 0.0
            ),

            "batch_size": summarize_values(
                [s.batch_size for s in steps]
            ),

            "kv_usage": summarize_values(
                [s.kv_usage for s in steps]
            ),

            "waiting_size": summarize_values(
                [s.waiting_size for s in steps]
            ),

            "running_size": summarize_values(
                [s.running_size for s in steps]
            ),
        }

        for field in TIMING_FIELDS:
            values = [getattr(s, field) for s in steps]
            result[phase][field] = summarize_values(values)

    return result


def summarize_requests(records: list) -> dict:
    ttfts = [
        r.ttft
        for r in records
        if r.token_times
    ]

    tbts = [
        tbt
        for r in records
        for tbt in r.tbt
    ]

    tpots = [
        (r.token_times[-1] - r.token_times[0])
        / (len(r.token_times) - 1)
        for r in records
        if len(r.token_times) > 1
    ]

    return {
        "num_requests": len(records),
        "num_output_tokens": sum(
            r.num_completion_tokens for r in records
        ),
        "ttft": summarize_values(ttfts),
        "tbt": summarize_values(tbts),
        "tpot": summarize_values(tpots),
        "num_preemptions": sum(
            r.num_preemptions for r in records
        ),
        "num_preempted_requests": sum(
            r.num_preemptions > 0 for r in records
        ),
    }


def format_report(report: dict) -> str:
    q = report["requests"]
    rate = report["throughput"]

    lines = [
        f"Scenario: {report['scenario']}",
        f"Elapsed: {report['elapsed']:.3f}s",
        f"Completed: {q['num_requests']}/{report['total_requests']}",
        f"Output tokens (completed): {q['num_output_tokens']}",
    ]
    if "num_input_requests" in report:
        lines.append(
            f"Input requests: "
            f"{report['num_input_requests']}"
        )

        lines.append(
            f"Expected outputs: "
            f"{report['total_requests']}"
        )

    if "scheduler_policy" in report:
        policy = report["scheduler_policy"]

        lines.append(f"Scheduler policy: {policy}")
        lines.append(f"Enforce eager: {report['enforce_eager']}")
        lines.append(f"KV blocks: {report['num_kvcache_blocks']}")
        if "peak_kv_blocks" in report:
            lines.append(
                f"Peak KV blocks: {report['peak_kv_blocks']}"
            )

        if policy == "alternate":
            lines.append(
                f"Prefill interval: "
                f"{report['prefill_attempt_interval']}"
            )

        elif policy == "sarathi":
            lines.append(
                f"Mixed token budget: "
                f"{report['mixed_token_budget']}"
            )

        lines.append(
            f"KV watermark: {report['prefill_watermark']:.1%}"
        )

    if rate is not None:
        lines.append(f"Throughput: {rate:.2f} tok/s")
    else:
        lines.append("Throughput: N/A (partial run)")

    for phase in ("prefill", "decode", "mixed"):
        s = report["steps"][phase]

        if not s["num_steps"]:
            continue

        lines.append(f"\n===== {phase.upper()} =====")

        lines.append(f"Steps: {s['num_steps']}")
        lines.append(f"Compute tokens: {s['num_tokens']}")
        lines.append(f"Prefill tokens: {s['prefill_tokens']}")
        lines.append(f"Decode tokens: {s['decode_tokens']}")
        lines.append(f"Output tokens: {s['output_tokens']}")

        lines.append(
            f"Total wall: {s['total_wall']:.3f} s"
        )

        lines.append(
            f"Avg batch size: {s['batch_size']['mean']:.2f}"
        )

        lines.append(
            f"GPU busy: {s['gpu_busy']:.2%}"
        )

        lines.append(
            f"Compute throughput: {s['throughput']:.2f} tok/s"
        )

        lines.append(
            f"Output throughput: {s['output_throughput']:.2f} tok/s"
        )

        lines.append(
            f"Avg KV usage: {s['kv_usage']['mean']:.2%}"
        )

        lines.append(
            f"Max KV usage: {s['kv_usage']['max']:.2%}"
        )

        lines.append(
            f"Avg waiting size: {s['waiting_size']['mean']:.2f}"
        )

        lines.append(
            f"Avg running size: {s['running_size']['mean']:.2f}"
        )

        for key in TIMING_FIELDS:
            lines.append(
                f"  {key:<18}"
                f"mean={s[key]['mean'] * 1000:8.3f} ms  "
                f"p99={s[key]['p99'] * 1000:8.3f} ms"
            )

    lines.append("\n===== REQUESTS (completed) =====")

    for key in ("ttft", "tbt", "tpot"):
        m = q[key]

        if m["count"]:
            lines.append(
                f"{key.upper():<6}"
                f"mean={m['mean'] * 1000:8.2f} ms  "
                f"p50={m['p50'] * 1000:8.2f} ms  "
                f"p99={m['p99'] * 1000:8.2f} ms  "
                f"max={m['max'] * 1000:8.2f} ms"
            )

    for group, key in (("short", "tbt"), ("long", "ttft")):
        stats = report.get("request_groups", {}).get(group)
        if stats is None:
            continue
        m = stats[key]
        lines.append(f"\n===== {group.upper()} PROMPTS ({stats['num_requests']}) =====")
        if not m["count"]:
            lines.append(f"{key.upper()}: N/A")
            continue
        values = "  ".join(
            f"{field}={m[field] * 1000:.2f} ms"
            for field in ("mean", "p50", "p99", "max")
        )
        lines.append(f"{key.upper()}  {values}")

    lines.append(f"Total preemptions: {report['preemptions']}")
    lines.append(
        f"Preempted completed requests: "
        f"{q['num_preempted_requests']}"
    )

    if "success_rate" in report:
        lines.append("\n===== PREEMPTION & SUCCESS =====")

        lines.append(
            f"Successful requests: "
            f"{q['num_requests']}/{report['total_requests']}"
        )

        lines.append(
            f"Failed requests: "
            f"{report['num_failed_requests']}"
        )

        lines.append(
            f"Stopped by preemption: "
            f"{report['num_stopped_preemptions']}"
        )

        if report["success_rate"] is not None:
            lines.append(
                f"Success rate: {report['success_rate']:.2%}"
            )

        lines.append(
            f"Failed output tokens: "
            f"{report['failed_output_tokens']}"
        )

        lines.append(
            f"Recomputed tokens: "
            f"{report['recomputed_tokens']}"
        )

        if report["recompute_ratio"] is not None:
            lines.append(
                f"Recompute ratio: "
                f"{report['recompute_ratio']:.2%}"
            )

        if report["raw_throughput"] is not None:
            lines.append(
                f"Raw throughput: "
                f"{report['raw_throughput']:.2f} tok/s"
            )

        if report["throughput"] is not None:
            lines.append(
                f"Successful throughput: "
                f"{report['throughput']:.2f} tok/s"
            )

    return "\n".join(lines)
