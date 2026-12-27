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

    for phase, is_prefill in [
        ("prefill", True),
        ("decode", False),
    ]:
        steps = [
            record for record in records
            if record.is_prefill == is_prefill
        ]

        total_wall = sum(s.wall for s in steps)

        total_gpu = sum(
            s.gpu_forward + s.gpu_sample
            for s in steps
        )

        total_tokens = sum(s.num_tokens for s in steps)

        result[phase] = {
            "num_steps": len(steps),
            "num_tokens": total_tokens,
            "gpu_busy": total_gpu / total_wall if total_wall else 0.0,
            "throughput": total_tokens / total_wall if total_wall else 0.0,
            "batch_size": summarize_values(
                [s.batch_size for s in steps]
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

    if "prefill_attempt_interval" in report:
        lines.append(
            f"Prefill interval: {report['prefill_attempt_interval']}  "
            f"KV watermark: {report['prefill_watermark']:.1%}"
        )

    if rate is not None:
        lines.append(f"Throughput: {rate:.2f} tok/s")
    else:
        lines.append("Throughput: N/A (partial run)")

    for phase in ("prefill", "decode"):
        s = report["steps"][phase]

        if not s["num_steps"]:
            continue

        lines.append(f"\n===== {phase.upper()} =====")
        lines.append(f"Steps: {s['num_steps']}")
        lines.append(f"Tokens: {s['num_tokens']}")
        lines.append(f"Avg batch size: {s['batch_size']['mean']:.2f}")
        lines.append(f"GPU busy: {s['gpu_busy']:.2%}")
        lines.append(f"Throughput: {s['throughput']:.2f} tok/s")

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

    return "\n".join(lines)
