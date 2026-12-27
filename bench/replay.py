"""Open-loop arrival replay. All timestamps are relative to the container clock."""
import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from copy import copy
from pathlib import Path
from random import Random

from bench.arrivals import generate
from bench.metrics import percentile, summarize_steps, summarize_values


def load_trace(path, duration):
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows or len({r["rid"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty trace with unique rid")
    for r in rows:
        if not (0 <= r["arrival_s"] < duration and min(r["prompt_len"], r["output_len"]) > 0
                and r["prompt_len"] + r["output_len"] <= 4096):
            raise ValueError(f"Invalid arrival or length for {r['rid']}")
    return sorted(rows, key=lambda r: (r["arrival_s"], r["rid"])), hashlib.sha256(data).hexdigest()


def drive(engine, rows, inputs, duration, clock=time.perf_counter, sleep=time.sleep):
    start = clock()
    deadline = 3 * duration
    sent, first, snapshots = {}, {}, []
    i = 0
    while True:
        now = clock()
        if now >= start + deadline:
            break
        while i < len(rows) and start + rows[i]["arrival_s"] <= now:
            due = rows[i]["arrival_s"]
            at = clock() - start
            sid = engine.add_request(*inputs[i], arrival_time=start + due)
            sent[i] = (sid, at)
            i += 1
        if engine.is_finished():
            if i == len(rows):
                break
            sleep(max(0, start + rows[i]["arrival_s"] - clock()))
            continue
        before = clock() - start
        _, tokens = engine.step()
        if tokens:
            step = engine.step_records[-1]
            for sid in step.seq_ids:
                first.setdefault(sid, before)
            snapshots.append((clock()-start, step.waiting_size, step.running_size, step.kv_usage))
    elapsed = max(duration, min(deadline, clock()-start))
    records = {r.seq_id: r for r in engine.request_records}
    results = []
    for i, row in enumerate(rows):
        sid, at = sent.get(i, (None, None))
        record = records.get(sid)
        times = [t-start for t in record.token_times] if record else []
        reason = record.finish_reason if record else "timeout"
        results.append(score(row, times, reason, deadline) |
                       dict(enqueue_s=at, first_schedule_s=first.get(sid), token_s=times))
    return results, elapsed, snapshots


def score(row, times, reason, deadline):
    complete = (reason in ("length", "stop") and len(times) == row["output_len"]
                and bool(times) and times[-1] <= deadline)
    ttft = 1000*(times[0]-row["arrival_s"]) if times else None
    gaps = [1000*(b-a) for a, b in zip(times, times[1:])]
    p99 = percentile(gaps, 99)
    return dict(row, complete=complete, reason=reason, ttft_ms=ttft, tbt99_ms=p99,
                ok=complete and ttft <= 500 and p99 <= 30,
                relaxed=complete and ttft <= (1500 if row["group"] == "document" else 500)
                and p99 <= 50 and max(gaps, default=0) <= 150)


def stats(rows, duration, elapsed):
    done = [r for r in rows if r["complete"]]
    gaps = [1000*(b-a) for r in done for a,b in zip(r["token_s"], r["token_s"][1:])]
    ok = sum(r["ok"] for r in rows)
    within = sum(r["token_s"][-1] <= duration for r in done)
    return dict(n=len(rows), completed=len(done), within=within, ok=ok,
                goodput=ok/duration, relaxed_goodput=sum(r["relaxed"] for r in rows)/duration,
                output_tps=sum(r["output_len"] for r in done)/elapsed,
                ttft=summarize_values([r["ttft_ms"] for r in done]),
                enqueue_lag=summarize_values([1000*(r["enqueue_s"]-r["arrival_s"])
                                             for r in rows if r["enqueue_s"] is not None]),
                pooled_tbt=summarize_values(gaps), over50=sum(x>50 for x in gaps),
                over100=sum(x>100 for x in gaps), tbt999=percentile(gaps, 99.9))


def dump_lines(path, items):
    path.write_text("".join(json.dumps(x, separators=(",", ":"))+"\n" for x in items))


def replay(engine, path, out, args, policy, *, dynamic=False, budget=None, profile=None, deadline=False, allow_urgent=True):
    import torch
    from nanovllm import SamplingParams
    from nanovllm.engine.scheduler import Scheduler

    rows, digest = load_trace(path, args.duration)
    cfg = copy(engine.model_runner.config)
    cfg.scheduler_policy = policy
    cfg.dynamic_budget = dynamic
    cfg.latency_profile = profile
    cfg.deadline_aware = deadline
    if budget is not None:
        cfg.mixed_token_budget = budget
    engine.scheduler = Scheduler(cfg)
    if deadline:
        engine.scheduler.deadline.allow_urgent = allow_urgent
    engine.request_records.clear()
    engine.step_records.clear()
    inputs = [(Random(r["content_seed"]).choices(range(100, 10001), k=r["prompt_len"]),
               SamplingParams(temperature=.6, ignore_eos=True, max_tokens=r["output_len"]))
              for r in rows]
    torch.manual_seed(42)
    torch.cuda.synchronize()
    results, elapsed, snapshots = drive(engine, rows, inputs, args.duration)
    out.mkdir(parents=True, exist_ok=True)
    dump_lines(out/"requests.jsonl", results)
    per_second = []
    j = 0
    state = (0, 0, 0, 0)
    for t in range(1, math.ceil(elapsed)+1):
        while j < len(snapshots) and snapshots[j][0] <= t:
            state = snapshots[j]
            j += 1
        arrived = sum(r["arrival_s"] <= t for r in results)
        finished = sum(r["complete"] and r["token_s"][-1] <= t for r in results)
        per_second.append(dict(t=t, arrived=arrived, finished=finished, backlog=arrived-finished,
                               waiting=state[1], running=state[2], kv=state[3]))
    dump_lines(out/"seconds.jsonl", per_second)
    report = stats(results, args.duration, elapsed)
    for field in ("group", "phase"):
        report[field] = {v: stats([r for r in results if r[field]==v], args.duration, elapsed)
                         for v in sorted({r[field] for r in results})}
    report.update(sha256=digest, policy=policy, model=args.model, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), blocks=cfg.num_kvcache_blocks,
                  duration=args.duration, drain=elapsed-args.duration, sampling_seed=42,
                  interval=cfg.prefill_attempt_interval, budget=cfg.mixed_token_budget,
                  watermark=cfg.prefill_watermark, steps=summarize_steps(engine.step_records),
                  preemptions=sum(len(s.preempted) for s in engine.step_records))
    mixed = [s for s in engine.step_records if s.kind == "mixed"]
    counts = dict(Counter(s.token_budget for s in mixed))
    report.update(dynamic_budget=dynamic, budget_counts=counts, latency_profile=profile, deadline_aware=deadline, allow_urgent=allow_urgent)
    dump_lines(out/"mixed.jsonl", (dict(step=i, budget=s.token_budget, decode=s.decode_tokens, predicted_ms=s.predicted_ms,
               decision=s.deadline_decision, prefill=s.prefill_tokens, wall_ms=s.wall*1000, graph=s.used_cuda_graph)
               for i,s in enumerate(engine.step_records) if s.kind == "mixed"))
    print("deadline" if deadline else "predict" if profile else "adaptive" if dynamic else "fixed", cfg.mixed_token_budget, counts,
          "mixed99", round(report["steps"]["mixed"]["wall"]["p99"]*1000,2), flush=True)
    (out/"report.json").write_text(json.dumps(report, indent=2))
    r = report
    print(path.stem, digest[:8], policy, r["n"], r["completed"], r["ok"],
          "gp %.2f relaxed %.2f ttft99 %.1f pooled99 %.1f lag99 %.1f backlog %d drain %.2f preempt %d" %
          (r["goodput"], r["relaxed_goodput"], r["ttft"]["p99"], r["pooled_tbt"]["p99"],
           r["enqueue_lag"]["p99"], r["n"]-r["within"], r["drain"], r["preemptions"]), flush=True)


def main():
    from bench.run import LLM, warmup
    p = argparse.ArgumentParser()
    p.add_argument("--arrivals", type=Path)
    p.add_argument("--duration", type=float, default=10)
    p.add_argument("--scheduler-policy", choices=["alternate", "sarathi"], default="sarathi")
    p.add_argument("--prefill-watermark", type=float, default=.9)
    p.add_argument("--prefill-attempt-interval", type=int, default=70)
    p.add_argument("--mixed-token-budget", type=int, default=2048)
    p.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--suite", action="store_true")
    p.add_argument("--dynamic-budget", action="store_true")
    p.add_argument("--budget-study", action="store_true")
    p.add_argument("--latency-profile")
    p.add_argument("--prediction-study", action="store_true")
    p.add_argument("--deadline-aware", action="store_true")
    p.add_argument("--deadline-study", action="store_true")
    p.add_argument("--urgent-study", action="store_true")
    args = p.parse_args()
    if args.deadline_aware and not args.latency_profile:
        p.error("--deadline-aware requires --latency-profile")
    if args.latency_profile and (args.dynamic_budget or args.scheduler_policy != "sarathi"
                                 or args.mixed_token_budget != 2048 or not args.arrivals):
        p.error("Use --latency-profile with a Sarathi 2048 trace without --dynamic-budget")
    if args.dynamic_budget and (not args.arrivals or args.scheduler_policy != "sarathi"):
        p.error("--dynamic-budget requires --arrivals and --scheduler-policy sarathi")
    if sum([args.suite, args.budget_study, args.prediction_study, args.deadline_study, args.urgent_study, bool(args.arrivals)]) != 1 or not 0 < args.duration < math.inf:
        p.error("Choose one study, --suite or --arrivals and a positive duration")
    args.model = os.path.expanduser(args.model)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    # Capture a common graph bank once. Only the scheduler changes between pairs.
    if not 512 <= args.mixed_token_budget <= 16384:
        p.error("budget must be in [512, 16384]")
    if args.dynamic_budget and args.mixed_token_budget <= 1024:
        p.error("Dynamic replay requires a ceiling above 1024 (default 2048)")
    engine = LLM(args.model, max_model_len=4096, scheduler_policy="alternate",
                 mixed_token_budget=args.mixed_token_budget,
                 prefill_attempt_interval=args.prefill_attempt_interval,
                 prefill_watermark=args.prefill_watermark)
    warmup(engine)
    if args.urgent_study:
        for seed in (505, 707):
            path = root/f"steady-70-{seed}.jsonl"
            dump_lines(path, generate(seed, 70, "steady", args.duration))
            for allow in (seed == 505, seed != 505):
                label = "deadline" if allow else "strict"
                replay(engine, path, root/f"{path.stem}-{label}", args, "sarathi",
                       budget=2048, profile="bench/h100_qwen3_06b.json",
                       deadline=True, allow_urgent=allow)
        return
    if args.prediction_study or args.deadline_study:
        table = "bench/h100_qwen3_06b.json"
        labels = ["2048", "dynamic", "predict"]
        traces = [("steady",70,404), ("steady",70,505), ("recovery",55,606)]
        if args.deadline_study:
            labels.append("deadline")
            traces = [("steady",70,505), ("steady",70,707), ("recovery",55,808)]
        for kind, rate, seed in traces:
            path = root/f"{kind}-{rate}-{seed}.jsonl"
            dump_lines(path, generate(seed, rate, kind, args.duration))
            for label in labels:
                replay(engine, path, root/f"{path.stem}-{label}", args, "sarathi",
                       dynamic=label=="dynamic", budget=2048,
                       profile=table if label in ("predict", "deadline") else None,
                       deadline=label=="deadline")
            labels = labels[1:]+labels[:1]
        return
    if args.budget_study:
        configs = [(2048, False), (1024, False), (2048, True)]
        for profile, rate, seed in [("steady",70,101), ("steady",70,202),
                                    ("steady",70,303), ("wave",40,303)]:
            path = root/f"{profile}-{rate}-{seed}.jsonl"
            dump_lines(path, generate(seed, rate, profile, args.duration))
            for cap, adaptive in configs:
                label = "dynamic" if adaptive else str(cap)
                replay(engine, path, root/f"{path.stem}-{label}", args, "sarathi",
                       dynamic=adaptive, budget=cap)
            configs = configs[1:] + configs[:1]
        return
    if not args.suite:
        return replay(engine, args.arrivals, root, args, args.scheduler_policy,
                      dynamic=args.dynamic_budget, profile=args.latency_profile, deadline=args.deadline_aware)
    for profile, rate in [("steady", 20), ("steady", 70), ("wave", 40), ("burst", 40)]:
        order = ["alternate", "sarathi"]
        for seed in [101, 202]:
            path = root/f"{profile}-{rate}-{seed}.jsonl"
            dump_lines(path, generate(seed, rate, profile, args.duration))
            for policy in order:
                replay(engine, path, root/f"{path.stem}-{policy}", args, policy)
            order.reverse()


if __name__ == "__main__":
    main()
