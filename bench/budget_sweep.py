"""One policy per process. Pass 0 for Alternate-70, or the Sarathi budget."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from bench.run import LLM, measure, warmup
from bench.workloads import mixed_long_short
from nanovllm.engine.scheduler import Scheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("budget", type=int, choices=[0, 512, 1024, 2048, 4096])
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    args = parser.parse_args()
    args.model = os.path.expanduser(args.model)
    args.scenario = "mixed_long_short"
    args.trace = args.num_steps = None
    args.enforce_eager = False
    args.seed = 0
    gpu = torch.cuda.get_device_name()
    print(gpu, args.budget)
    engine = LLM(args.model, max_model_len=4096, prefill_attempt_interval=70,
                 prefill_watermark=.9, scheduler_policy="sarathi" if args.budget else "alternate",
                 mixed_token_budget=args.budget or 1024)
    warmup(engine)
    out = Path("out/budget_sweep")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(3):
        # Avoid reusing cached prefixes from a previous repetition.
        engine.scheduler = Scheduler(engine.model_runner.config)
        engine.step_records.clear()
        engine.request_records.clear()
        torch.manual_seed(42)
        r = measure(engine, mixed_long_short(args.seed), args)
        assert r["requests"]["num_requests"] == 148 and r["requests"]["num_output_tokens"] == 66816
        m = r["steps"]["mixed"]
        hits = m["graph_hits"]
        misses = m["num_steps"] - hits
        r.update(gpu=gpu, mixed_graph_hits=hits, mixed_graph_misses=misses)
        (out / f"{args.budget}_{i}.json").write_text(json.dumps(r, indent=2))
        s = r["request_groups"]["short"]["tbt"]
        l = r["request_groups"]["long"]["ttft"]
        rows.append([r["throughput"], hits, misses, r["preemptions"],
                     *[1000*m[k]["mean"] for k in ("wall", "cpu_launch", "gpu_forward")],
                     1000*m["total_wall"], 1000*r["steps"]["decode"]["total_wall"],
                     *[1000*x[k] for x in (s, l) for k in ("mean", "p99", "max")]])
    print("budget", args.budget, "rates", [round(row[0]) for row in rows])
    print("median rate hits misses preempt wall launch forward mixed_total decode_total short(mean p99 max) long(mean p99 max)")
    print(*[round(median(col), 3) for col in zip(*rows)])


if __name__ == "__main__":
    main()
