"""Fit a P90 mixed-step lookup table on fixed-budget H100 traces."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from bench.metrics import percentile


def samples(root, seed):
    for budget in (1024, 2048):
        path = root / f"steady-70-{seed}-{budget}" / "mixed.jsonl"
        for line in path.read_text().splitlines():
            r = json.loads(line)
            n = r["decode"] + r["prefill"]
            if r["graph"] and n > 512:
                yield r["decode"] // 32, 1024 if n <= 1024 else 2048, r["wall_ms"]


def fit(root):
    groups = defaultdict(list)
    for seed in (101, 202):
        for d, t, wall in samples(root, seed):
            groups[d, t].append(wall)
    table = []
    for d in range(max(i for i,t in groups)+1):
        vals = [groups[d,t] for t in (1024,2048)]
        if min(map(len, vals)) < 10:
            break
        table.append([round(percentile(v, 90), 4) for v in vals])
    if not table:
        raise ValueError("insufficient calibration data")
    return dict(bin_width=32, buckets=[1024,2048], p90_ms=table)


def evaluate(root, model):
    for t in model["buckets"]:
        errors = [model["p90_ms"][d][model["buckets"].index(t)] - wall
                  for d, size, wall in samples(root, 303)
                  if size == t and d < len(model["p90_ms"])]
        print(t, len(errors), "MAE", round(mean(map(abs, errors)), 3),
              "coverage", round(mean(e >= 0 for e in errors), 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = fit(args.root)
    args.output.write_text(json.dumps(model, indent=2)+"\n")
    evaluate(args.root, model)
