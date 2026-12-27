"""Summarize single-GPU Kineto ranges. Chrome trace timestamps are in us."""
import json
from pathlib import Path


def summarize(events, name):
    slices = [e for e in events if e.get("ph") == "X"]
    cpu, gpu = [
        [e for e in slices if e.get("cat") == cat and e["name"] == name]
        for cat in ("user_annotation", "gpu_user_annotation")
    ]
    if len(cpu) != 1 or len(gpu) != 1:
        raise ValueError(f"{name}: expected one CPU and one GPU range, got {len(cpu)}, {len(gpu)}")
    host, device = cpu[0], gpu[0]
    calls = [e["name"] for e in slices if e.get("cat") == "cuda_runtime"
             and e["tid"] == host["tid"]
             and host["ts"] <= e["ts"] < host["ts"] + host["dur"]]
    start = device["ts"]
    end = start + device["dur"]
    intervals = []
    for e in slices:
        if e.get("cat") != "kernel" or e["pid"] != device["pid"]:
            continue
        left, right = max(start, e["ts"]), min(end, e["ts"] + e["dur"])
        if left < right:
            intervals.append((left, right))
    if not intervals:
        raise ValueError(f"{name}: no CUDA kernels visible, check CUPTI capture")
    active = 0
    cursor = start
    for left, right in sorted(intervals):
        active += max(0, right - max(cursor, left))
        cursor = max(cursor, right)
    return dict(span_ms=(end-start)/1000, kernel_ms=active/1000,
                gap_ms=(end-start-active)/1000, coverage_pct=100*active/(end-start),
                kernels=len(intervals), graph_launch=calls.count("cudaGraphLaunch"),
                kernel_launch=sum(c.startswith("cudaLaunchKernel") for c in calls))


def report(path, names):
    events = json.loads(Path(path).read_text())["traceEvents"]
    for name in names:
        row = summarize(events, name)
        print(name, " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in row.items()))
