"""Paired Python/C++ benchmark with one warmed model and a fresh scheduler per run."""
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace


def main():
    os.environ.update(METADATA_MODE="direct", PACKED_DECODE="1", GRAPH_DIRECT_INPUT="1")
    import torch
    from bench.run import LLM, SCENARIOS, measure, warmup

    model = os.path.expanduser(os.getenv("NANOVLLM_TEST_MODEL", "~/huggingface/Qwen3-0.6B"))
    engine = LLM(model, scheduler_backend="cpp", scheduler_policy="alternate",
                 kv_blocks_override=1000)
    cfg = engine.model_runner.config
    dest = Path("out/2_6_pair.json")
    dest.parent.mkdir(exist_ok=True)
    results = []
    for name in ("many_small", "gc_churn", "steady_decode"):
        args = SimpleNamespace(model=model, scenario=name, seed=0, trace=None,
                               num_steps=None, enforce_eager=False)
        requests = SCENARIOS[name](seed=args.seed)
        cfg.prefill_attempt_interval = 10 if name == "gc_churn" else 70
        expected = sum(r.n * r.max_tokens for r in requests)
        reference = None
        for repeat in range(5):
            order = ("python", "cpp") if repeat % 2 == 0 else ("cpp", "python")
            for backend in order:
                cfg.scheduler_backend = backend
                engine.reset_scheduler(cfg)
                engine.step_records.clear()
                engine.request_records.clear()
                engine.total_recomputed_tokens = 0
                if repeat == 0:
                    warmup(engine)
                    engine.reset_scheduler(cfg)
                torch.manual_seed(args.seed)
                torch.cuda.synchronize()
                report = measure(engine, requests, args)
                signature = [(s.kind, s.batch_size, s.num_tokens, s.output_tokens,
                              s.used_cuda_graph) for s in engine.step_records]
                if report["success_rate"] != 1 or report["total_generated_tokens"] != expected:
                    raise RuntimeError(f"Incomplete workload: {name} {backend}")
                if reference is None:
                    reference = signature
                if signature != reference:
                    raise RuntimeError(f"Batch or graph mismatch: {name} {backend}")
                if repeat:  # Discard one full workload per backend.
                    results.append(dict(report, repeat=repeat))
                    dest.write_text(json.dumps(results, indent=2))
        for backend in ("python", "cpp"):
            runs = [r for r in results if r["scenario"] == name and r["scheduler_backend"] == backend]
            dec = [r["steps"]["decode"] for r in runs]
            print(name, backend, "tok/s", [round(r["throughput"]) for r in runs],
                  "median", round(median(r["throughput"] for r in runs)))
            print("Decode median of means (ms)", {
                k: round(1000 * median(d[k]["mean"] for d in dec), 4)
                for k in ("cpu_schedule", "cpu_prepare", "cpu_postprocess", "wall", "gpu_forward")
            })


if __name__ == "__main__":
    main()
