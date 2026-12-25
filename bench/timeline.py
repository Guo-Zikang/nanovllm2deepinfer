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
            assert record.is_prefill == (phase == "prefill")

    prof.export_chrome_trace(str(path))

    print(f"Saved trace to {path}")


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

    args = parser.parse_args()

    engine = LLM(
        os.path.expanduser(args.model),
        max_model_len=4096,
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

    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)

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
