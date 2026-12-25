import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

import math
from statistics import mean

PROMPTS = [
    "The capital of France is",
    "The first person to walk on the Moon was",
    "The largest planet in our solar system is",
    "The theory of relativity was developed by",
    "In Python, a function is defined using",
    "The Pythagorean theorem states that",
    "Once upon a time, there was a young",
    "Artificial intelligence is a branch of",
]

NUM_TOKENS = 32

@torch.inference_mode()
def teacher_forced_nll(
    model,
    prompt: list[int],
    output: list[int],
) -> float:
    if not prompt or not output:
        raise ValueError("prompt and output must be non-empty")

    input_ids = torch.tensor(
        [prompt + output],
        dtype=torch.long,
        device=model.device,
    )

    logits = model(input_ids).logits

    p = len(prompt)
    n = len(output)

    prediction_logits = logits[:, p - 1:p - 1 + n, :]
    target_ids = input_ids[:, p:p + n]

    log_probs = F.log_softmax(prediction_logits.float(), dim=-1)

    selected = log_probs.gather(
        dim=-1,
        index=target_ids.unsqueeze(-1),
    )

    return -selected.mean().item()


def greedy_match(
    reference: list[int],
    output: list[int],
) -> int:
    count = 0

    for ref_token, out_token in zip(reference, output):
        if ref_token != out_token:
            break

        count += 1

    return count


def compare(current: dict, golden: dict) -> list[str]:
    if not all(
        math.isfinite(golden[key])
        for key in ("greedy_match", "nll")
    ):
        raise ValueError("Invalid golden baseline")

    failures = []

    min_match = golden["greedy_match"] * 0.5
    max_nll = golden["nll"] + 0.3

    match = current["greedy_match"]
    nll = current["nll"]

    if not math.isfinite(match) or match < min_match:
        failures.append(
            f"greedy_match: {match:.3f} < {min_match:.3f}"
        )

    if not math.isfinite(nll) or nll > max_nll:
        failures.append(
            f"nll: {nll:.3f} > {max_nll:.3f}"
        )

    return failures


def evaluate(model_path: str) -> dict:
    from nanovllm import LLM, SamplingParams
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)

    engine = LLM(
        model_path,
        gpu_memory_utilization=0.5,
        max_model_len=4096,
    )

    tokenizer = engine.tokenizer

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
    ).to("cuda").eval()

    prompts = [
        tokenizer.encode(prompt)
        for prompt in PROMPTS
    ]

    params = SamplingParams(
        temperature=1e-3,
        max_tokens=NUM_TOKENS,
        ignore_eos=True,
    )

    outputs = engine.generate(
        prompts,
        params,
        use_tqdm=False,
    )

    results = []

    for text, prompt, output in zip(PROMPTS, prompts, outputs):
        nano_ids = output["token_ids"]

        if len(nano_ids) != NUM_TOKENS:
            raise ValueError("Unexpected output length")

        input_ids = torch.tensor(
            [prompt],
            dtype=torch.long,
            device=hf_model.device,
        )

        with torch.inference_mode():
            hf_output = hf_model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=NUM_TOKENS,
                min_new_tokens=NUM_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        hf_ids = hf_output[0, len(prompt):].tolist()

        match = greedy_match(hf_ids, nano_ids)

        nll = teacher_forced_nll(
            hf_model,
            prompt,
            nano_ids,
        )

        results.append({
            "prompt": text,
            "greedy_match": match,
            "nll": nll,
        })

        print(f"\nPrompt: {text}")
        print(f"Nano: {tokenizer.decode(nano_ids)}")
        print(f"HF:   {tokenizer.decode(hf_ids)}")
        print(f"Greedy match: {match}/{NUM_TOKENS}")
        print(f"NLL: {nll:.4f}")

    if len(results) != len(PROMPTS):
        raise ValueError("Missing evaluation results")

    return {
        "greedy_match": mean(
            r["greedy_match"] for r in results
        ),
        "nll": mean(
            r["nll"] for r in results
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="~/huggingface/Qwen3-0.6B",
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument("--write", type=str)
    group.add_argument("--golden", type=str)

    args = parser.parse_args()

    model_path = os.path.expanduser(args.model)

    result = evaluate(model_path)

    print("\n===== CORRECTNESS =====")
    print(f"Greedy match: {result['greedy_match']:.3f}")
    print(f"NLL: {result['nll']:.4f}")

    if args.write:
        path = Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print(f"Golden saved to {path}")

    else:
        golden = json.loads(
            Path(args.golden).read_text(encoding="utf-8")
        )

        failures = compare(result, golden)

        if failures:
            for failure in failures:
                print(f"FAIL: {failure}")

            raise SystemExit(1)

        print("OK")


if __name__ == "__main__":
    main()
