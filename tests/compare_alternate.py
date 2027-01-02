"""Run python -m tests.compare_alternate after compiling test_alternate.cpp."""
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

from tests.test_2_1 import SamplingParams, Scheduler, Sequence


def cases():
    # (capacity, max_seqs, budget, interval, watermark), arrivals by step
    yield (4, 8, 512, 70, .9), [[(256, 1), (700, 2)]] + [[]] * 5
    yield (8, 8, 2048, 2, 1.), [[(2048, 1), (513, 2)], [(513, 2)]] + [[]] * 5
    yield (4, 8, 1024, 1, 1.), [[(700, 1), (513, 2)]] + [[]] * 4
    yield (10, 8, 2048, 1, .1), [[(600, 1)], [(100, 2)]] + [[]] * 4
    for seed in (0, 1):
        rng = random.Random(seed)
        for _ in range(10):
            config = (rng.choice([5, 12, 24]), rng.choice([2, 8]),
                      rng.choice([256, 512, 1024]), rng.choice([1, 3]), rng.choice([.8, 1.]))
            yield config, [[(rng.choice([255, 256, 257, 512, 600, 1025]), rng.randrange(1, 4))
                            for _ in range(rng.randrange(3))] for _ in range(16)]


def sarathi_cases():
    for i, (config, steps) in enumerate(cases()):
        count, limit, budget, _, watermark = config
        mixed = (128, 256, 512, 1024)[i % 4]
        yield (count, limit, budget, mixed, watermark), steps
    yield (4, 8, 512, 1024, 1.), [[(256, 1), (700, 2)]] + [[]] * 5
    yield (16, 8, 512, 512, 1.), [[(1, 1)], [(512, 2)]] + [[]] * 3
    yield (16, 8, 1024, 3, 1.), [[(1, i) for i in range(1, 8)]] + [[]] * 4


def reference(config, arrivals, policy):
    count, limit, budget, arg, watermark = config
    s = Scheduler(SimpleNamespace(
        max_num_seqs=limit, max_num_batched_tokens=budget, max_model_len=8192, eos=0,
        kvcache_block_size=256, num_kvcache_blocks=count, prefill_attempt_interval=arg if policy == "alternate" else 1,
        prefill_watermark=watermark, scheduler_policy=policy, mixed_token_budget=arg if policy == "sarathi" else 1024,
    ))
    bm = s.block_manager
    # CPU tests isolate xxhash. Compare hit behavior and physical IDs, not hash values.
    bm.compute_hash = lambda ids, prefix=-1: hash((prefix, tuple(ids)))
    next_id = 0
    for step, batch in enumerate(arrivals):
        for n, token in batch:
            q = Sequence([token] * n, SamplingParams(max_tokens=1024, ignore_eos=True))
            q.seq_id = next_id
            next_id += 1
            s.add(q)
        plan = s.schedule_plan()
        line = f"{plan.n_decode}|{s.decode_step}|{len(bm.free_block_ids)}"
        for q in plan.seqs:
            line += f" {q.seq_id}:{q.num_cached_tokens}:{q.num_scheduled_tokens}:"
            line += "".join(f"{i}," for i in q.block_table)
        for queue in (s.waiting, s.running, s.finished):
            line += "|" + "".join(f"{q.seq_id}," for q in queue)
        line += "|" + "".join(f"{i}," for i in s.preempted)
        s.preempted.clear()
        samples = [42 + q.seq_id + step for q in plan.seqs]
        outputs = s.postprocess(plan.seqs, samples, plan.use_varlen, plan.n_decode)
        line += f"|{outputs}"
        for q in plan.seqs:
            line += (f" {q.num_cached_tokens}:{q.num_scheduled_tokens}:{q.num_completion_tokens}"
                     f":{q.last_token}:{len(q.token_times)}:{int(q.status)}")
        yield line
        for q in s.finished:
            bm.deallocate(q)
        s.finished.clear()


def compare(policy, workloads, flag):
    inputs, expected = [], []
    for i, (cfg, steps) in enumerate(workloads):
        inputs.append(" ".join(map(str, (cfg[0], len(steps), *cfg[1:]))))
        for batch in steps:
            inputs.append(str(len(batch)) + "".join(f" {n} {token}" for n, token in batch))
        expected.extend((i, j, line) for j, line in enumerate(reference(cfg, steps, policy)))
    binary = Path(__file__).resolve().parents[1] / "build/asan/test_alternate"
    actual = subprocess.check_output([binary, flag], text=True, input="\n".join(inputs))
    for (i, j, line), native in zip(expected, actual.splitlines(), strict=True):
        if line != native:
            raise AssertionError(f"case={i} step={j}\nPython {line}\nC++    {native}")
    print(f"Python/C++ {policy}: {len(expected)} steps matched")


if __name__ == "__main__":
    compare("alternate", cases(), "--trace")
    compare("sarathi", sarathi_cases(), "--sarathi")
