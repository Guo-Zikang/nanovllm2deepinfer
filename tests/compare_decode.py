"""Run python -m tests.compare_decode after building tests/test_decode.cpp."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from tests.test_2_1 import Scheduler, Sequence


def ids(seqs):
    return "".join(f"{s.seq_id}," for s in seqs)


def reference(policy, stop):
    s = Scheduler(SimpleNamespace(
        max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=4096, eos=0,
        kvcache_block_size=256, num_kvcache_blocks=11, prefill_attempt_interval=1,
        prefill_watermark=1.0, scheduler_policy="alternate", mixed_token_budget=1024,
        preemption_policy=policy, stop_preempted_request=stop,
    ))
    for i, (length, output) in enumerate([(900, 300), (513, 100), (400, 100), (769, 200)]):
        seq = Sequence([7] * (length - output))
        seq.seq_id = i
        for _ in range(output - 1):
            seq.append_token(8)
        s.block_manager.allocate(seq, 0)
        seq.num_cached_tokens = length - 1
        seq.append_token(9)
        s._admit_running(seq)

    for limit in (2, 1, 8, 8):
        s.preempted.clear()
        batch = s._decode(limit)
        yield "|".join((
            ids(batch), "".join(f"{i}," for i in s.preempted),
            ids(s.running), ids(s.waiting), ids(s.finished),
            str(len(s.block_manager.free_block_ids)), str(s.recomputed_tokens),
        ))
        # 这里只对拍 Decode，模拟采样，不触发 Prefill 或 EOS。
        for seq in batch:
            seq.num_cached_tokens += 1
            seq.num_scheduled_tokens = 0
            seq.append_token(9)


if __name__ == "__main__":
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "build/asan/test_decode")
    actual = subprocess.check_output([binary.resolve(), "--trace"], text=True).splitlines()
    expected = [(policy, stop, step, row)
                for policy in ("tail", "longest")
                for stop in (False, True)
                for step, row in enumerate(reference(policy, stop))]
    for (policy, stop, step, row), result in zip(expected, actual, strict=True):
        if result != row:
            raise AssertionError((policy, stop, step, row, result))
    print(f"Python/C++ Decode: {len(expected)} steps matched")
