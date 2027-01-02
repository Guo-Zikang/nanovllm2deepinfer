"""CPU parity check for the native extension. Run python -m tests.compare_packed_decode."""
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import _C
from tests.test_metadata_overlap import ModelRunner
from tests.test_2_1 import SamplingParams, Scheduler, Sequence

with patch.dict(sys.modules, torch=MagicMock()):
    Packed = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "nanovllm/engine/input_buffer.py"))["PackedDecodeBuffer"]


def buffer(rows, width):
    b = Packed.__new__(Packed)
    b.max_seqs, b.max_blocks = rows, width
    b.capacity = rows * (28 + 4 * width)
    b.buffer = SimpleNamespace(np=np.full(b.capacity, 123, dtype=np.uint8))
    b.upload = lambda: (b.input_ids, b.positions, b.slot_mapping, b.context_lens,
                        b.temperatures, b.block_tables)
    return b


def fixture(lengths):
    native = _C.Scheduler(4096, 256, 4096)
    ref = Scheduler(SimpleNamespace(
        max_num_seqs=512, max_num_batched_tokens=16384, max_model_len=4096, eos=0,
        kvcache_block_size=256, num_kvcache_blocks=4096, prefill_attempt_interval=1,
        prefill_watermark=1., scheduler_policy="alternate", mixed_token_budget=1024,
    ))
    ref.block_manager.compute_hash = lambda ids, prefix=-1: hash((prefix, tuple(ids)))
    for i, n in enumerate(lengths):
        p = SamplingParams(temperature=0.5 + i / 1024)
        ids = [i + 1] * n
        native.add(ids, p, 0.)
        ref.add(Sequence(ids, p))
    tokens = list(range(100, 100 + len(lengths)))
    assert native.schedule()[:2] == (len(lengths), 0)
    pre = ref.schedule_plan()
    native.postprocess(tokens, 0, 1.)
    ref.postprocess(pre.seqs, tokens, True)
    assert native.schedule()[:2] == (len(lengths), len(lengths))
    return native, ref.schedule_plan().seqs


def runner_for(buf, graph):
    r = ModelRunner.__new__(ModelRunner)
    r.block_size, r.packed_decode_buf = 256, buf
    r.graph_direct_input, r.graph_bs = bool(graph), [graph]
    return r


class TestPacked(unittest.TestCase):
    def test_bytes(self):
        for lengths in ([1], [255, 256, 257, 511, 512, 2048, 2049], [16] * 512):
            native, seqs = fixture(lengths)
            for graph in (0, len(lengths), 8 if len(lengths) < 8 else 512):
                with self.subTest(bs=len(lengths), graph=graph):
                    b, ref = buffer(512, 16), buffer(512, 16)
                    r = runner_for(ref, graph)
                    with patch.dict(ModelRunner.prepare_packed_decode.__globals__,
                                    set_context=lambda *a, **k: None):
                        r.prepare_packed_decode(seqs)
                    ptr = b.buffer.np.ctypes.data
                    b.prepare_native(native, graph)
                    self.assertEqual(b.buffer.np.ctypes.data, ptr)
                    self.assertEqual(b.nbytes, ref.nbytes)
                    np.testing.assert_array_equal(b.buffer.np, ref.buffer.np)

    def test_invalid(self):
        s, _ = fixture([256, 1])
        raw = np.zeros(1024, dtype=np.uint8)
        for bad in (raw[:5], raw[::2], raw.view(np.int32), raw.reshape(2, -1)):
            with self.assertRaises(ValueError):
                s.prepare_decode(bad, 0, 16)
        with self.assertRaises((ValueError, BufferError)):
            s.prepare_decode(bytes(raw), 0, 16)
        for rows, width in ((1, 16), (0, 1), (-1, 16)):
            with self.assertRaises(ValueError):
                s.prepare_decode(raw, rows, width)
        self.assertFalse(raw.any())
        with self.assertRaises(RuntimeError):
            s.schedule()
        s.postprocess([3, 4], 0, 2.)
        with self.assertRaises(RuntimeError):
            s.prepare_decode(raw, 0, 16)
        s.add([5], SamplingParams(), 3.)
        self.assertEqual(s.schedule("sarathi")[:2], (3, 2))
        with self.assertRaises(ValueError):
            s.prepare_decode(raw, 0, 16)


if __name__ == "__main__":
    unittest.main()
