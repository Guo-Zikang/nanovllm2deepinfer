"""Packed decode layout tests. CPU storage stands in for the two CUDA endpoints."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

spec = importlib.util.spec_from_file_location(
    "packed_buffer", Path(__file__).resolve().parents[1] / "nanovllm/engine/input_buffer.py"
)
buffers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(buffers)


class TestGraphDirectInput(unittest.TestCase):
    def setUp(self):
        # Keep the real dtype views and copy_ implementation.
        empty = torch.empty
        with patch.object(torch, "empty", lambda shape, dtype, **kw: empty(shape, dtype=dtype, device="cpu")):
            self.buf = buffers.PackedDecodeBuffer(512, 16)

    def test_replay_layout(self):
        buf = self.buf
        captures = {}
        for bucket in (512, 256, 1):
            views = buf.prepare_capture(bucket)
            self.assertTrue((views[2] == -1).all())
            self.assertTrue((views[3] == 0).all())
            captures[bucket] = views

        for bs, bucket in [(512, 512), (510, 512), (250, 256), (1, 1), (497, 512)]:
            buf.buffer.np.fill(255)
            buf.prepare_graph(bs, bucket)
            buf.input_ids[:bs] = 77
            buf.positions[:bs] = 256
            buf.slot_mapping[:bs] = 512
            buf.context_lens[:bs] = 257
            buf.temperatures[:bs] = 0.5
            buf.block_tables[:bs, :2] = [1, 2]
            with patch.object(buf.buffer, "upload", wraps=buf.buffer.upload) as copy:
                active = buf.upload()
                copy.assert_called_once_with(bucket * 92)
            for old, new in zip(captures[bucket], active):
                self.assertEqual(old.data_ptr(), new.data_ptr())
                self.assertEqual(old.shape, new.shape)
                self.assertEqual(old.stride(), new.stride())
            ids, pos, slots, lens, temp, tables = captures[bucket]
            for field, value, pad in zip(
                (ids, pos, slots, lens, temp), (77, 256, 512, 257, .5), (0, 0, -1, 0, 1)
            ):
                self.assertTrue((field[:bs] == value).all())
                self.assertTrue((field[bs:] == pad).all())
            self.assertEqual(tables.stride(), (16, 1))
            self.assertTrue((tables[:bs, 0] == 1).all())
            self.assertTrue((tables[:bs, 1] == 2).all())
            self.assertTrue((tables[:, 2:] == 0).all())
            self.assertTrue((tables[bs:] == 0).all())

    def test_compact_layout_after_graph(self):
        self.buf.prepare_graph(510, 512)
        self.buf.prepare(3, 2)
        self.assertEqual(self.buf.nbytes, 108)
        self.assertEqual(self.buf.upload()[-1].stride(), (2, 1))
