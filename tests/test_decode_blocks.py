"""CPU checks for decode capacity, retries and fork/COW boundaries."""
import runpy
import unittest
from pathlib import Path

_cpu = runpy.run_path(str(Path(__file__).with_name("test_2_2_1.py")))
Sequence = _cpu["Sequence"]


class TestDecodeBlocks(unittest.TestCase):
    def setUp(self):
        self.s = _cpu["make_scheduler"](512)
        self.bm = self.s.block_manager

    def test_full_cache_retry_and_idempotence(self):
        bm = type(self.bm)(2, 256)
        seq = Sequence([1] * 255)
        bm.allocate(seq, 0)
        other = Sequence([2])
        bm.allocate(other, 0)
        seq.append_token(3)
        self.assertTrue(bm.try_append(seq))  # 256 fits, even with no free blocks
        old = seq.block_table.copy()
        seq.append_token(4)
        self.assertFalse(bm.try_append(seq))
        self.assertEqual(seq.block_table, old)
        bm.deallocate(other)
        self.assertTrue(bm.try_append(seq))
        self.assertTrue(bm.try_append(seq))
        self.assertEqual(len(set(seq.block_table)), 2)
        bm.deallocate(seq)
        self.assertEqual(len(bm.free_block_ids), 2)

    def test_inflight_token_crosses_boundary(self):
        seq = Sequence([1] * 256)
        self.bm.allocate(seq, 0)
        seq.total_inflight_tokens = 1
        self.assertTrue(self.bm.try_append(seq))
        self.assertEqual(len(seq.block_table), 2)

    def test_fork_reuses_cow_destination(self):
        for length in (256, 257):
            with self.subTest(length=length):
                s = _cpu["make_scheduler"](512)
                parent = Sequence([1] * length)
                s.add(parent)
                plan = s.schedule_plan()
                s.postprocess(plan.seqs, [2], True)
                child = s.fork(parent)
                s._admit_prompted()
                self.assertNotEqual(parent.block_table[-1], child.block_table[-1])
                self.assertEqual(len(s.clone_pairs), int(length == 256))
                table = child.block_table.copy()
                self.assertTrue(s.block_manager.try_append(child))
                self.assertEqual(child.block_table, table)
