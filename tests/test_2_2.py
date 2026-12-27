"""CPU scheduler tests using the isolated imports from the lifecycle suite."""
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

_cpu = runpy.run_path(str(Path(__file__).with_name("test_2_1.py")))
Scheduler = _cpu["Scheduler"]
Sequence = _cpu["Sequence"]


class TestPrefillPolicy(unittest.TestCase):
    def setUp(self):
        self.s = Scheduler(SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=4096,
            eos=0, kvcache_block_size=256, num_kvcache_blocks=40,
            prefill_attempt_interval=70, prefill_watermark=0.9,
            scheduler_policy="alternate", mixed_token_budget=1024,
        ))
        self.s.block_manager.compute_hash = lambda ids, prefix=-1: hash((tuple(ids), prefix))

    def add(self, n, token):
        seq = Sequence([token] * n)
        self.s.add(seq)
        return seq

    def test_interval_and_reset(self):
        a = self.add(10, 2)
        self.s.decode_step = 12
        self.assertEqual(self.s.schedule(), ([a], True))
        self.assertEqual(self.s.decode_step, 0)
        self.s.postprocess([a], [1], True)
        b = self.add(10, 3)
        self.s.decode_step = 69
        self.assertEqual(self.s.schedule(), ([a], False))
        self.s.postprocess([a], [1], False)
        self.assertEqual(self.s.decode_step, 70)
        self.assertEqual(self.s.schedule(), ([b], True))
        self.assertEqual(self.s.decode_step, 0)

    def test_watermark(self):
        a = self.add(513, 2)
        self.s.schedule()
        self.s.postprocess([a], [1], True)
        self.add(10, 3)
        self.s.prefill_watermark = 0.05
        self.assertEqual(self.s.schedule(), ([a], False))

    def test_later_falls_back_to_decode(self):
        self.s.max_num_batched_tokens = 3071
        a = self.add(3071, 2)
        b = self.add(3071, 3)
        c = self.add(3071, 4)
        for q in (a, b, c):
            self.assertEqual(self.s.schedule(), ([q], True))
            self.s.postprocess([q], [1], True)
        d = self.add(1536, 5)
        self.assertTrue(self.s._want_prefill())
        self.assertEqual(self.s.schedule(), ([a, b, c], False))
        self.assertIs(self.s.waiting[0], d)

    def test_chunk_last_and_resume(self):
        a, b, c = [self.add(n, i) for i, n in enumerate((1000, 2000, 3000), 2)]
        seqs, prefill = self.s.schedule()
        self.assertTrue(prefill)
        self.assertEqual(seqs, [a, b, c])
        self.assertEqual([q.num_scheduled_tokens for q in seqs], [1000, 2000, 1096])
        blocks = c.block_table.copy()
        self.assertEqual(len(blocks), 12)
        self.s.postprocess(seqs, [1, 1, 1], True)
        self.assertEqual(list(self.s.running), [a, b])
        self.assertEqual(list(self.s.waiting), [c])
        self.assertEqual((c.num_cached_tokens, c.num_scheduled_tokens, c.num_completion_tokens),
                         (1096, 0, 0))
        self.assertEqual(self.s.schedule(), ([c], True))
        self.assertEqual(c.num_scheduled_tokens, 1904)
        self.assertEqual(c.block_table, blocks)
        self.s.postprocess([c], [1], True)
        self.assertEqual(c.num_completion_tokens, 1)

    def test_resume_chunk_with_no_free_blocks(self):
        case = _cpu["TestLifecycle"]()
        case.setUp()
        s = case.s
        s.max_num_batched_tokens = 512
        s.prefill_watermark = 0.9
        s.prefill_attempt_interval = 70
        a = case.add(256)
        b = case.add(700, token=6)
        case.engine.step()
        self.assertEqual(b.num_cached_tokens, 256)
        self.assertFalse(case.b.free_block_ids)
        blocks = b.block_table.copy()
        self.assertFalse(s._want_prefill())
        case.engine.step()
        self.assertEqual(b.num_cached_tokens, 700)
        self.assertEqual(b.block_table, blocks)
        self.assertEqual(case.engine.step_records[-1].num_tokens, 444)
        self.assertCountEqual(case.drain(), [
            (a.seq_id, [1, 1], "length"),
            (b.seq_id, [1, 1], "length"),
        ])
