"""CPU-only checks for _C.Scheduler. Run python -m tests.compare_varlen."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import struct
import unittest

import _C
from tests.test_2_1 import SamplingParams


def unpack(s, capacity=200000):
    buf = bytearray(capacity)
    n, bs, width, size, mq, mk, history = s.prepare_varlen(buf)
    offset = 0
    def read(fmt, count):
        nonlocal offset
        spec = struct.Struct(f"={count}{fmt}")
        values = spec.unpack_from(buf, offset)
        offset += spec.size
        return values
    result = (read('q', n), read('q', n), read('i', n), read('i', bs+1),
              read('i', bs+1), read('f', bs), read('i', bs*width), mq, mk, history)
    assert offset == size
    return result


class TestNative(unittest.TestCase):
    def test_mixed(self):
        s = _C.Scheduler(16, 256, 4096)
        s.add([1] * 256, SamplingParams(temperature=.5), 0.)
        self.assertEqual(s.schedule()[:2], (1, 0))
        self.assertFalse(unpack(s)[-1])
        s.postprocess([91], 0, 1.)
        s.add([2] * 513, SamplingParams(temperature=.75), 1.)
        self.assertEqual(s.schedule('sarathi', mixed_budget=513)[:2], (2, 1))
        with self.assertRaises(ValueError):
            s.prepare_varlen(bytearray(10))
        data = unpack(s)
        self.assertEqual(data[0], (91,) + (2,) * 512)
        self.assertEqual(data[1], (256,) + tuple(range(512)))
        self.assertEqual(data[2], (256,) + tuple(range(512, 1024)))
        self.assertEqual(data[3:], ((0, 1, 513), (0, 257, 769), (.5, .75),
                                    (0, 1, -1, 2, 3, 4), 512, 512, True))
        self.assertEqual(s.postprocess([92, 42], 0, 2.), 1)
        self.assertEqual(s.schedule('sarathi')[:2], (2, 1))
        self.assertEqual(unpack(s)[:5], ((92, 2), (257, 512), (257, 1024),
                                         (0, 1, 2), (0, 258, 771)))
        self.assertEqual(s.postprocess([93, 94], 0, 3.), 2)
        self.assertEqual(s.schedule('sarathi')[:2], (2, 2))
        with self.assertRaises(ValueError):
            s.prepare_varlen(bytearray(100))

    def test_concurrent_requests(self):
        s = _C.Scheduler(1024, 256, 4096)
        barrier = Barrier(4)
        def produce(i):
            barrier.wait()
            ids = []
            for _ in range(100):
                req = s.add([i + 1], SamplingParams(max_tokens=1), 0.)
                ids.append(req)
                if i % 2:
                    s.abort(req)
            return ids
        def consume():
            barrier.wait()
            out = []
            for _ in range(100):
                n, _, _, _ = s.schedule(max_seqs=16)
                if n:
                    unpack(s)
                    s.postprocess([42] * n, 0, 1.)
                out.extend(s.take_finished())
            return out
        with ThreadPoolExecutor(max_workers=4) as pool:
            workers = [pool.submit(produce, i) for i in range(3)]
            results = pool.submit(consume).result()
            ids = [x for w in workers for x in w.result()]
        results.extend(consume_remaining(s))
        self.assertEqual(len(set(ids)), 300)
        self.assertEqual(sorted(q.seq_id for q in results), sorted(ids))

    def test_one_inflight(self):
        s = _C.Scheduler(16, 256, 4096)
        req = s.add([1, 2], SamplingParams(), 0.)
        s.schedule()
        with ThreadPoolExecutor(max_workers=2) as pool:
            with self.assertRaises(RuntimeError):
                pool.submit(s.schedule).result()
            pool.submit(s.abort, req).result()
            with self.assertRaises(RuntimeError):
                pool.submit(s.remove_finished).result()
        self.assertEqual(s.postprocess([5], 0, 1.), 0)
        s.remove_finished()
        self.assertEqual(s.take_finished()[0].token_ids, [1, 2])


def consume_remaining(s):
    n, _, _, _ = s.schedule()
    if n:
        s.postprocess([42] * n, 0, 2.)
    s.remove_finished()
    return s.take_finished()


if __name__ == '__main__':
    unittest.main()
