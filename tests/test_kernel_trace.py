import unittest

from bench.kernel_trace import summarize


def event(cat, ts, dur, name="forward", pid=0):
    return dict(ph="X", cat=cat, name=name, ts=ts, dur=dur, pid=pid, tid=7)


class KernelTraceTest(unittest.TestCase):
    ranges = [event("user_annotation", 0, 100), event("gpu_user_annotation", 10, 100)]

    def test_clipping_union_and_launch_counts(self):
        row = summarize(self.ranges + [
            event("kernel", 90, 30), event("kernel", 0, 30),
            event("kernel", 20, 30), event("kernel", 21, 2),
            event("kernel", 50, 40, pid=1), event("kernel", 110, 5),
            event("gpu_memcpy", 50, 40),
            event("cuda_runtime", 2, 1, "cudaGraphLaunch"),
            event("cuda_runtime", 3, 1, "cudaLaunchKernelExC"),
            event("cuda_runtime", 100, 1, "cudaLaunchKernel"),
        ], "forward")
        self.assertEqual(row, dict(span_ms=.1, kernel_ms=.06, gap_ms=.04,
                                   coverage_pct=60, kernels=4, graph_launch=1, kernel_launch=1))

    def test_incomplete_trace(self):
        for events in ([], self.ranges, self.ranges * 2):
            with self.assertRaises(ValueError):
                summarize(events, "forward")
