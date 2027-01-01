import gc
from time import perf_counter


class GCProbe:

    def __init__(self):
        self.events = []
        self.start_time = 0.0

    def _callback(self, phase, info):
        if phase == "start":
            self.start_time = perf_counter()

        elif phase == "stop":
            end_time = perf_counter()

            self.events.append((
                self.start_time,
                end_time,
                info["generation"],
                info["collected"],
                info["uncollectable"],
            ))

    def __enter__(self):
        self.events.clear()
        gc.callbacks.append(self._callback)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        gc.callbacks.remove(self._callback)

    def report(self, elapsed):
        print("\n===== PYTHON GC =====")
        print(f"GC enabled: {gc.isenabled()}")
        print(f"GC thresholds: {gc.get_threshold()}")

        total_time = 0.0

        for generation in range(3):
            events = [
                e for e in self.events
                if e[2] == generation
            ]

            durations = [
                end - start
                for start, end, *_ in events
            ]

            total = sum(durations)
            total_time += total

            collected = sum(e[3] for e in events)

            print(
                f"Gen {generation}: "
                f"count={len(events)} "
                f"total={total * 1000:.3f}ms "
                f"max={max(durations, default=0) * 1000:.3f}ms "
                f"collected={collected}"
            )

        ratio = total_time / elapsed if elapsed else 0.0

        print(f"GC total: {total_time * 1000:.3f}ms")
        print(f"GC ratio: {ratio:.3%}")

    @staticmethod
    def overlap(a, b, c, d):
        return max(0.0, min(b, d) - max(a, c))

    @staticmethod
    def phases(step):
        t0 = step.start_time
        t1 = t0 + step.cpu_schedule

        r0 = step.runner_start_time
        r1 = r0 + step.cpu_prepare
        r2 = r1 + step.cpu_launch
        r3 = r2 + step.cpu_sample_wait

        t3 = t0 + step.wall
        t2 = t3 - step.cpu_postprocess

        return {
            "schedule": (t0, t1),
            "before_runner": (t1, r0),
            "prepare": (r0, r1),
            "launch": (r1, r2),
            "sample_wait": (r2, r3),
            "after_runner": (r3, t2),
            "postprocess": (t2, t3),
        }

    def report_steps(self, steps):
        print("\n===== GC & STEPS =====")

        events = sorted(
            self.events,
            key=lambda e: e[1] - e[0],
            reverse=True,
        )

        for start, end, gen, collected, _ in events[:10]:
            duration = (end - start) * 1000

            print(
                f"\nGen {gen} "
                f"duration={duration:.3f}ms "
                f"collected={collected}"
            )

            matched = False

            for i, step in enumerate(steps):
                left = step.start_time
                right = left + step.wall

                if self.overlap(start, end, left, right) <= 0:
                    continue

                matched = True

                print(
                    f"  step={i} kind={step.kind} "
                    f"bs={step.batch_size} "
                    f"wall={step.wall * 1000:.3f}ms"
                )

                for name, (a, b) in self.phases(step).items():
                    dt = self.overlap(start, end, a, b)

                    if dt > 0:
                        print(f"    {name}: {dt * 1000:.3f}ms")

            if not matched:
                print("  Between steps / outside recorded steps")

    def report_tbt(self, requests, steps):
        print("\n===== TBT & GC =====")

        longest = None

        for req in requests:
            if req.finish_reason not in {"stop", "length"}:
                continue

            times = req.token_times

            for i in range(1, len(times)):
                start = times[i - 1]
                end = times[i]
                duration = end - start

                if longest is None or duration > longest[0]:
                    longest = (
                        duration, req.seq_id, i, start, end
                    )

        if longest is None:
            return

        duration, seq_id, i, start, end = longest

        print(f"Max TBT: {duration * 1000:.3f}ms")
        print(f"Sequence ID: {seq_id}")
        print(f"Token: {i} -> {i + 1}")

        gc_overlap = 0.0

        for a, b, gen, _, _ in self.events:
            dt = self.overlap(start, end, a, b)

            if dt > 0:
                gc_overlap += dt
                print(f"  Gen {gen} overlap={dt * 1000:.3f}ms")

        print(f"Total GC overlap: {gc_overlap * 1000:.3f}ms")
        
        for j, step in enumerate(steps):
            a = step.start_time
            b = a + step.wall

            dt = self.overlap(start, end, a, b)

            if dt > 0:
                print(
                    f"  step={j} "
                    f"kind={step.kind} "
                    f"bs={step.batch_size} "
                    f"wall={step.wall * 1000:.3f}ms "
                    f"overlap={dt * 1000:.3f}ms"
                )