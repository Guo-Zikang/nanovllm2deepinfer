import argparse
import json
from random import Random

def generate(seed, rate, profile="wave", seconds=60):
    if rate <= 0 or seconds <= 0:
        raise ValueError("rate and duration must be positive")
    times, marks = Random(seed), Random(seed + 1000003)
    # 结束时刻占比，速率倍率，长文概率
    phases = {
        "recovery": [(.5, 1.75, .15), (1, .25, .15)],
        "steady": [(1, 1, .15)],
        "wave": [(.25, .4, .15), (.50, 1, .15),
                 (.75, 2, .15), (1, .6, .15)],
        "shift": [(.5, 1, .05), (1, 1, .25)],
        "burst": [(1, 1, .15)],
    }[profile]
    start = rid = 0
    for phase, (end_frac, factor, p_long) in enumerate(phases):
        end = end_frac * seconds
        t = start
        # burst 为复合泊松：80% 单发，20% 同时到达 6 条，平均每批 2 条
        intensity = rate * factor / (2 if profile == "burst" else 1)
        while True:
            t += times.expovariate(intensity)
            if t >= end:
                break
            n = 6 if profile == "burst" and times.random() < .2 else 1
            for _ in range(n):
                u = marks.random()
                if u < p_long:
                    label, x, y = "document", (2048, 3584), (32, 256)
                elif u < p_long + .20:
                    label, x, y = "generation", (64, 512), (512, 1024)
                else:
                    label, x, y = "chat", (32, 256), (32, 256)
                yield dict(rid=rid, arrival_s=t, phase=phase, group=label,
                           prompt_len=marks.randint(*x), output_len=marks.randint(*y),
                           content_seed=marks.getrandbits(63))
                rid += 1
        start = end

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--profile", choices=["steady", "wave", "shift", "burst", "recovery"], default="wave")
    p.add_argument("--seconds", type=float, default=60)
    for row in generate(**vars(p.parse_args())):
        print(json.dumps(row, separators=(",", ":")))
