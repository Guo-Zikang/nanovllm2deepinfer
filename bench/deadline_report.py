"""After check_replay, compare paired outcomes and inspect the decision log."""
import json
import sys
from collections import Counter
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def report(root):
    for trace in sorted(root.glob("*.jsonl")):
        rows = {}
        ref = "strict" if (root/f"{trace.stem}-strict").exists() else "predict"
        for label in (ref, "deadline"):
            base = root / f"{trace.stem}-{label}"
            rows[label] = {r["rid"]: r for r in lines(base / "requests.jsonl")}
        a, b = rows[ref], rows["deadline"]
        assert a.keys() == b.keys()
        print(trace.stem)
        for metric in ("ttft_ms", "tbt99_ms", "ok"):
            def passed(r):
                if metric == "ok":
                    return r["ok"]
                return r["complete"] and r[metric] <= (500 if metric == "ttft_ms" else 30)
            changes = Counter((passed(a[i]), passed(b[i])) for i in a)
            print(metric, "gained", changes[False, True], "lost", changes[True, False])
        mixed = lines(root / f"{trace.stem}-deadline" / "mixed.jsonl")
        counts = Counter()
        last = -32
        for i, step in enumerate(mixed):
            info = step["decision"]
            if not info:
                counts["no_decision"] += 1
                continue
            reason = info["reason"]
            counts[reason] += 1
            if reason == "urgent" and step["decode"] + step["prefill"] > 1024:
                assert i-last >= 32
                last = i
                counts["urgent_large"] += 1
                if step["wall_ms"] > info["decode_left_ms"]:
                    counts["urgent_over_margin"] += 1
        print(dict(counts))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
