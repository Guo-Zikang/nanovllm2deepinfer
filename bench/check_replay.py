"""Validate a paired --suite directory and summarize per-trace SLO failures."""
import json
import sys
from pathlib import Path

from bench.replay import load_trace, score


def check(root):
    traces = sorted(root.glob("*.jsonl"))
    if not traces:
        raise ValueError("No input traces")
    print("trace policy n complete goodput ttft_only tbt_only both incomplete doc_ttft99 chat_gap99")
    for path in traces:
        duration = None
        study = (root/f"{path.stem}-dynamic").exists()
        labels = ("2048", "1024", "dynamic") if study else ("alternate", "sarathi")
        if (root/f"{path.stem}-predict").exists():
            labels = ("2048", "dynamic", "predict")
        if (root/f"{path.stem}-deadline").exists():
            labels += ("deadline",)
        if (root/f"{path.stem}-strict").exists():
            study = True
            labels = ("strict", "deadline")
        for policy in labels:
            base = root/f"{path.stem}-{policy}"
            r = json.loads((base/"report.json").read_text())
            if duration is None:
                duration = r["duration"]
            assert duration == r["duration"] and r["policy"] == ("sarathi" if study else policy)
            if study:
                assert bool(r.get("latency_profile")) == (policy in ("predict", "deadline", "strict"))
                assert bool(r.get("deadline_aware")) == (policy in ("deadline", "strict"))
                assert r["dynamic_budget"] == (policy == "dynamic")
                assert r["budget"] == (1024 if policy == "1024" else 2048)
                mixed = [json.loads(x) for x in (base/"mixed.jsonl").read_text().splitlines()]
                assert len(mixed) == r["steps"]["mixed"]["num_steps"]
                for m in mixed:
                    if policy == "strict":
                        assert not r["allow_urgent"] and m["decision"]["reason"] != "urgent"
                    assert 0 < m["decode"] + m["prefill"] <= m["budget"] <= r["budget"]
                    assert policy in ("dynamic", "predict", "deadline", "strict") or m["budget"] == r["budget"]
            plan, digest = load_trace(path, duration)
            assert digest == r["sha256"]
            actual = [json.loads(line) for line in (base/"requests.jsonl").read_text().splitlines()]
            by_id = {x["rid"]: x for x in actual}
            assert len(by_id) == len(actual) == len(plan) == r["n"]
            fail = [0]*4
            for spec in plan:
                row = by_id[spec["rid"]]
                times = row["token_s"]
                assert times == sorted(times)
                if times:
                    assert spec["arrival_s"] <= row["enqueue_s"]+1e-8
                    assert row["enqueue_s"] <= row["first_schedule_s"] <= times[0]
                expected = score(spec, times, row["reason"], 3*duration)
                assert all(row[k] == v for k, v in expected.items())
                if not row["complete"]:
                    fail[3] += 1
                elif not row["ok"]:
                    fail[int(row["ttft_ms"] > 500)+2*int(row["tbt99_ms"] > 30)-1] += 1
            assert len(plan)-sum(fail) == r["ok"] and r["goodput"] == r["ok"]/duration
            assert r["completed"] == len(plan)-fail[3]
            print(path.stem, policy, len(plan), r["completed"], r["goodput"], *fail,
                  round(r["group"]["document"]["ttft"]["p99"], 1),
                  round(r["group"]["chat"]["pooled_tbt"]["p99"], 1))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
