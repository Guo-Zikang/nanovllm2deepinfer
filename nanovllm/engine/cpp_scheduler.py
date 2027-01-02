"""Single-GPU bridge. Keep ownership of active requests and KV tables in C++."""
from time import perf_counter

from nanovllm.engine.sequence import FINISH_REASONS, SequenceStatus
from nanovllm.engine.stats import RequestRecord, StepRecord


class CppScheduler:
    def __init__(self, cfg):
        import _C

        self.native = _C.Scheduler(
            cfg.num_kvcache_blocks, cfg.kvcache_block_size, cfg.max_model_len,
            cfg.preemption_policy, cfg.stop_preempted_request,
        )
        self.eos = cfg.eos
        self.scheduler_policy = cfg.scheduler_policy
        self.mixed_token_budget = cfg.mixed_token_budget
        self.prefill_attempt_interval = cfg.prefill_attempt_interval
        self.prefill_watermark = cfg.prefill_watermark
        self.preemption_policy = cfg.preemption_policy
        self.stop_preempted_request = cfg.stop_preempted_request
        self.schedule_args = (
            cfg.scheduler_policy, cfg.max_num_seqs, cfg.max_num_batched_tokens,
            cfg.mixed_token_budget, cfg.prefill_attempt_interval, cfg.prefill_watermark,
        )

    def abort(self, seq_ids):
        for seq_id in seq_ids:
            self.native.abort(seq_id)

    def is_finished(self):
        return self.native.is_finished()

    def step(self, engine):
        t0 = perf_counter()
        native = self.native
        bs, nd, copies, victims, ids, tokens, recomputed = native.schedule_report(*self.schedule_args)
        engine.total_recomputed_tokens += recomputed
        t1 = perf_counter()
        if copies:
            engine.model_runner.call("clone_blocks", copies)
        if bs:
            kind = "decode" if nd == bs else ("mixed" if nd else "prefill")
            sampled = engine.model_runner.call("run_native", native, bs, nd != bs)
            t2 = perf_counter()
            count, done, usage, waiting, running = native.postprocess_report(sampled, self.eos, t2)
            t3 = perf_counter()
            record = StepRecord(
                start_time=t0, kind=kind, is_prefill=kind == "prefill",
                batch_size=bs, num_tokens=tokens, decode_tokens=nd,
                prefill_tokens=tokens - nd, output_tokens=count,
                recomputed_tokens=recomputed, preempted=victims,
                wall=t3-t0, cpu_schedule=t1-t0, cpu_postprocess=t3-t2,
                seq_ids=ids, decode_seq_ids=ids[:nd], prefill_seq_ids=ids[nd:],
                finished=done, kv_usage=usage, waiting_size=waiting, running_size=running,
                token_budget=self.mixed_token_budget if kind == "mixed" else 0,
                **engine.model_runner.last_timing,
            )
            engine.step_records.append(record)
            if engine.trace is not None:
                engine.trace(record)

        outputs = []
        # Release KV only after model execution, outside measured step time.
        for seq in native.take_finished():
            reason = FINISH_REASONS[SequenceStatus[seq.status.name]]
            engine.request_records.append(RequestRecord(
                seq_id=seq.seq_id, num_prompt_tokens=seq.num_prompt_tokens,
                num_completion_tokens=seq.num_completion_tokens,
                arrival_time=seq.arrival_time, token_times=seq.token_times,
                num_preemptions=seq.num_preemptions, finish_reason=reason,
            ))
            outputs.append((seq.seq_id, seq.token_ids[seq.num_prompt_tokens:], reason))
        return outputs, -tokens if nd == bs else tokens
