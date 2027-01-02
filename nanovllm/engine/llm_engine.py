import os
import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.cpp_scheduler import CppScheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.stats import StepRecord, RequestRecord


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        self.metadata_mode = os.getenv(
            "METADATA_MODE",
            "direct",
        )

        if self.metadata_mode not in (
            "direct",
            "new",
            "pool",
            "double_pool",
        ):
            raise ValueError(
                f"Unknown metadata mode: {self.metadata_mode}"
            )

        if (
            self.metadata_mode != "direct"
            and not self.model_runner.use_packed_decode
        ):
            raise ValueError(
                "Metadata mode requires PACKED_DECODE=1 "
                "and tensor_parallel_size=1"
            )

        self.metadata_overlap = (
            self.metadata_mode == "double_pool"
            and os.getenv("METADATA_OVERLAP", "0") == "1"
        )
        self.reset_scheduler(config)
        print(f"Metadata mode: {self.metadata_mode}")
        print(f"Metadata overlap: {self.metadata_overlap}")

        atexit.register(self.exit)
        self.step_records = []
        self.request_records = []
        self.trace = None
        self.total_recomputed_tokens = 0

    def reset_scheduler(self, config: Config):
        """Replace the scheduler and rebind its metadata release callback together."""
        self.scheduler_backend = getattr(config, "scheduler_backend", "python")
        if self.scheduler_backend == "cpp":
            self.scheduler = CppScheduler(config)
            self.pre_sync_callback = None
            return
        self.scheduler = Scheduler(
            config,
            metadata_mode=self.metadata_mode,
        )

        self.pre_sync_callback = (
            self.scheduler.release_metadata if self.metadata_overlap else None
        )

    def exit(self):
        if self.metadata_mode == "double_pool":
            self.scheduler.flush_metadata()

        self.model_runner.call("exit")
        del self.model_runner

        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,
                    *, arrival_time: float | None = None) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if isinstance(self.scheduler, CppScheduler):
            arrival = perf_counter() if arrival_time is None else arrival_time
            return self.scheduler.native.add(prompt, sampling_params, arrival)
        seq = Sequence(prompt, sampling_params)
        if arrival_time is not None:
            seq.arrival_time = arrival_time
        self.scheduler.add(seq)
        return seq.seq_id

    def step(self):
        if isinstance(self.scheduler, CppScheduler):
            return self.scheduler.step(self)
        mode = getattr(self, "metadata_mode", "direct")

        if mode != "double_pool":
            return self._step()

        try:
            result = self._step()

            if self.scheduler.is_finished():
                self.scheduler.flush_metadata()

            return result

        except BaseException:
            self.scheduler.flush_metadata()
            raise

    def _step(self):
        t0 = perf_counter()

        # 1. 获取完整调度计划
        plan = self.scheduler.schedule_plan()

        seqs = plan.seqs
        use_varlen = plan.use_varlen

        metadata = None

        mode = getattr(self, "metadata_mode", "direct")

        if (
            seqs
            and not use_varlen
            and mode != "direct"
        ):
            metadata = self.scheduler.build_metadata(
                plan,
                use_pool=mode in ("pool", "double_pool"),
            )

        # 取走已经结束的请求
        finished = self.scheduler.finished
        self.scheduler.finished = []

        preempted = self.scheduler.preempted
        self.scheduler.preempted = []

        # 取走本步的重计算 Token 数量
        recomputed_tokens = self.scheduler.recomputed_tokens
        self.scheduler.recomputed_tokens = 0
        self.total_recomputed_tokens += recomputed_tokens

        # 保留旧接口的返回约定
        num_tokens = (
            -plan.num_tokens
            if plan.kind == "decode"
            else plan.num_tokens
        )

        t1 = perf_counter()

        # 取走本步 COW 复制任务
        clone_pairs = self.scheduler.clone_pairs
        self.scheduler.clone_pairs = []

        try:
            # 在模型前向之前完成 KV Block 复制
            if clone_pairs:
                self.model_runner.call(
                    "clone_blocks",
                    clone_pairs,
                )

            # 2. 执行模型
            if seqs:
                if mode == "double_pool":
                    # Prefill/Mixed 也可能需要归还上一轮 Decode 的池。
                    token_ids = self.model_runner.call(
                        "run", seqs, use_varlen, metadata, self.pre_sync_callback
                    )
                elif metadata is None:
                    token_ids = self.model_runner.call(
                        "run",
                        seqs,
                        use_varlen,
                    )
                else:
                    token_ids = self.model_runner.call(
                        "run",
                        seqs,
                        use_varlen,
                        metadata,
                    )

                t2 = perf_counter()

        finally:
            if mode == "pool" and metadata is not None:
                self.scheduler.release_metadata()

        if mode == "double_pool":
            # 空调度步没有调用 run，仍需清理上一轮。
            if not seqs or self.pre_sync_callback is None:
                self.scheduler.release_metadata()

            # 当前轮使用了 Metadata，登记并切换对象池
            if metadata is not None:
                self.scheduler.defer_metadata()

        metadata = None

        if seqs:
            # 3. 后处理
            output_tokens = self.scheduler.postprocess(
                seqs,
                token_ids,
                use_varlen,
                n_decode=plan.n_decode,
            )

            t3 = perf_counter()

            # 4. 采集调度器状态
            block_manager = self.scheduler.block_manager

            kv_usage = (
                1
                - len(block_manager.free_block_ids)
                / len(block_manager.blocks)
            )

            # 5. 记录本步性能信息
            record = StepRecord(
                start_time=t0,

                is_prefill=plan.kind == "prefill",
                kind=plan.kind,

                batch_size=len(seqs),
                num_tokens=plan.num_tokens,

                prefill_tokens=plan.prefill_tokens,
                decode_tokens=plan.decode_tokens,
                output_tokens=output_tokens,
                recomputed_tokens=recomputed_tokens,

                wall=t3 - t0,
                cpu_schedule=t1 - t0,
                cpu_postprocess=t3 - t2,

                seq_ids=[seq.seq_id for seq in seqs],

                prefill_seq_ids=[
                    seq.seq_id
                    for seq in seqs[plan.n_decode:]
                ],

                decode_seq_ids=[
                    seq.seq_id
                    for seq in seqs[:plan.n_decode]
                ],

                finished=[
                    seq.seq_id
                    for seq in seqs
                    if seq.is_finished
                ],

                preempted=preempted,

                kv_usage=kv_usage,
                waiting_size=len(self.scheduler.waiting),
                running_size=len(self.scheduler.running),

                **self.model_runner.last_timing,
            )

            if plan.kind == "mixed":
                record.token_budget = self.scheduler.step_budget
                record.predicted_ms = self.scheduler.predicted_ms
                record.deadline_decision = self.scheduler.decision
                if record.deadline_decision:
                    self.scheduler.deadline.committed(record.deadline_decision, record.num_tokens)
                if self.scheduler.controller and record.used_cuda_graph:
                    self.scheduler.controller.observe(record.num_tokens, record.wall)
            self.step_records.append(record)

            if self.trace is not None:
                self.trace(record)

        # 6. 统一释放 KV Cache，归档请求
        outputs = []

        for seq in finished:
            self.scheduler.block_manager.deallocate(seq)

            self.request_records.append(
                RequestRecord(
                    seq_id=seq.seq_id,
                    num_prompt_tokens=seq.num_prompt_tokens,
                    num_completion_tokens=seq.num_completion_tokens,
                    arrival_time=seq.arrival_time,
                    token_times=seq.token_times.copy(),
                    num_preemptions=seq.num_preemptions,
                    finish_reason=seq.finish_reason,
                )
            )

            outputs.append((
                seq.seq_id,
                seq.completion_token_ids,
                seq.finish_reason,
            ))

        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        if len(sampling_params) != len(prompts):
            raise ValueError(
                "sampling_params and prompts must have the same length"
            )

        num_outputs = sum(
            sp.n for sp in sampling_params
        )

        pbar = tqdm(
            total=num_outputs,
            desc="Generating",
            dynamic_ncols=True,
            disable=not use_tqdm,
        )

        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        throughputs = {
            "prefill": 0.0,
            "decode": 0.0,
            "mixed": 0.0,
        }

        while not self.is_finished():
            output, num_tokens = self.step()

            if num_tokens != 0:
                record = self.step_records[-1]

                if record.wall > 0:
                    throughputs[record.kind] = (
                        record.num_tokens / record.wall
                    )

                pbar.set_postfix({
                    "Prefill": f"{int(throughputs['prefill'])}tok/s",
                    "Decode": f"{int(throughputs['decode'])}tok/s",
                    "Mixed": f"{int(throughputs['mixed'])}tok/s",
                })

            for seq_id, token_ids, finish_reason in output:
                outputs[seq_id] = {
                    "text": self.tokenizer.decode(token_ids),
                    "token_ids": token_ids,
                    "finish_reason": finish_reason,
                }
                pbar.update(1)
        pbar.close()
        return [outputs[seq_id] for seq_id in sorted(outputs)]
