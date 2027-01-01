import json
import math
from time import perf_counter
from collections import deque
from dataclasses import dataclass

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager, AllocStatus
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.metadata import (
    SequenceMetadata,
    SequenceMetadataPool,
    DoubleBufferedMetadataPool,
)


@dataclass
class BatchPlan:
    seqs: list[Sequence]
    n_decode: int
    q_lens: tuple[int, ...]

    @property
    def kind(self) -> str:
        if not self.seqs:
            return "empty"

        if self.n_decode == 0:
            return "prefill"

        if self.n_decode == len(self.seqs):
            return "decode"

        return "mixed"

    @property
    def n_prefill(self) -> int:
        return len(self.seqs) - self.n_decode

    @property
    def num_tokens(self) -> int:
        return sum(self.q_lens)

    @property
    def decode_tokens(self) -> int:
        return self.n_decode

    @property
    def prefill_tokens(self) -> int:
        return self.num_tokens - self.decode_tokens

    @property
    def use_varlen(self) -> bool:
        return self.kind in ("prefill", "mixed")


class BudgetController:
    """Hysteresis for a 30 ms inter-token target. Observe completed mixed steps only."""
    def __init__(self, ceiling, max_seqs):
        # Keep room for at least one prefill token whenever a row is available.
        self.levels = sorted({ceiling} | {n for n in (512, 1024, 2048)
                                         if max_seqs < n < ceiling})
        self.index = len(self.levels) - 1
        self.fast = 0

    @property
    def current(self):
        return self.levels[self.index]

    def observe(self, tokens, wall):
        # Short tails and eager fallbacks are poor estimates of a full graph.
        if tokens < .75 * self.current:
            return
        if wall >= .025:
            self.index = max(0, self.index - 1)
            self.fast = 0
        elif wall <= .016 and self.index < len(self.levels) - 1:
            self.fast += 1
            if self.fast >= 8:
                self.index += 1
                self.fast = 0
        else:
            self.fast = 0


class LatencyPredictor:
    """Predict graph-backed Mixed Wall P90 in ms before allocating prefill."""
    def __init__(self, path):
        with open(path) as f:
            profile = json.load(f)
        self.width = profile["bin_width"]
        self.rows = profile["p90_ms"]
        if (profile["buckets"] != [1024, 2048] or not isinstance(self.width, int)
                or self.width <= 0 or not self.rows or any(
                    len(row) != 2 or not all(math.isfinite(x) and x > 0 for x in row)
                    for row in self.rows)):
            raise ValueError("Invalid latency profile")

    def choose(self, decode, waiting):
        # Estimate demand without modifying queues, page ownership or prefix cache.
        demand = decode
        for seq in waiting:
            demand += len(seq) - seq.num_cached_tokens
            if demand > 1024:
                break
        index = decode // self.width
        if index >= len(self.rows):
            return 1024, None
        small, large = self.rows[index]
        if demand <= 1024:
            return 2048, small if demand > 512 else None
        if large <= 25:
            return 2048, large
        return 1024, small


class DeadlineBudget:
    """Soft 500 ms first-token and 30 ms inter-token deadlines, times in ms."""
    def __init__(self, predictor):
        self.allow_urgent = True
        self.model = predictor
        self.cooldown = 0

    def choose(self, running, waiting, now):
        d = len(running)
        index = d // self.model.width
        unknown = index >= len(self.model.rows)
        small, large = self.model.rows[min(index, len(self.model.rows)-1)]
        # Last observed bin is a proxy only for estimating pending work.
        decode_left = min(30 + 1000*(s.token_times[-1]-now)
                          for s in running if s.token_times)
        work = 0
        slack = math.inf
        for seq in waiting:
            work += len(seq) - seq.num_cached_tokens
            # A preempted request needs its next token, not a second TTFT.
            left = (30 + 1000*(seq.token_times[-1]-now) if seq.token_times
                    else 500 + 1000*(seq.arrival_time-now))
            eta = math.ceil(work / (1024-d)) * small
            slack = min(slack, left - eta)
        reason = "protect_decode"
        cap = 1024
        predicted = small
        if work + d <= 1024:
            cap, reason = 2048, "fits_small"
            if work + d <= 512:
                predicted = None
        elif not unknown:
            # Reserve 5 ms normally, shrink the reserve as TTFT slack runs out.
            reserve = min(5., max(0., slack / 20))
            if large + reserve <= decode_left:
                cap, predicted, reason = 2048, large, "within_deadline"
            elif (self.allow_urgent and slack <= 0 and not self.cooldown and small <= decode_left
                  and large <= decode_left + 2):
                cap, predicted, reason = 2048, large, "urgent"
        else:
            reason = "uncalibrated"
        info = dict(reason=reason, decode_left_ms=decode_left, min_slack_ms=slack)
        return cap, None if unknown else predicted, info

    def committed(self, info, tokens):
        if info["reason"] == "urgent" and tokens > 1024:
            self.cooldown = 31
        else:
            self.cooldown = max(0, self.cooldown - 1)


class Scheduler:

    def __init__(
        self,
        config: Config,
        metadata_mode: str = "direct",
    ):
        self.max_num_seqs = config.max_num_seqs

        self.double_pool = None

        if metadata_mode == "double_pool":
            self.double_pool = DoubleBufferedMetadataPool(
                self.max_num_seqs
            )
            self.metadata_pool = None
        else:
            self.metadata_pool = SequenceMetadataPool(
                self.max_num_seqs
            )
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = config.max_model_len
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.finished: list[Sequence] = []
        self.preempted: list[int] = []
        self.prefill_attempt_interval = config.prefill_attempt_interval
        self.prefill_watermark = config.prefill_watermark
        self.decode_step = 0
        self.scheduler_policy = config.scheduler_policy
        self.mixed_token_budget = config.mixed_token_budget
        self.controller = (BudgetController(self.mixed_token_budget, self.max_num_seqs)
                           if getattr(config, "dynamic_budget", False) else None)
        self.step_budget = self.mixed_token_budget
        profile = getattr(config, "latency_profile", None)
        self.predictor = LatencyPredictor(profile) if profile else None
        self.deadline = (DeadlineBudget(self.predictor)
                         if getattr(config, "deadline_aware", False) else None)
        self.decision = None
        self.predicted_ms = None
        self.preemption_policy = getattr(
            config,
            "preemption_policy",
            "longest",
        )

        self.stop_preempted_request = getattr(
            config,
            "stop_preempted_request",
            False,
        )
        self.recomputed_tokens = 0
        self.prompted: deque[Sequence] = deque()
        # Only terminal requests still in a queue need a cleanup pass.
        self._running_dirty = False
        self._waiting_dirty = False
        self._prompted_dirty = False
        self._needs_decode_sort = False

        self.clone_pairs: list[tuple[int, int]] = []

    def is_finished(self):
        return (
            not self.waiting
            and not self.running
            and not self.prompted
        )

    def add(self, seq: Sequence):
        if seq.num_prompt_tokens > self.max_model_len - 1:
            seq.status = SequenceStatus.FINISHED_IGNORED
        if seq.is_finished:
            self._waiting_dirty = True
        self.waiting.append(seq)

    def abort(self, seq_ids: list[int]):
        seq_ids = set(seq_ids)

        def mark_aborted(queue: deque[Sequence]) -> bool:
            changed = False
            for seq in queue:
                if seq.seq_id in seq_ids and not seq.is_finished:
                    seq.status = SequenceStatus.FINISHED_ABORTED
                    changed = True
            return changed

        self._waiting_dirty |= mark_aborted(self.waiting)
        self._running_dirty |= mark_aborted(self.running)
        self._prompted_dirty |= mark_aborted(self.prompted)

    def build_metadata(
        self,
        plan: BatchPlan,
        use_pool: bool = True,
    ) -> list[SequenceMetadata]:

        pool = (
            self.double_pool.current
            if self.double_pool is not None
            else self.metadata_pool
        )

        if pool.num_used != 0:
            raise RuntimeError(
                "Previous metadata has not been released"
            )

        assert len(plan.seqs) == len(plan.q_lens)

        metadata = []

        try:
            for i, seq in enumerate(plan.seqs):
                seqlen_q = plan.q_lens[i]
                is_prefill = i >= plan.n_decode

                if use_pool:
                    item = pool.acquire(
                        seq,
                        seqlen_q,
                        is_prefill,
                    )
                else:
                    item = SequenceMetadata()

                    item.bind(
                        seq,
                        seqlen_q,
                        is_prefill,
                    )

                metadata.append(item)

        except Exception:
            if use_pool:
                pool.release_all()
            raise

        return metadata

    def release_metadata(self):
        if self.double_pool is not None:
            self.double_pool.release_pending()
        else:
            self.metadata_pool.release_all()

    def defer_metadata(self):
        if self.double_pool is not None:
            self.double_pool.defer()

    def flush_metadata(self):
        if self.double_pool is not None:
            self.double_pool.flush()
        else:
            self.metadata_pool.release_all()

    def _want_prefill(self) -> bool:
        # 没有等待中的请求
        if not self.waiting:
            return False

        # 没有正在运行的请求，直接尝试 Prefill
        if not self.running:
            return True

        # 尚未到达 Prefill 尝试点
        if self.decode_step % self.prefill_attempt_interval != 0:
            return False

        # 检查 KV Cache 水位线
        num_blocks = len(self.block_manager.blocks)
        num_free_blocks = len(self.block_manager.free_block_ids)

        kv_usage = 1 - num_free_blocks / num_blocks

        return kv_usage <= self.prefill_watermark

    def _drain_finished(self, queue: deque[Sequence]) -> None:
        for _ in range(len(queue)):
            seq = queue.popleft()
            if seq.is_finished:
                self.finished.append(seq)
            else:
                queue.append(seq)

    def _remove_finished(self) -> None:
        # Preserve the original completion order across queues and within each queue.
        if self._running_dirty:
            self._drain_finished(self.running)
            self._running_dirty = False
        if self._waiting_dirty:
            self._drain_finished(self.waiting)
            self._waiting_dirty = False
        if self._prompted_dirty:
            self._drain_finished(self.prompted)
            self._prompted_dirty = False

    def schedule_plan(self) -> BatchPlan:
        self._remove_finished()

        if self.scheduler_policy == "alternate":
            plan = self._schedule_alternate()

        elif self.scheduler_policy == "sarathi":
            plan = self._schedule_sarathi()

        else:
            raise ValueError(
                f"Unknown scheduler policy: "
                f"{self.scheduler_policy}"
            )

        # 所有请求都无法推进时，尝试解除 COW 资源阻塞
        if (
            not plan.seqs
            and not self.running
            and not self.finished
        ):
            while (
                self.prompted
                and not self.block_manager.free_block_ids
            ):
                self.preempt(self.prompted.pop())

        return plan

    def _admit_running(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.RUNNING
        self.running.append(seq)
        self._needs_decode_sort = True

    def _admit_prompted(self):
        bm = self.block_manager

        while self.prompted and len(self.running) < self.max_num_seqs:
            child = self.prompted[0]

            block_idx, offset = divmod(
                child.num_cached_tokens,
                self.block_size,
            )

            src = child.block_table[block_idx]

            # 目标 Block 仍被多个 Sequence 共享
            if bm.blocks[src].ref_count > 1:
                if not bm.free_block_ids:
                    break

                dst = bm._allocate_block()

                # 需要保留当前 Block 中的历史 KV
                if offset > 0:
                    self.clone_pairs.append((src, dst))

                # 更新 Child 的逻辑映射
                child.block_table[block_idx] = dst

                # 释放对原 Block 的引用
                bm.unpin([src])

            # 释放目标 Block 之后不再需要的引用
            bm.unpin(child.block_table[block_idx + 1:])
            del child.block_table[block_idx + 1:]

            self.prompted.popleft()

            self._admit_running(child)

    def _decode(self, limit: int) -> list[Sequence]:
        # 全批 Decode 时每个存活请求都增加一个 Token，相对顺序不变。
        pending = self.running
        if self.preemption_policy == "longest" and self._needs_decode_sort:
            pending = deque(
                sorted(
                    pending,
                    key=lambda seq: seq.num_completion_tokens,
                )
            )

        scheduled = []

        while pending and len(scheduled) < limit:
            # 优先调度输出最短的请求
            seq = pending.popleft()

            while not self.block_manager.try_append(seq):
                # 只剩自己，仍然无法分配
                if not pending:
                    self.preempt(seq)
                    break

                # 抢占输出最长的请求
                self.preempt(pending.pop())

            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False

                scheduled.append(seq)

        # 保留未调度的请求和已调度的请求
        if self.preemption_policy == "tail":
            pending.extendleft(reversed(scheduled))
            self._needs_decode_sort = True
        else:
            # 预算不足时，未调度的请求留在队首，下一步需重新比较长度。
            self._needs_decode_sort = bool(pending)
            pending.extend(scheduled)

        self.running = pending

        return scheduled

    def _schedule_alternate(self) -> BatchPlan:
        scheduled_seqs = []
        num_batched_tokens = 0

        # Prefill
        want_prefill = self._want_prefill()

        while (
            self.waiting
            and (want_prefill or self.waiting[0].block_table)
            and len(scheduled_seqs) < self.max_num_seqs
        ):
            seq = self.waiting[0]

            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break

            if not seq.block_table:
                status, num_cached_blocks = self.block_manager.can_allocate(seq)

                if status == AllocStatus.NEVER:
                    seq.status = SequenceStatus.FINISHED_IGNORED
                    self.waiting.popleft()
                    self.finished.append(seq)
                    continue

                if status == AllocStatus.LATER:
                    break

                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
                self.block_manager.allocate(seq, num_cached_blocks)

            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            # 本步实际处理的 Token 数
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            scheduled_seqs.append(seq)

            # Chunked Prefill：当前请求被切分，保留在 waiting 队首
            if seq.num_scheduled_tokens < num_tokens:
                break

            # Prefill 完整完成
            self.waiting.popleft()
            self._admit_running(seq)

        # Prefill 成功
        if scheduled_seqs:
            self.decode_step = 0

            return BatchPlan(
                seqs=scheduled_seqs,
                n_decode=0,
                q_lens=tuple(
                    seq.num_scheduled_tokens
                    for seq in scheduled_seqs
                ),
            )

        # Prefill 未被调度，尝试接纳 Fork 子请求
        self._admit_prompted()

        # 空调度步
        if not self.running:
            return BatchPlan(
                seqs=[],
                n_decode=0,
                q_lens=(),
            )

        # Decode
        scheduled_seqs = self._decode(self.max_num_seqs)

        if scheduled_seqs:
            self.decode_step += 1

        return BatchPlan(
            seqs=scheduled_seqs,
            n_decode=len(scheduled_seqs),
            q_lens=(1,) * len(scheduled_seqs),
        )

    def _schedule_sarathi(self) -> BatchPlan:
        scheduled_seqs = []
        self.step_budget = (self.controller.current if self.controller and self.running
                            else self.mixed_token_budget)
        self.step_budget = min(self.step_budget, self.max_num_batched_tokens)
        remaining = self.step_budget

        # 保存尚未完成的 Chunked Prefill 请求
        pending = None
        if self.waiting and self.waiting[0].block_table:
            pending = self.waiting.popleft()

        # 记录本步是否发生抢占
        num_preempted_before = len(self.preempted)

        # ========================================
        # Phase 1: 优先调度 Decode
        # ========================================

        self._admit_prompted()

        scheduled_seqs = self._decode(
            min(remaining, self.max_num_seqs)
        )

        n_decode = len(scheduled_seqs)
        remaining -= n_decode

        # 判断本轮是否发生抢占
        did_preempt = (
            len(self.preempted) > num_preempted_before
        )

        # ========================================
        # Phase 2: 恢复未完成的 Chunked Prefill
        # ========================================

        if pending is not None:
            self.waiting.appendleft(pending)

        # ========================================
        self.predicted_ms = None
        self.decision = None
        if self.predictor and n_decode and self.waiting and not did_preempt:
            if self.deadline:
                self.step_budget, self.predicted_ms, self.decision = self.deadline.choose(
                    scheduled_seqs, self.waiting, perf_counter())
            else:
                self.step_budget, self.predicted_ms = self.predictor.choose(n_decode, self.waiting)
            remaining = self.step_budget - n_decode

        # Phase 3: 调度 Prefill
        # ========================================

        while (
            self.waiting
            and remaining > 0
            and len(scheduled_seqs) < self.max_num_seqs
        ):
            seq = self.waiting[0]

            # 新请求需要进行资源准入判断
            if not seq.block_table:

                # 本步发生过抢占，不再接纳新请求
                if did_preempt:
                    break

                # 检查并发上限
                if len(self.running) >= self.max_num_seqs:
                    break

                # 检查 KV Cache 水位线
                num_blocks = len(self.block_manager.blocks)
                num_free_blocks = len(self.block_manager.free_block_ids)

                kv_usage = 1 - num_free_blocks / num_blocks

                if self.running and kv_usage > self.prefill_watermark:
                    break

                # 检查实际资源是否足够
                status, num_cached_blocks = (
                    self.block_manager.can_allocate(seq)
                )

                if status == AllocStatus.NEVER:
                    seq.status = SequenceStatus.FINISHED_IGNORED
                    self.waiting.popleft()
                    self.finished.append(seq)
                    continue

                if status == AllocStatus.LATER:
                    break

                self.block_manager.allocate(seq, num_cached_blocks)

            # 计算尚未完成的 Prefill Token 数量
            num_tokens = seq.num_tokens - seq.num_cached_tokens

            seq.num_scheduled_tokens = min(num_tokens, remaining)
            seq.is_prefill = True

            remaining -= seq.num_scheduled_tokens
            scheduled_seqs.append(seq)

            # 当前请求被切分，保留在 waiting 队首
            if seq.num_scheduled_tokens < num_tokens:
                break

            # Prefill 完整完成
            self.waiting.popleft()
            self._admit_running(seq)

        # ========================================
        # 返回调度计划
        # ========================================

        return BatchPlan(
            seqs=scheduled_seqs,
            n_decode=n_decode,
            q_lens=tuple(
                seq.num_scheduled_tokens
                for seq in scheduled_seqs
            ),
        )

    def schedule(self) -> tuple[list[Sequence], bool]:
        plan = self.schedule_plan()
        return plan.seqs, plan.use_varlen

    def fork(self, parent: Sequence) -> Sequence:
        # 子请求独立采样，不再递归 Fork
        params = SamplingParams(
            temperature=parent.temperature,
            max_tokens=parent.max_tokens,
            ignore_eos=parent.ignore_eos,
            n=1,
        )

        # 子请求只继承原始 Prompt
        child = Sequence(
            parent.prompt_token_ids,
            params,
        )

        # 所有分支共享原始请求的到达时间
        child.arrival_time = parent.arrival_time

        # 复制逻辑 Block Table，共享物理 KV Block
        child.block_table = parent.block_table.copy()

        # 保留最后一个 Prompt Token，供后续重新计算
        child.num_cached_tokens = min(
            parent.num_cached_tokens,
            child.num_tokens - 1,
        )

        # 增加物理 Block 引用计数
        self.block_manager.pin(child.block_table)

        # 等待后续 COW 和 Decode 准入
        self.prompted.append(child)

        return child

    def preempt(self, seq: Sequence):
        # 1. 记录抢占信息
        seq.num_preemptions += 1
        self.preempted.append(seq.seq_id)

        # 2. 立即释放 KV Cache
        self.block_manager.deallocate(seq)

        # 3. Stop 模式
        if self.stop_preempted_request:
            seq.status = SequenceStatus.FINISHED_PREEMPTED
            self.finished.append(seq)
            return

        # 4. 记录需要重计算的 Token 数量
        self.recomputed_tokens += seq.num_tokens

        # 5. Recompute 模式
        seq.reset_for_recompute()
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft(seq)

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        is_prefill: bool,
        n_decode: int | None = None,
    ) -> int:
        output_tokens = 0
        # 兼容原来的纯 Prefill / Decode 调用
        if n_decode is None:
            n_decode = 0 if is_prefill else len(seqs)

        assert 0 <= n_decode <= len(seqs)
        assert len(seqs) == len(token_ids)

        for i, (seq, token_id) in enumerate(zip(seqs, token_ids)):
            # 跳过已经进入终态的请求
            if seq.is_finished:
                continue

            # 判断当前请求的执行阶段
            is_decode_seq = i < n_decode

            # 更新 KV Cache 状态
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            # 尚未完成的 Prefill 不产生有效输出
            if not is_decode_seq and seq.num_cached_tokens < seq.num_tokens:
                continue

            # 追加有效输出 Token
            seq.append_token(token_id)
            output_tokens += 1

            # 首次 Prefill 完成后创建并行采样分支
            if (
                not is_decode_seq
                and seq.n > 1
                and seq.num_completion_tokens == 1
            ):
                for _ in range(seq.n - 1):
                    self.fork(seq)

            # 判断结束条件
            if not seq.ignore_eos and token_id == self.eos:
                seq.status = SequenceStatus.FINISHED_STOPPED
                self._running_dirty = True

            elif (
                seq.num_completion_tokens >= seq.max_tokens
                or seq.num_tokens >= self.max_model_len
            ):
                seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
                self._running_dirty = True

        return output_tokens
