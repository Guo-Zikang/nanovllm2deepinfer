from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager, AllocStatus


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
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

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        if seq.num_prompt_tokens > self.max_model_len - 1:
            seq.status = SequenceStatus.FINISHED_IGNORED

        self.waiting.append(seq)

    def abort(self, seq_ids: list[int]):
        seq_ids = set(seq_ids)

        for queue in (self.waiting, self.running):
            for seq in queue:
                if seq.seq_id in seq_ids and not seq.is_finished:
                    seq.status = SequenceStatus.FINISHED_ABORTED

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

    def schedule(self) -> tuple[list[Sequence], bool]:
        # Remove finished sequences
        for queue in (self.running, self.waiting):
            for _ in range(len(queue)):
                seq = queue.popleft()
                if seq.is_finished:
                    self.finished.append(seq)
                else:
                    queue.append(seq)

        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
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
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)

        # Prefill 成功
        if scheduled_seqs:
            self.decode_step = 0
            return scheduled_seqs, True

        # 没有可执行的 Decode 请求
        if not self.running:
            return [], False

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))

        self.decode_step += 1

        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        seq.num_preemptions += 1
        self.preempted.append(seq.seq_id)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            # 跳过已经进入终态的请求
            if seq.is_finished:
                continue

            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue

            seq.append_token(token_id)

            if not seq.ignore_eos and token_id == self.eos:
                seq.status = SequenceStatus.FINISHED_STOPPED

            elif (
                seq.num_completion_tokens >= seq.max_tokens
                or seq.num_tokens >= self.max_model_len
            ):
                seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
