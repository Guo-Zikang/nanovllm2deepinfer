from dataclasses import dataclass, field


@dataclass
class StepRecord:
    is_prefill: bool
    batch_size: int
    num_tokens: int

    wall: float
    cpu_schedule: float
    cpu_prepare: float
    cpu_launch: float
    cpu_sample_wait: float
    cpu_postprocess: float

    gpu_forward: float
    gpu_sample: float

    seq_ids: list[int] = field(default_factory=list)
    finished: list[int] = field(default_factory=list)
    preempted: list[int] = field(default_factory=list)

    # Batch 类型
    kind: str = ""

    # Token 统计
    prefill_tokens: int = 0
    decode_tokens: int = 0
    output_tokens: int = 0
    recomputed_tokens: int = 0

    # 请求组成
    prefill_seq_ids: list[int] = field(default_factory=list)
    decode_seq_ids: list[int] = field(default_factory=list)

    # 调度器状态
    kv_usage: float = 0.0
    waiting_size: int = 0
    running_size: int = 0
    used_cuda_graph: bool = False
    token_budget: int = 0
    predicted_ms: float | None = None
    deadline_decision: dict | None = None

    # CPU 时间线
    start_time: float = 0.0
    runner_start_time: float = 0.0

    @property
    def gpu_busy(self) -> float:
        if self.wall <= 0:
            return 0.0
        return (self.gpu_forward + self.gpu_sample) / self.wall

@dataclass
class RequestRecord:
    seq_id: int
    num_prompt_tokens: int
    num_completion_tokens: int
    arrival_time: float
    token_times: list[float]
    num_preemptions: int
    finish_reason: str | None = None

    @property
    def ttft(self) -> float | None:
        if not self.token_times:
            return None
        return self.token_times[0] - self.arrival_time

    @property
    def tbt(self) -> list[float]:
        return [
            t2 - t1
            for t1, t2 in zip(self.token_times, self.token_times[1:])
        ]
