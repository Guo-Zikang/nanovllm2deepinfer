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
