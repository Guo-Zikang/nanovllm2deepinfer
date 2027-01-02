import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    prefill_attempt_interval: int = 70
    prefill_watermark: float = 0.9
    scheduler_policy: str | None = None
    mixed_token_budget: int = 2048
    dynamic_budget: bool = False
    latency_profile: str | None = None
    deadline_aware: bool = False
    # 抢占策略
    preemption_policy: str = "longest"

    # 抢占后是否直接终止
    stop_preempted_request: bool = False

    # 固定可用于调度的 KV Block 数量
    kv_blocks_override: int | None = None

    scheduler_backend: str = "python"

    def __post_init__(self):
        if self.scheduler_backend not in {"python", "cpp"}:
            raise ValueError("scheduler_backend must be python or cpp")
        if self.scheduler_backend == "cpp":
            if self.tensor_parallel_size != 1 or self.dynamic_budget or self.latency_profile or self.deadline_aware:
                raise ValueError("C++ scheduling requires TP=1 and fixed budget")
            if os.getenv("METADATA_MODE", "direct") != "direct":
                raise ValueError("C++ scheduling requires METADATA_MODE=direct")
            try:
                import _C
                if not hasattr(_C.Scheduler, "schedule_report"):
                    raise ImportError("outdated scheduler")
            except ImportError as exc:
                raise ImportError("Build the C++ backend with bash scripts/build_scheduler.sh") from exc
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.prefill_attempt_interval >= 1
        assert 0 < self.prefill_watermark <= 1
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.scheduler_policy is None:
            self.scheduler_policy = "sarathi" if self.tensor_parallel_size == 1 else "alternate"
        if self.scheduler_policy not in {"alternate", "sarathi"}:
            raise ValueError(
                f"Unknown scheduler policy: {self.scheduler_policy}"
            )

        if self.deadline_aware and not self.latency_profile:
            raise ValueError("deadline_aware requires a calibrated latency_profile")
        if self.latency_profile and (self.dynamic_budget or self.enforce_eager
                or self.scheduler_policy != "sarathi" or self.mixed_token_budget != 2048
                or self.max_num_seqs != 512 or self.max_model_len < 2048):
            raise ValueError("Latency profile requires Sarathi Graph, 512 sequences, budget 2048, no feedback")
        if self.dynamic_budget and (self.scheduler_policy != "sarathi" or self.enforce_eager):
            raise ValueError("dynamic_budget requires Sarathi with CUDA Graphs")
        if self.dynamic_budget and not any(
            self.max_num_seqs < n < self.mixed_token_budget for n in (512, 1024, 2048)
        ):
            raise ValueError("No lower dynamic bucket available. Try mixed_token_budget=2048 with max_num_seqs=512.")
        if self.scheduler_policy == "sarathi":
            if self.tensor_parallel_size != 1:
                raise ValueError(
                    "Sarathi scheduling currently requires TP=1"
                )

            if not (
                self.max_num_seqs
                <= self.mixed_token_budget
                <= self.max_num_batched_tokens
            ):
                raise ValueError(
                    "Require max_num_seqs <= mixed_token_budget "
                    "<= max_num_batched_tokens"
                )
        if self.preemption_policy not in {"tail", "longest"}:
            raise ValueError(
                f"Unknown preemption policy: {self.preemption_policy}"
            )

        if (
            self.kv_blocks_override is not None
            and self.kv_blocks_override <= 0
        ):
            raise ValueError(
                "kv_blocks_override must be positive"
            )
