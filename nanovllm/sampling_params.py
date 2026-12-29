from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    n: int = 1

    def __post_init__(self):
        assert self.temperature > 1e-10, (
            "greedy sampling is not permitted"
        )

        if type(self.n) is not int or self.n < 1:
            raise ValueError("n must be a positive integer")