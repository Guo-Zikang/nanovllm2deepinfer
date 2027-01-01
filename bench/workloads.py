from dataclasses import dataclass
from random import Random


@dataclass
class Request:
    arrival_step: int
    prompt_token_ids: list[int]
    max_tokens: int
    temperature: float = 0.6
    n: int = 1


def random_prompt(
    rng: Random,
    min_len: int,
    max_len: int,
) -> list[int]:
    length = rng.randint(min_len, max_len)
    return [rng.randint(0, 10000) for _ in range(length)]


def steady_decode(seed: int = 0) -> list[Request]:
    rng = Random(seed)

    prompts = [
        random_prompt(rng, 100, 1024)
        for _ in range(256)
    ]

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=prompt,
            max_tokens=rng.randint(100, 1024),
        )
        for prompt in prompts
    ]


def mixed_long_short(seed: int = 0) -> list[Request]:
    rng = Random(seed)

    requests = [
        Request(
            arrival_step=0,
            prompt_token_ids=random_prompt(rng, 32, 128),
            max_tokens=512,
        )
        for _ in range(128)
    ]

    for step in range(100, 500, 20):
        requests.append(
            Request(
                arrival_step=step,
                prompt_token_ids=random_prompt(rng, 3072, 3072),
                max_tokens=64,
            )
        )

    return requests


def kv_pressure(seed: int = 0) -> list[Request]:
    rng = Random(seed)

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=random_prompt(rng, 100, 1024),
            max_tokens=rng.randint(768, 1024),
        )
        for _ in range(512)
    ]

def kv_pressure_staggered(seed: int = 0) -> list[Request]:
    requests = kv_pressure(seed)

    for i, req in enumerate(requests):
        req.arrival_step = 0 if i < 256 else 100

    return requests

def kv_pressure_longtail(seed: int = 0) -> list[Request]:
    from math import exp, log
    from statistics import NormalDist

    # 复用之前的请求，保持 Prompt 和到达时间一致
    requests = kv_pressure_staggered(seed)

    n = len(requests)

    # 保持总输出 Token 数量一致
    target = sum(req.max_tokens for req in requests)

    normal = NormalDist()

    sigma = 1.35
    max_output = 3072

    # 二分搜索合适的 mu
    lo = 0.0
    hi = log(max_output)

    for _ in range(35):
        mu = (lo + hi) / 2

        # 截断位置对应的累积分布概率
        p = normal.cdf(
            (log(max_output) - mu) / sigma
        )

        # 使用等概率分位点生成输出长度
        lengths = [
            max(
                1,
                round(
                    exp(
                        mu
                        + sigma * normal.inv_cdf(
                            p * (i + 0.5) / n
                        )
                    )
                ),
            )
            for i in range(n)
        ]

        if sum(lengths) < target:
            lo = mu
        else:
            hi = mu

    # 修正整数舍入误差
    lengths[n // 2] += target - sum(lengths)

    # 随机打乱长短请求的位置
    rng = Random(seed + 2026)
    rng.shuffle(lengths)

    for req, length in zip(requests, lengths):
        assert 1 <= length <= max_output
        req.max_tokens = length

    assert sum(req.max_tokens for req in requests) == target

    return requests

def many_small(seed: int = 0) -> list[Request]:
    rng = Random(seed)

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=random_prompt(rng, 16, 32),
            max_tokens=rng.randint(32, 64),
        )
        for _ in range(512)
    ]

def parallel_sampling(seed: int = 0) -> list[Request]:
    rng = Random(seed)

    prompts = [
        [rng.randint(0, 10000) for _ in range(2048)]
        for _ in range(16)
    ]

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=prompt.copy(),
            max_tokens=64,
            temperature=1.0,
        )
        for prompt in prompts
        for _ in range(4)
    ]

def parallel_sampling_interleaved(
    seed: int = 0,
) -> list[Request]:
    rng = Random(seed)

    prompts = [
        [rng.randint(0, 10000) for _ in range(2048)]
        for _ in range(16)
    ]

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=prompt.copy(),
            max_tokens=64,
            temperature=1.0,
        )
        for _ in range(4)
        for prompt in prompts
    ]

def parallel_sampling_fork(
    seed: int = 0,
) -> list[Request]:
    rng = Random(seed)

    return [
        Request(
            arrival_step=0,
            prompt_token_ids=[
                rng.randint(0, 10000)
                for _ in range(2048)
            ],
            max_tokens=64,
            temperature=1.0,
            n=4,
        )
        for _ in range(16)
    ]

def parallel_sampling_fork_2049(
    seed: int = 0,
) -> list[Request]:
    requests = parallel_sampling_fork(seed)

    for req in requests:
        req.prompt_token_ids.append(1)

    return requests

def gc_churn(seed: int = 0) -> list[Request]:
    rng = Random(seed)
    requests = []

    for step in range(0, 1000, 10):
        for _ in range(32):
            requests.append(
                Request(
                    arrival_step=step,
                    prompt_token_ids=random_prompt(
                        rng, 16, 32
                    ),
                    max_tokens=rng.randint(64, 128),
                )
            )

    return requests

SCENARIOS = {
    "steady_decode": steady_decode,
    "mixed_long_short": mixed_long_short,
    "kv_pressure": kv_pressure,
    "kv_pressure_staggered": kv_pressure_staggered,
    "kv_pressure_longtail": kv_pressure_longtail,
    "many_small": many_small,
    "parallel_sampling": parallel_sampling,
    "parallel_sampling_interleaved":
        parallel_sampling_interleaved,
    "parallel_sampling_fork": parallel_sampling_fork,
    "parallel_sampling_fork_2049":
        parallel_sampling_fork_2049,
    "gc_churn": gc_churn,
}
