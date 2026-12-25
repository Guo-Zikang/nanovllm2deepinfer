from dataclasses import dataclass
from random import Random


@dataclass
class Request:
    arrival_step: int
    prompt_token_ids: list[int]
    max_tokens: int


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


SCENARIOS = {
    "steady_decode": steady_decode,
    "mixed_long_short": mixed_long_short,
    "kv_pressure": kv_pressure,
    "many_small": many_small,
}
