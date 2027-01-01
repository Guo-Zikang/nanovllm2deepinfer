from nanovllm.engine.sequence import Sequence


class SequenceMetadata:
    __slots__ = (
        "seq",
        "seqlen_q",
        "seqlen_k",
        "start",
        "is_prefill",
    )

    def __init__(self):
        self.seq: Sequence | None = None

        self.seqlen_q = 0
        self.seqlen_k = 0
        self.start = 0
        self.is_prefill = False

    def bind(
        self,
        seq: Sequence,
        seqlen_q: int,
        is_prefill: bool,
    ):
        self.seq = seq

        self.start = seq.num_cached_tokens
        self.seqlen_q = seqlen_q
        self.seqlen_k = self.start + seqlen_q

        self.is_prefill = is_prefill

    def reset(self):
        self.seq = None

        self.seqlen_q = 0
        self.seqlen_k = 0
        self.start = 0
        self.is_prefill = False


class SequenceMetadataPool:
    def __init__(self, capacity: int):
        assert capacity > 0

        self.capacity = capacity

        self._items = [
            SequenceMetadata()
            for _ in range(capacity)
        ]

        self._used = 0

    def acquire(
        self,
        seq: Sequence,
        seqlen_q: int,
        is_prefill: bool,
    ) -> SequenceMetadata:

        if self._used >= self.capacity:
            raise RuntimeError(
                "SequenceMetadataPool exhausted"
            )

        metadata = self._items[self._used]

        try:
            metadata.bind(
                seq,
                seqlen_q,
                is_prefill,
            )
        except Exception:
            metadata.reset()
            raise

        self._used += 1

        return metadata

    def release_all(self):
        items = self._items

        for i in range(self._used):
            items[i].seq = None

        self._used = 0

    @property
    def num_used(self) -> int:
        return self._used


class DoubleBufferedMetadataPool:

    def __init__(self, capacity: int):
        self.pools = (
            SequenceMetadataPool(capacity),
            SequenceMetadataPool(capacity),
        )

        self.current_idx = 0
        self.pending_idx: int | None = None

    @property
    def current(self) -> SequenceMetadataPool:
        return self.pools[self.current_idx]

    @property
    def pending(self) -> SequenceMetadataPool | None:
        if self.pending_idx is None:
            return None

        return self.pools[self.pending_idx]

    def defer(self):
        if self.pending_idx is not None:
            raise RuntimeError(
                "Previous metadata pool has not been released"
            )

        self.pending_idx = self.current_idx
        self.current_idx ^= 1

    def release_pending(self):
        if self.pending_idx is None:
            return

        self.pools[self.pending_idx].release_all()
        self.pending_idx = None

    def flush(self):
        for pool in self.pools:
            pool.release_all()

        self.current_idx = 0
        self.pending_idx = None
