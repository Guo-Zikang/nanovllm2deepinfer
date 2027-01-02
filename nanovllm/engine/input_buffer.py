import torch


class InputBuffer:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ):
        # CPU 侧页锁定内存
        self.cpu = torch.empty(
            shape,
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )

        # 与 CPU Tensor 共享底层存储
        self.np = self.cpu.numpy()

        # GPU 侧预分配内存
        self.gpu = torch.empty(
            shape,
            dtype=dtype,
            device="cuda",
        )

    def upload(self, n: int) -> torch.Tensor:
        assert 0 <= n <= self.cpu.size(0)

        self.gpu[:n].copy_(
            self.cpu[:n],
            non_blocking=True,
        )

        return self.gpu[:n]


class PackedDecodeBuffer:
    def __init__(
        self,
        max_seqs: int,
        max_blocks: int,
    ):
        self.max_seqs = max_seqs
        self.max_blocks = max_blocks

        # 每个请求固定字段占用的 Byte 数
        # 2 个 int64 + 2 个 int32 + 1 个 float32
        fixed_bytes = 8 + 8 + 4 + 4 + 4

        # 每个物理 Block ID 为 int32
        table_bytes = max_blocks * 4

        self.capacity = max_seqs * (
            fixed_bytes + table_bytes
        )

        self.buffer = InputBuffer(
            (self.capacity,),
            torch.uint8,
        )

    def prepare(self, bs: int, num_blocks: int):
        assert 0 < bs <= self.max_seqs
        assert 0 < num_blocks <= self.max_blocks

        self.bs = bs
        self.num_blocks = num_blocks

        # 各字段的起始偏移，单位为 Byte
        self.ids_offset = 0
        self.pos_offset = 8 * bs
        self.slot_offset = 16 * bs
        self.context_offset = 20 * bs
        self.temp_offset = 24 * bs
        self.table_offset = 28 * bs

        self.nbytes = (
            self.table_offset
            + bs * num_blocks * 4
        )

        assert self.nbytes <= self.capacity

        raw = self.buffer.np

        self.input_ids = raw[
            self.ids_offset:self.pos_offset
        ].view("int64")

        self.positions = raw[
            self.pos_offset:self.slot_offset
        ].view("int64")

        self.slot_mapping = raw[
            self.slot_offset:self.context_offset
        ].view("int32")

        self.context_lens = raw[
            self.context_offset:self.temp_offset
        ].view("int32")

        self.temperatures = raw[
            self.temp_offset:self.table_offset
        ].view("float32")

        self.block_tables = raw[
            self.table_offset:self.nbytes
        ].view("int32").reshape(bs, num_blocks)

    def prepare_graph(self, actual_bs: int, graph_bs: int):
        """Use the captured row stride even when all requests fit on one page."""
        assert 0 < actual_bs <= graph_bs <= self.max_seqs
        self.prepare(graph_bs, self.max_blocks)
        self.block_tables.fill(0)
        if actual_bs < graph_bs:
            tail = slice(actual_bs, graph_bs)
            self.input_ids[tail] = 0
            self.positions[tail] = 0
            self.slot_mapping[tail] = -1
            self.context_lens[tail] = 0
            self.temperatures[tail] = 1.0

    def prepare_native(self, scheduler, graph_bs: int = 0):
        """Fill the shared CPU storage in C++. Zero selects the compact eager layout."""
        rows, width, nbytes = scheduler.prepare_decode(
            self.buffer.np, graph_bs, self.max_blocks
        )
        self.prepare(rows, width)
        if self.nbytes != nbytes:
            raise RuntimeError("native decode layout mismatch")

    def prepare_capture(self, graph_bs: int):
        self.prepare(graph_bs, self.max_blocks)
        views = self.gpu_views()
        ids, positions, slots, lengths, temperatures, tables = views
        ids.zero_()
        positions.zero_()
        slots.fill_(-1)
        lengths.zero_()
        temperatures.fill_(1.0)
        tables.zero_()
        return views

    def upload(self):
        self.buffer.upload(self.nbytes)
        return self.gpu_views()

    def gpu_views(self):
        raw = self.buffer.gpu

        input_ids = raw[
            self.ids_offset:self.pos_offset
        ].view(torch.int64)

        positions = raw[
            self.pos_offset:self.slot_offset
        ].view(torch.int64)

        slot_mapping = raw[
            self.slot_offset:self.context_offset
        ].view(torch.int32)

        context_lens = raw[
            self.context_offset:self.temp_offset
        ].view(torch.int32)

        temperatures = raw[
            self.temp_offset:self.table_offset
        ].view(torch.float32)

        block_tables = raw[
            self.table_offset:self.nbytes
        ].view(torch.int32).view(
            self.bs,
            self.num_blocks,
        )

        return (
            input_ids,
            positions,
            slot_mapping,
            context_lens,
            temperatures,
            block_tables,
        )


class PackedVarlenBuffer:
    """Native Prefill/Mixed input. One upload, then typed views into GPU storage."""

    def __init__(self, max_tokens: int, max_seqs: int, max_blocks: int):
        capacity = 20 * max_tokens + 8 * (max_seqs + 1) + 4 * max_seqs * (1 + max_blocks)
        self.buffer = InputBuffer((capacity,), torch.uint8)

    def prepare_native(self, scheduler, graphs):
        n, bs, width, nbytes, max_q, max_k, history = scheduler.prepare_varlen(self.buffer.np)
        table = 20 * n + 8 * (bs + 1) + 4 * bs
        if table + 4 * bs * width != nbytes:
            raise RuntimeError("native varlen layout mismatch")
        raw = self.buffer.upload(nbytes)
        q = 20 * n
        k = q + 4 * (bs + 1)
        temp = k + 4 * (bs + 1)
        tables = None
        if history or (graphs is not None and graphs.bucket(n, bs) is not None):
            tables = raw[table:].view(torch.int32).view(bs, width)
        return (
            raw[:8*n].view(torch.int64),
            raw[8*n:16*n].view(torch.int64),
            raw[16*n:q].view(torch.int32),
            raw[q:k].view(torch.int32),
            raw[k:temp].view(torch.int32),
            raw[temp:table].view(torch.float32),
            tables, max_q, max_k,
        )
