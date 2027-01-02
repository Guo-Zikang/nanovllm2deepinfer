import os
import pickle
from collections.abc import Callable
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.engine.input_buffer import (
    InputBuffer,
    PackedDecodeBuffer,
    PackedVarlenBuffer,
)
from nanovllm.engine.metadata import SequenceMetadata


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.forward_start = torch.cuda.Event(enable_timing=True)
        self.forward_end = torch.cuda.Event(enable_timing=True)
        self.sample_end = torch.cuda.Event(enable_timing=True)

        self.last_timing = {}
        self.use_varlen_graphs = not self.enforce_eager and self.world_size == 1
        self.varlen_graphs = None
        self.allocate_input_buffers()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
            if self.use_varlen_graphs:
                from nanovllm.engine.varlen_graph import VarlenGraphs
                with torch.inference_mode():
                    self.varlen_graphs = VarlenGraphs(self)
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            self.varlen_graphs = None
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # 根据显存预算计算物理 Block 数量
        physical_capacity = int(
            total * config.gpu_memory_utilization
            - used - peak + current
        ) // block_bytes

        # Varlen CUDA Graph 需要额外的 Dummy Block
        reserved_blocks = int(self.use_varlen_graphs)

        # 实际可供 Scheduler 使用的 Block 数量
        available_blocks = physical_capacity - reserved_blocks

        if available_blocks <= 0:
            raise RuntimeError("Insufficient KV cache memory")

        # 实验中可以手动指定固定容量
        if config.kv_blocks_override is not None:
            if config.kv_blocks_override > available_blocks:
                raise ValueError(
                    f"Requested {config.kv_blocks_override} KV blocks, "
                    f"but only {available_blocks} are available"
                )

            config.num_kvcache_blocks = config.kv_blocks_override
        else:
            config.num_kvcache_blocks = available_blocks

        # 实际分配的物理 Block 包括 Dummy Block
        num_physical_blocks = (
            config.num_kvcache_blocks + reserved_blocks
        )

        self.kv_cache = torch.empty(
            2,
            hf_config.num_hidden_layers,
            num_physical_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
        )

        if self.use_varlen_graphs:
            self.kv_cache[:, :, -1].zero_()
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def allocate_input_buffers(self):
        config = self.config

        max_seqs = config.max_num_seqs
        max_tokens = max(
            config.max_num_batched_tokens,
            config.max_num_seqs,
        )

        max_blocks = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size

        self.input_ids_buf = InputBuffer(
            (max_tokens,), torch.int64
        )

        self.positions_buf = InputBuffer(
            (max_tokens,), torch.int64
        )

        self.slot_mapping_buf = InputBuffer(
            (max_tokens,), torch.int32
        )

        self.context_lens_buf = InputBuffer(
            (max_seqs,), torch.int32
        )

        self.temperatures_buf = InputBuffer(
            (max_seqs,), torch.float32
        )

        self.block_tables_buf = InputBuffer(
            (max_seqs * max_blocks,), torch.int32
        )
        self.use_packed_decode = (
            (os.getenv("PACKED_DECODE", "0") == "1" or getattr(config, "scheduler_backend", "python") == "cpp")
            and self.world_size == 1
        )

        self.graph_direct_input = (
            os.getenv("GRAPH_DIRECT_INPUT", "0") == "1"
            and self.use_packed_decode
            and not self.enforce_eager
        )
        if self.use_packed_decode:
            self.packed_decode_buf = PackedDecodeBuffer(
                max_seqs=max_seqs,
                max_blocks=max_blocks,
            )

    @torch.inference_mode()
    def clone_blocks(
        self,
        pairs: list[tuple[int, int]],
    ):
        if not pairs:
            return

        src, dst = zip(*pairs)

        self.kv_cache[:, :, list(dst)] = (
            self.kv_cache[:, :, list(src)]
        )

    def prepare_block_tables(
        self,
        seqs: list[Sequence],
    ):
        bs = len(seqs)

        max_len = max(
            len(seq.block_table) for seq in seqs
        )

        num_elements = bs * max_len

        buf = self.block_tables_buf

        # 根据实际需要重新解释一维内存
        tables = buf.np[:num_elements].reshape(
            bs, max_len
        )

        # 初始化有效区域的 Padding
        tables.fill(-1)

        # 写入各请求的物理 Block ID
        for i, seq in enumerate(seqs):
            n = len(seq.block_table)
            tables[i, :n] = seq.block_table

        # 仅传输实际使用的连续区域
        return buf.upload(num_elements).view(
            bs, max_len
        )

    def prepare_native_varlen(self, scheduler):
        if not hasattr(self, "native_varlen_buf"):
            cfg = self.config
            self.native_varlen_buf = PackedVarlenBuffer(
                cfg.max_num_batched_tokens, cfg.max_num_seqs,
                (cfg.max_model_len + self.block_size - 1) // self.block_size,
            )
        ids, pos, slots, q, k, temperatures, tables, max_q, max_k = (
            self.native_varlen_buf.prepare_native(scheduler, self.varlen_graphs)
        )
        set_context(True, q, k, max_q, max_k, slots, None, tables)
        return ids, pos, temperatures

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        # Even the first chunk needs paged KV when replaying a varlen graph.
        # A fresh eager prefill can still consume contiguous K/V directly.
        bucket = (self.varlen_graphs.bucket(len(input_ids), len(seqs))
                  if self.varlen_graphs is not None else None)
        if bucket is not None or cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(
        self,
        seqs: list[Sequence],
    ):
        bs = len(seqs)

        assert bs <= self.config.max_num_seqs

        input_ids = self.input_ids_buf.np
        positions = self.positions_buf.np
        slot_mapping = self.slot_mapping_buf.np
        context_lens = self.context_lens_buf.np

        block_size = self.block_size

        for i, seq in enumerate(seqs):
            seq_len = len(seq)

            input_ids[i] = seq.last_token
            positions[i] = seq_len - 1
            context_lens[i] = seq_len

            slot_mapping[i] = (
                seq.block_table[-1] * block_size
                + (seq_len - 1) % block_size
            )

        input_ids_gpu = self.input_ids_buf.upload(bs)
        positions_gpu = self.positions_buf.upload(bs)

        slot_mapping_gpu = self.slot_mapping_buf.upload(bs)
        context_lens_gpu = self.context_lens_buf.upload(bs)

        block_tables = self.prepare_block_tables(seqs)

        set_context(
            False,
            slot_mapping=slot_mapping_gpu,
            context_lens=context_lens_gpu,
            block_tables=block_tables,
        )

        return input_ids_gpu, positions_gpu

    def prepare_packed_decode(
        self,
        seqs: list[Sequence],
        metadata: list[SequenceMetadata] | None = None,
    ):
        bs = len(seqs)

        buf = self.packed_decode_buf
        block_size = self.block_size

        if metadata is not None:
            assert len(metadata) == bs

        # Larger batches use eager execution and keep the compact A2 layout.
        if self.graph_direct_input and bs <= self.graph_bs[-1]:
            buf.prepare_graph(bs, self._decode_bucket(bs))
        else:
            max_blocks = max(len(seq.block_table) for seq in seqs)
            buf.prepare(bs, max_blocks)
            buf.block_tables.fill(-1)

        if metadata is None:
            # Direct 模式
            for i, seq in enumerate(seqs):
                seq_len = len(seq)

                buf.input_ids[i] = seq.last_token
                buf.positions[i] = seq_len - 1
                buf.context_lens[i] = seq_len
                buf.temperatures[i] = seq.temperature

                buf.slot_mapping[i] = (
                    seq.block_table[-1] * block_size
                    + (seq_len - 1) % block_size
                )

                n = len(seq.block_table)
                buf.block_tables[i, :n] = seq.block_table

        else:
            # New / Pool 模式
            for i, item in enumerate(metadata):
                seq = item.seq
                table = seq.block_table

                buf.input_ids[i] = seq.last_token
                buf.positions[i] = item.start
                buf.context_lens[i] = item.seqlen_k
                buf.temperatures[i] = seq.temperature

                buf.slot_mapping[i] = (
                    table[item.start // block_size] * block_size
                    + item.start % block_size
                )

                buf.block_tables[i, :len(table)] = table

        return self._upload_decode(buf, bs)

    def _upload_decode(self, buf, bs):
        input_ids, positions, slot_mapping, context_lens, temperatures, block_tables = buf.upload()

        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
        )

        # The graph consumes padded rows, the LM head and sampler only real rows.
        if buf.bs != bs:
            return input_ids[:bs], positions[:bs], temperatures[:bs]
        return input_ids, positions, temperatures

    def _decode_bucket(self, bs: int) -> int:
        return next(size for size in self.graph_bs if size >= bs)

    def prepare_sample(
        self,
        seqs: list[Sequence],
    ):
        bs = len(seqs)

        assert bs <= self.config.max_num_seqs

        temperatures = self.temperatures_buf.np

        for i, seq in enumerate(seqs):
            temperatures[i] = seq.temperature

        return self.temperatures_buf.upload(bs)

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        use_varlen: bool,
    ):
        self.used_cuda_graph = False
        if use_varlen and self.varlen_graphs is not None:
            ctx = get_context()
            key = self.varlen_graphs.bucket(len(input_ids), len(ctx.cu_seqlens_q) - 1)
            if key is not None and ctx.block_tables is not None:
                hidden = self.varlen_graphs.replay(input_ids, positions, key)
                self.used_cuda_graph = True
                return self.model.compute_logits(hidden)
        if use_varlen or self.enforce_eager or input_ids.size(0) > self.graph_bs[-1]:
            return self.model.compute_logits(
                self.model(input_ids, positions)
            )
        else:
            bs = input_ids.size(0)
            graph = self.graphs[self._decode_bucket(bs)]
            graph_vars = self.graph_vars
            if not self.graph_direct_input:
                context = get_context()
                graph_vars["input_ids"][:bs] = input_ids
                graph_vars["positions"][:bs] = positions
                graph_vars["slot_mapping"].fill_(-1)
                graph_vars["slot_mapping"][:bs] = context.slot_mapping
                graph_vars["context_lens"].zero_()
                graph_vars["context_lens"][:bs] = context.context_lens
                graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            self.used_cuda_graph = True
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(
        self,
        seqs: list[Sequence],
        use_varlen: bool,
        metadata: list[SequenceMetadata] | None = None,
        pre_sync_callback: Callable[[], None] | None = None,
    ) -> list[int]:
        t0 = perf_counter()

        if not use_varlen and self.use_packed_decode:
            # A2：纯 Decode，合并 H2D
            (
                input_ids,
                positions,
                temperatures,
            ) = self.prepare_packed_decode(
                seqs,
                metadata,
            )

        else:
            # Prefill、Mixed Batch 或 A1 Decode
            input_ids, positions = (
                self.prepare_prefill(seqs)
                if use_varlen
                else self.prepare_decode(seqs)
            )

            temperatures = (
                self.prepare_sample(seqs)
                if self.rank == 0
                else None
            )

        return self._execute(t0, input_ids, positions, temperatures, use_varlen, pre_sync_callback)

    def run_native(self, scheduler, bs, use_varlen):
        t0 = perf_counter()
        if use_varlen:
            inputs = self.prepare_native_varlen(scheduler)
        else:
            rows = self._decode_bucket(bs) if self.graph_direct_input and bs <= self.graph_bs[-1] else 0
            buf = self.packed_decode_buf
            buf.prepare_native(scheduler, rows)
            inputs = self._upload_decode(buf, bs)
        return self._execute(t0, *inputs, use_varlen, None)

    def _execute(self, t0, input_ids, positions, temperatures, use_varlen, pre_sync_callback):
        t1 = perf_counter()
        self.forward_start.record()
        logits = self.run_model(input_ids, positions, use_varlen)
        self.forward_end.record()

        t2 = perf_counter()

        token_ids = None
        if self.rank == 0:
            sampled = self.sampler(logits, temperatures)
            self.sample_end.record()
            # 提交采样后、同步取回结果前，归还上一轮的 CPU 元数据。
            if pre_sync_callback is not None:
                pre_sync_callback()
            token_ids = sampled.tolist()

            t3 = perf_counter()

            self.last_timing = {
                "runner_start_time": t0,
                "used_cuda_graph": self.used_cuda_graph,
                "cpu_prepare": t1 - t0,
                "cpu_launch": t2 - t1,
                "cpu_sample_wait": t3 - t2,
                "gpu_forward": self.forward_start.elapsed_time(
                    self.forward_end
                ) / 1000,
                "gpu_sample": self.forward_end.elapsed_time(
                    self.sample_end
                ) / 1000,
            }

        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        if not self.graph_direct_input:
            input_ids = torch.zeros(max_bs, dtype=torch.int64)
            positions = torch.zeros(max_bs, dtype=torch.int64)
            slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
            context_lens = torch.zeros(max_bs, dtype=torch.int32)
            block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = sorted({min(b, max_bs) for b in [1, 2, 4, 8, max_bs, *range(16, max_bs, 16)]})
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            if self.graph_direct_input:
                # Each graph captures different offsets in the same long-lived storage.
                input_ids, positions, slot_mapping, context_lens, _, block_tables = (
                    self.packed_decode_buf.prepare_capture(bs)
                )
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = {"outputs": outputs}
        if not self.graph_direct_input:
            self.graph_vars.update(
                input_ids=input_ids,
                positions=positions,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                block_tables=block_tables,
            )
