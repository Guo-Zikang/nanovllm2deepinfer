"""Pre-captured paged varlen backbone. LM head uses the original context."""
import torch

from nanovllm.utils.context import get_context, reset_context, set_context


class VarlenGraphs:
    def __init__(self, runner):
        cfg = runner.config
        self.graphs = {}
        self.dummy = cfg.num_kvcache_blocks  # reserved page outside scheduler
        limit = cfg.max_model_len
        cap = cfg.mixed_token_budget if cfg.scheduler_policy == "sarathi" else cfg.max_num_batched_tokens
        budget = min(cap, limit, 4096)
        sizes = sorted({min(n, cfg.max_num_seqs) for n in (16, 64, 144, 256, 512)})
        width = (limit + runner.block_size - 1) // runner.block_size
        self.ids = torch.zeros(budget, dtype=torch.long)
        self.pos = torch.zeros_like(self.ids)
        self.slots = torch.full((budget,), -1, dtype=torch.int32)
        self.tables = torch.full((max(sizes), width), self.dummy, dtype=torch.int32)
        self.q = torch.zeros(max(sizes)+1, dtype=torch.int32)
        self.k = torch.zeros_like(self.q)
        self.hidden = torch.empty(budget, cfg.hf_config.hidden_size)
        pool = None
        tokens = {min(n, budget) for n in (128, 256, 512, 1024, 2048, 4096)}
        for t in sorted(tokens, reverse=True):
            self.q[1:].fill_(t)
            self.k[1:].fill_(t)
            for b in reversed(sizes):
                set_context(True, self.q[:b+1], self.k[:b+1], t, limit,
                            self.slots[:t], None, self.tables[:b])
                try:
                    runner.model(self.ids[:t], self.pos[:t])
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool):
                        self.hidden[:t].copy_(runner.model(self.ids[:t], self.pos[:t]))
                    if pool is None:
                        pool = graph.pool()
                    self.graphs[t, b] = graph
                finally:
                    reset_context()

    def bucket(self, n, rows):
        # A nonempty token tail needs at least one extra sequence.
        return min(((t, b) for t, b in self.graphs
                   if n <= t <= 2*n and rows + int(t > n) <= b), default=None)

    def replay(self, ids, positions, key):
        c = get_context()
        n, rows = len(ids), len(c.cu_seqlens_q)-1
        t, b = key
        self.ids[:n].copy_(ids)
        self.pos[:n].copy_(positions)
        self.ids[n:t].zero_()
        self.pos[n:t].zero_()
        self.slots[:n].copy_(c.slot_mapping)
        self.slots[n:t].fill_(-1)
        self.tables[:b].fill_(self.dummy)
        self.tables[:rows, :c.block_tables.size(1)].copy_(c.block_tables)
        self.q[:rows+1].copy_(c.cu_seqlens_q)
        self.k[:rows+1].copy_(c.cu_seqlens_k)
        if rows < b:
            self.q[rows+1:b+1].fill_(t)
            # Keep the cumulative KV length on device, avoiding .item() sync.
            self.k[rows+1:b+1].copy_(c.cu_seqlens_k[-1:] + (t-n))
        self.graphs[key].replay()
        return self.hidden[:n]
