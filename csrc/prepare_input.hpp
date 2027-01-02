#pragma once

#include "scheduler.hpp"
#include <cstring>
#include <limits>

// 与 PackedDecodeBuffer.prepare 的六个连续区段对应。只借用本次调用的内存。
struct DecodeLayout {
    std::size_t rows, width, bytes;
};

inline DecodeLayout fill_decode(const BatchPlan& plan, int block_size,
                                unsigned char* raw, std::size_t capacity,
                                int graph_rows, int max_blocks) {
    static_assert(sizeof(int) == 4 && sizeof(float) == 4);
    const auto bs = plan.scheduled.size();
    if (!bs || plan.n_decode != bs)
        throw std::invalid_argument("expected a nonempty pure decode batch");
    if (graph_rows < 0 || (graph_rows && std::size_t(graph_rows) < bs) ||
        max_blocks <= 0 || block_size <= 0)
        throw std::invalid_argument("invalid decode layout");

    const auto rows = graph_rows ? std::size_t(graph_rows) : bs;
    std::size_t width = graph_rows ? max_blocks : 0;
    for (auto* s : plan.scheduled) {
        const auto n = s->token_ids.size();
        const auto pages = s->block_table.size();
        if (!n || n > std::numeric_limits<int>::max() || !pages ||
            pages > std::size_t(max_blocks) || pages != 1 + (n - 1) / block_size)
            throw std::invalid_argument("invalid decode sequence or block table");
        width = std::max(width, pages);
    }
    const auto stride = 28 + 4 * width;
    if (!raw || rows > capacity / stride)
        throw std::invalid_argument("decode buffer too small");

    // 使用 memcpy 支持未对齐的字节视图，避免将 uint8 数组强转为其他类型。
    auto put = [raw](std::size_t offset, auto value) {
        std::memcpy(raw + offset, &value, sizeof(value));
    };
    auto* tables = raw + 28 * rows;
    std::memset(tables, graph_rows ? 0 : 0xff, 4 * rows * width);
    for (std::size_t i = 0; i < rows; ++i) {
        std::int64_t id = 0, pos = 0;
        int slot = -1, length = 0;
        float temp = 1.f;
        if (i < bs) {
            const auto& s = *plan.scheduled[i];
            id = s.token_ids.back();
            length = int(s.token_ids.size());
            pos = length - 1;
            temp = float(s.sampling.temperature);
            const auto address = std::int64_t(s.block_table.back()) * block_size + pos % block_size;
            if (address < 0 || address > std::numeric_limits<int>::max())
                throw std::overflow_error("invalid KV slot");
            slot = int(address);
            std::memcpy(tables + 4 * i * width, s.block_table.data(), 4 * s.block_table.size());
        }
        put(8 * i, id);
        put(8 * rows + 8 * i, pos);
        put(16 * rows + 4 * i, slot);
        put(20 * rows + 4 * i, length);
        put(24 * rows + 4 * i, temp);
    }
    return {rows, width, rows * stride};
}

// 实际 token 数决定前三段长度，后四段按请求数排列。图的 padding 交给 replay。
struct VarlenLayout {
    std::size_t tokens, rows, width, bytes;
    int max_q, max_k;
    bool has_history;
};

inline VarlenLayout fill_varlen(const BatchPlan& plan, int block_size,
                                 unsigned char* raw, std::size_t capacity) {
    const auto bs = plan.scheduled.size();
    if (plan.n_decode >= bs || block_size <= 0)
        throw std::invalid_argument("expected prefill or mixed batch");
    constexpr auto limit = std::numeric_limits<int>::max();
    std::size_t tokens = 0, width = 0;
    int max_q = 0, max_k = 0, total_k = 0;
    for (const auto* s : plan.scheduled) {
        int start = s->num_cached_tokens, q = s->num_scheduled_tokens;
        if (start < 0 || q <= 0 || start > limit - q ||
            std::size_t(start + q) > s->token_ids.size() ||
            std::size_t((start + q - 1) / block_size) >= s->block_table.size())
            throw std::invalid_argument("invalid scheduled token range");
        int k = start + q;
        if (total_k > limit - k) throw std::overflow_error("cu_seqlens_k overflow");
        total_k += k;
        tokens += q;
        max_q = std::max(max_q, q);
        max_k = std::max(max_k, k);
        width = std::max(width, s->block_table.size());
    }
    const auto q_off = 20 * tokens;
    const auto k_off = q_off + 4 * (bs + 1);
    const auto temp_off = k_off + 4 * (bs + 1);
    const auto table_off = temp_off + 4 * bs;
    if (!raw || table_off > capacity || width > (capacity - table_off) / (4 * bs))
        throw std::invalid_argument("varlen buffer too small");
    auto put = [raw](std::size_t off, auto x) { std::memcpy(raw + off, &x, sizeof(x)); };
    int cq = 0, ck = 0;
    put(q_off, cq);
    put(k_off, ck);
    std::memset(raw + table_off, 0xff, 4 * bs * width);
    for (std::size_t i = 0; i < bs; ++i) {
        const auto& s = *plan.scheduled[i];
        const int end = s.num_cached_tokens + s.num_scheduled_tokens;
        for (int pos = s.num_cached_tokens; pos < end; ++pos) {
            auto slot = std::int64_t(s.block_table[pos / block_size]) * block_size + pos % block_size;
            if (slot < 0 || slot > limit) throw std::overflow_error("invalid KV slot");
            put(8ull * cq, std::int64_t(s.token_ids[pos]));
            put(8 * tokens + 8ull * cq, std::int64_t(pos));
            put(16 * tokens + 4ull * cq, int(slot));
            ++cq;
        }
        ck += end;
        put(q_off + 4 * (i + 1), cq);
        put(k_off + 4 * (i + 1), ck);
        put(temp_off + 4 * i, float(s.sampling.temperature));
        std::memcpy(raw + table_off + 4 * i * width, s.block_table.data(), 4 * s.block_table.size());
    }
    return {tokens, bs, width, table_off + 4 * bs * width, max_q, max_k, ck > cq};
}
