#pragma once

#include <vector>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include "prefix_cache.hpp"

class Blocks {
private:
    struct Node {
        int prev = 0;
        int next = 0;
        int refs = 0;
    };

    std::vector<Node> nodes;

    int free_count = 0;

    Node& node(int id) {
        if (id < 0 || id >= capacity()) {
            throw std::out_of_range("block id");
        }

        return nodes[id + 1];
    }

    void push_back(int i) {
        int tail = nodes[0].prev;

        nodes[i].prev = tail;
        nodes[i].next = 0;

        nodes[tail].next = i;
        nodes[0].prev = i;

        ++free_count;
    }

public:
    explicit Blocks(int n) {
        if (n < 0) {
            throw std::invalid_argument("capacity");
        }

        nodes.resize(size_t(n) + 1);

        for (int id = 0; id < n; ++id) {
            push_back(id + 1);
        }
    }

    int capacity() const {
        return int(nodes.size() - 1);
    }

    int available() const {
        return free_count;
    }

    int refs(int id) {
        return node(id).refs;
    }

    void acquire(int id) {
        auto& b = node(id);

        if (b.refs == 0) {
            nodes[b.prev].next = b.next;
            nodes[b.next].prev = b.prev;

            b.prev = 0;
            b.next = 0;

            --free_count;
        }

        ++b.refs;
    }

    int allocate() {
        if (!free_count) {
            throw std::runtime_error(
                "no free blocks"
            );
        }

        int id = nodes[0].next - 1;

        acquire(id);

        return id;
    }

    void release(int id) {
        auto& b = node(id);

        if (!b.refs) {
            throw std::logic_error(
                "double release"
            );
        }

        if (--b.refs == 0) {
            push_back(id + 1);
        }
    }
};

enum class AllocStatus {
    OK,
    LATER,
    NEVER
};

struct Admission {
    AllocStatus status;
    int cached;
    int needed;
};

inline Admission check_capacity(
    Blocks& blocks,
    int total,
    const std::vector<int>& hits
) {
    if (total <= 0 ||
        hits.size() >= static_cast<size_t>(total)) {
        throw std::invalid_argument(
            "invalid prefix length"
        );
    }

    if (total >= blocks.capacity()) {
        return {
            AllocStatus::NEVER,
            0,
            total
        };
    }

    int needed = total;

    for (int id : hits) {
        if (blocks.refs(id) > 0) {
            --needed;
        }
    }

    auto status = needed <= blocks.available()
        ? AllocStatus::OK
        : AllocStatus::LATER;

    return {
        status,
        static_cast<int>(hits.size()),
        needed
    };
}

class BlockManager {
private:
    Blocks blocks;
    PrefixCache cache;

    int size;

    int total(const Sequence& s) const {
        int n = int(s.token_ids.size())
              + s.total_inflight_tokens;

        return (n + size - 1) / size;
    }

    int fresh() {
        int id = blocks.allocate();

        cache.erase(id);

        return id;
    }

public:
    BlockManager(int count, int block_size)
        : blocks(count),
          cache(count, block_size),
          size(block_size) {}

    int available() const {
        return blocks.available();
    }

    int capacity() const { return blocks.capacity(); }

    Admission allocate(Sequence& s) {
        auto plan = plan_allocation(s);
        if (plan.admission.status == AllocStatus::OK) commit(plan);
        return plan.admission;
    }

private:
    friend class Scheduler;
    // 只在本次准入决策内使用。查询与提交之间不能修改物理块或缓存索引。
    struct AllocationPlan {
        Sequence& seq;
        int count;
        std::vector<int> hits;
        Admission admission;
    };

    AllocationPlan plan_allocation(Sequence& s) {
        if (!s.block_table.empty()) throw std::logic_error("already allocated");
        int n = total(s);
        if (n >= capacity()) return {s, n, {}, {AllocStatus::NEVER, 0, n}};
        auto hits = cache.lookup(s);
        auto admission = check_capacity(blocks, n, hits);
        return {s, n, std::move(hits), admission};
    }

    void commit(const AllocationPlan& plan) {
        auto& table = plan.seq.block_table;
        if (!table.empty() || plan.admission.status != AllocStatus::OK)
            throw std::logic_error("invalid allocation plan");
        table.reserve(plan.count);
        // 先保护命中的空闲块，防止 fresh() 覆盖尚未引用的前缀。
        for (int id : plan.hits) {
            blocks.acquire(id);
            table.push_back(id);
        }
        while (int(table.size()) < plan.count) table.push_back(fresh());
        plan.seq.num_cached_tokens = plan.admission.cached * size;
    }

public:
    void deallocate(Sequence& s) {
        auto& t = s.block_table;

        for (
            auto it = t.rbegin();
            it != t.rend();
            ++it
        ) {
            blocks.release(*it);
        }

        t.clear();

        s.num_cached_tokens = 0;
    }

    bool try_append(Sequence& s) {
        auto& t = s.block_table;

        int missing = total(s) - int(t.size());

        if (missing == 0) {
            return true;
        }

        if (missing != 1) {
            throw std::logic_error(
                "invalid decode step"
            );
        }

        if (!blocks.available()) {
            return false;
        }

        t.reserve(t.size() + 1);

        t.push_back(fresh());

        return true;
    }

    void hash_blocks(const Sequence& s) {
        int start = s.num_cached_tokens / size;

        int end = (
            s.num_cached_tokens
            + s.num_scheduled_tokens
        ) / size;

        if (start == end) {
            return;
        }

        if (
            end > int(s.token_ids.size()) / size ||
            end > int(s.block_table.size())
        ) {
            throw std::logic_error(
                "invalid completed range"
            );
        }

        Prefix prev;

        if (start > 0) {
            prev = cache.hash_of(
                s.block_table.at(start - 1)
            );

            if (!prev) {
                throw std::logic_error(
                    "missing prefix"
                );
            }
        }

        for (int i = start; i < end; ++i) {
            prev = cache.publish(
                s.block_table.at(i),
                prev,
                s.token_ids.data() + i * size
            );
        }
    }

    using Copies = std::vector<std::pair<int, int>>;

    int refs(int id) {
        return blocks.refs(id);
    }

    Sequence fork_child(const Sequence& parent) {
        int n = parent.num_prompt_tokens;

        auto p = parent.sampling;

        // Child 不再递归 Fork
        p.n = 1;

        // 只继承原始 Prompt
        Sequence child(
            std::vector<int>(
                parent.token_ids.begin(),
                parent.token_ids.begin() + n
            ),
            p
        );

        // 保留最后一个 Prompt Token 重新计算
        child.num_cached_tokens = std::min(
            parent.num_cached_tokens,
            n - 1
        );

        // 复制逻辑 Block Table
        child.arrival_time = parent.arrival_time;
        child.block_table = parent.block_table;

        // 共享物理 KV Block
        for (int id : child.block_table) {
            blocks.acquire(id);
        }

        return child;
    }

    bool prepare_child(
        Sequence& child,
        Copies& copies
    ) {
        auto& t = child.block_table;

        int i = child.num_cached_tokens / size;
        int offset = child.num_cached_tokens % size;

        int src = t.at(i);

        // 仍然存在多个共享者
        if (blocks.refs(src) > 1) {

            // 当前无法执行 COW
            if (!blocks.available()) {
                return false;
            }

            if (offset) {
                copies.reserve(copies.size() + 1);
            }

            // 申请新的物理 Block
            int dst = fresh();

            // 需要保留当前 Block 的历史 KV
            if (offset) {
                copies.emplace_back(src, dst);
            }

            // 更新逻辑到物理的映射
            t[i] = dst;

            // 释放 Child 对旧 Block 的引用
            blocks.release(src);
        }

        // 释放后续不再需要的 Block
        for (
            int j = i + 1;
            j < int(t.size());
            ++j
        ) {
            blocks.release(t[j]);
        }

        t.resize(i + 1);

        return true;
    }
};
