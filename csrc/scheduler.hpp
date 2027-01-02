#pragma once

#include "block_manager.hpp"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <utility>
#include <unordered_map>

enum class PreemptionPolicy { Tail, Longest };

struct AlternateConfig {
    int max_seqs = 512;
    int token_budget = 16384;
    int interval = 70;
    double watermark = 0.9;
};

struct SarathiConfig {
    int max_seqs = 512;
    int token_budget = 16384;
    int mixed_token_budget = 1024;
    double watermark = 0.9;
};

struct BatchPlan {
    std::size_t n_decode = 0;
    // 只在当前步内借用 active 中的请求。
    std::vector<Sequence*> scheduled;
    std::vector<int> preempted;
    BlockManager::Copies clone_pairs;
};

class Scheduler {
    using Queue = std::deque<Sequence*>;
    using Owner = std::unique_ptr<Sequence>;
    friend struct SchedulerTest;
    friend struct DecodeTest;
    friend struct AlternateTest;
    int decode_step = 0;

    BlockManager bm;
    int max_len;
    int next_id = 0;
    std::unordered_map<int, Owner> active;
    // 队列只借用指针，所有权从 active 转移到 finished。
    Queue waiting, running, prompted;
    std::vector<Owner> finished;
    bool dirty = false;
    PreemptionPolicy policy;
    bool stop_preempted;
    bool needs_decode_sort = false;
    std::int64_t recomputed_tokens = 0;

    int enqueue(Owner owner, Queue& queue) {
        auto* s = owner.get();
        s->seq_id = next_id++;
        active.emplace(s->seq_id, std::move(owner));
        queue.push_back(s);
        return s->seq_id;
    }

    void finish(Sequence* s) {
        auto it = active.find(s->seq_id);
        if (it == active.end() || it->second.get() != s)
            throw std::logic_error("invalid sequence owner");
        finished.push_back(std::move(it->second));
        active.erase(it);
    }

    void drain(Queue& q) {
        for (auto n = q.size(); n > 0; --n) {
            auto* s = q.front();
            q.pop_front();
            if (!s->is_finished()) {
                q.push_back(s);
                continue;
            }
            finish(s);
        }
    }

    void admit_running(Sequence* s) {
        s->status = SequenceStatus::RUNNING;
        running.push_back(s);
        needs_decode_sort = true;
    }

    void preempt(Sequence* s, BatchPlan& plan) {
        ++s->num_preemptions;
        plan.preempted.push_back(s->seq_id);
        bm.deallocate(*s);
        if (stop_preempted) {
            s->status = SequenceStatus::FINISHED_PREEMPTED;
            finish(s);
            return;
        }
        recomputed_tokens += s->token_ids.size();
        s->reset_for_recompute();
        s->status = SequenceStatus::WAITING;
        waiting.push_front(s);
    }

    // 调用方先清理终态。并发上限和本步的 Decode 预算分开计算。
    BatchPlan decode(std::size_t limit, std::size_t max_seqs) {
        BatchPlan plan;
        while (!prompted.empty() && running.size() < max_seqs) {
            auto* child = prompted.front();
            if (!bm.prepare_child(*child, plan.clone_pairs)) break;
            prompted.pop_front();
            admit_running(child);
        }
        const bool longest = policy == PreemptionPolicy::Longest;
        if (longest && needs_decode_sort) {
            std::stable_sort(running.begin(), running.end(), [](auto* a, auto* b) {
                return a->num_completion_tokens() < b->num_completion_tokens();
            });
        }

        auto& batch = plan.scheduled;
        batch.reserve(std::min(limit, running.size()));
        while (!running.empty() && batch.size() < limit) {
            auto* s = running.front();
            running.pop_front();
            while (!bm.try_append(*s)) {
                if (running.empty()) {
                    preempt(s, plan);
                    s = nullptr;
                    break;
                }
                auto* victim = running.back();
                running.pop_back();
                preempt(victim, plan);
            }
            if (!s) continue;
            s->num_scheduled_tokens = 1;
            s->is_prefill = false;
            batch.push_back(s);
        }
        // 全批 Decode 时输出长度一起增长，下一步可保留原有排序。
        needs_decode_sort = !longest || !running.empty();
        running.insert(longest ? running.end() : running.begin(),
                       batch.begin(), batch.end());
        plan.n_decode = batch.size();
        return plan;
    }

    bool want_prefill(const AlternateConfig& cfg) const {
        if (waiting.empty()) return false;
        if (running.empty()) return true;
        if (decode_step % cfg.interval != 0) return false;
        return 1.0 - double(bm.available()) / bm.capacity() <= cfg.watermark;
    }

    // 只对尚未分配块表的新请求检查准入，续算已有分块时跳过。
    template<class AllowNew>
    void append_prefill(BatchPlan& plan, int remaining, std::size_t max_seqs,
                        AllowNew allow_new) {
        while (!waiting.empty() && remaining > 0 &&
               plan.scheduled.size() < max_seqs) {
            auto* s = waiting.front();
            if (s->block_table.empty()) {
                if (!allow_new()) break;
                auto allocation = bm.plan_allocation(*s);
                const auto& a = allocation.admission;
                if (a.status == AllocStatus::NEVER) {
                    waiting.pop_front();
                    s->status = SequenceStatus::FINISHED_IGNORED;
                    finish(s);
                    continue;
                }
                if (a.status == AllocStatus::LATER) break;
                bm.commit(allocation);
            }
            const int needed = int(s->token_ids.size()) - s->num_cached_tokens;
            s->is_prefill = true;
            s->num_scheduled_tokens = std::min(needed, remaining);
            remaining -= s->num_scheduled_tokens;
            plan.scheduled.push_back(s);
            if (s->num_scheduled_tokens < needed) break;
            waiting.pop_front();
            admit_running(s);
        }
    }

    void unblock_prompted(BatchPlan& plan) {
        if (plan.scheduled.empty() && running.empty() && finished.empty()) {
            while (!prompted.empty() && !bm.available()) {
                auto* victim = prompted.back();
                prompted.pop_back();
                preempt(victim, plan);
            }
        }
    }

public:
    bool is_finished() const { return active.empty() && finished.empty(); }
    std::size_t waiting_size() const { return waiting.size(); }
    std::size_t running_size() const { return running.size(); }
    double kv_usage() const { return 1. - double(bm.available()) / bm.capacity(); }
    std::int64_t take_recomputed() { return std::exchange(recomputed_tokens, 0); }

    BatchPlan schedule_alternate(const AlternateConfig& cfg) {
        if (cfg.max_seqs <= 0 || cfg.token_budget <= 0 || cfg.interval <= 0 ||
            !(cfg.watermark >= 0 && cfg.watermark <= 1))
            throw std::invalid_argument("invalid alternate config");
        remove_finished();
        BatchPlan plan;
        int remaining = cfg.token_budget;
        const bool allow_new = want_prefill(cfg);
        append_prefill(plan, remaining, cfg.max_seqs, [allow_new] { return allow_new; });
        if (!plan.scheduled.empty()) {
            decode_step = 0;
            return plan;
        }
        plan = decode(cfg.max_seqs, cfg.max_seqs);
        if (plan.n_decode) ++decode_step;
        unblock_prompted(plan);
        return plan;
    }

    BatchPlan schedule_sarathi(const SarathiConfig& cfg) {
        if (cfg.max_seqs <= 0 || cfg.token_budget <= 0 || cfg.mixed_token_budget <= 0 ||
            !(cfg.watermark >= 0 && cfg.watermark <= 1))
            throw std::invalid_argument("invalid Sarathi config");
        remove_finished();
        const int budget = std::min(cfg.token_budget, cfg.mixed_token_budget);
        const auto max_seqs = std::size_t(cfg.max_seqs);

        // 抢占会把请求推到队首。先暂存未完成的分块，避免被抢占请求挡住。
        Sequence* pending = nullptr;
        if (!waiting.empty() && !waiting.front()->block_table.empty()) {
            pending = waiting.front();
            waiting.pop_front();
        }
        auto plan = decode(std::min(budget, cfg.max_seqs), max_seqs);
        if (pending) waiting.push_front(pending);

        append_prefill(plan, budget - int(plan.n_decode), max_seqs, [&] {
            if (!plan.preempted.empty() || running.size() >= max_seqs) return false;
            // 每接纳一个新请求，KV 占用都可能改变。
            return running.empty() ||
                   1.0 - double(bm.available()) / bm.capacity() <= cfg.watermark;
        });
        unblock_prompted(plan);
        return plan;
    }

    Scheduler(int count, int size, int limit,
              PreemptionPolicy policy = PreemptionPolicy::Longest, bool stop = false)
        : bm(count, size), max_len(limit), policy(policy), stop_preempted(stop) {}

    int add(const std::vector<int>& ids, SamplingScalars p, double arrival) {
        auto owner = std::make_unique<Sequence>(ids, p);
        owner->arrival_time = arrival;
        if (owner->num_prompt_tokens >= max_len) {
            owner->status = SequenceStatus::FINISHED_IGNORED;
            dirty = true;
        }
        return enqueue(std::move(owner), waiting);
    }

    // 在下次调度前消费本步计划。now 使用与 arrival_time 一致的时钟。
    int postprocess(const BatchPlan& plan, const std::vector<int>& tokens,
                    int eos, double now) {
        if (plan.n_decode > plan.scheduled.size() || tokens.size() != plan.scheduled.size())
            throw std::invalid_argument("invalid batch or sampled token count");

        int outputs = 0;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            auto& s = *plan.scheduled[i];
            if (s.is_finished()) continue;  // 调度后取消的请求不再写入结果
            const bool is_decode = i < plan.n_decode;

            // hash_blocks 需要本步开始前的 cached 和本步长度。
            bm.hash_blocks(s);
            s.num_cached_tokens += s.num_scheduled_tokens;
            s.num_scheduled_tokens = 0;
            if (!is_decode && s.num_cached_tokens < int(s.token_ids.size())) continue;

            s.append_token(tokens[i], now);
            ++outputs;
            // 即使 Parent 首次采样到了 EOS，其余分支仍需独立采样。
            if (!is_decode && s.num_completion_tokens() == 1) {
                for (int j = 1; j < s.sampling.n; ++j)
                    enqueue(std::make_unique<Sequence>(bm.fork_child(s)), prompted);
            }

            if (!s.sampling.ignore_eos && tokens[i] == eos)
                s.status = SequenceStatus::FINISHED_STOPPED;
            else if (s.num_completion_tokens() >= s.sampling.max_tokens ||
                     int(s.token_ids.size()) >= max_len)
                s.status = SequenceStatus::FINISHED_LENGTH_CAPPED;
            else
                continue;
            dirty = true;
        }
        return outputs;
    }

    void abort(int id) {
        auto it = active.find(id);
        if (it == active.end() || it->second->is_finished()) return;
        it->second->status = SequenceStatus::FINISHED_ABORTED;
        dirty = true;
    }

    void remove_finished() {
        if (!dirty) return;
        drain(running);
        drain(waiting);
        drain(prompted);
        dirty = false;
    }

    // 调用前必须确认本轮计算已不再使用这些请求和 KV Block。
    std::vector<Sequence> take_finished() {
        std::vector<Sequence> out;
        out.reserve(finished.size());
        for (auto& s : finished) {
            if (!s->block_table.empty()) bm.deallocate(*s);
            out.push_back(std::move(*s));
        }
        finished.clear();
        return out;
    }
};
