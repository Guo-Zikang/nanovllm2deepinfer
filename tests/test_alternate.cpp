#include "../csrc/scheduler.hpp"
#include <cassert>
#include <iostream>
#include <string>

struct AlternateTest {
    // 固定返回一个非 EOS Token，独立于尚未接入的采样器。
    static void complete(Scheduler& s, const BatchPlan& plan) {
        s.postprocess(plan, std::vector<int>(plan.scheduled.size(), 42), 0, 1.);
    }

    static void check() {
        Scheduler s(4, 256, 4096);
        AlternateConfig cfg{8, 512, 70, 0.9};
        s.add(std::vector<int>(256, 1), {}, 0);
        s.add(std::vector<int>(700, 2), {}, 0);
        auto first = s.schedule_alternate(cfg);
        assert(first.n_decode == 0 && first.scheduled.size() == 2);
        auto* child = first.scheduled.back();
        assert(child->num_scheduled_tokens == 256 && s.bm.available() == 0);
        auto table = child->block_table;
        complete(s, first);
        assert(!child->num_completion_tokens() && !s.want_prefill(cfg));
        auto next = s.schedule_alternate(cfg);
        assert(next.scheduled.size() == 1 && next.scheduled.front() == child);
        assert(child->block_table == table && child->num_scheduled_tokens == 444);
        complete(s, next);
        assert(child->num_completion_tokens() == 1);

        // 7 个命中中 5 个在用、2 个空闲，需消耗 3 个空闲块。
        Scheduler p(12, 256, 4096);
        p.add(std::vector<int>(2048, 3), {}, 0);
        complete(p, p.schedule_alternate({8, 2048, 1, 1.}));
        p.add(std::vector<int>(1281, 3), {}, 0);
        complete(p, p.schedule_alternate({8, 512, 1, 1.}));
        p.abort(0);
        p.remove_finished();
        p.take_finished();
        auto before = p.bm.available();
        p.add(std::vector<int>(2048, 3), {}, 0);
        auto hit = p.schedule_alternate({8, 512, 1, 1.});
        assert(hit.n_decode == 0 && hit.scheduled.size() == 1);
        assert(hit.scheduled.front()->num_cached_tokens == 1792);
        assert(hit.scheduled.front()->num_scheduled_tokens == 256);
        assert(before - p.bm.available() == 3);
    }

    static void check_sarathi() {
        Scheduler s(10, 256, 4096);
        SarathiConfig cfg{8, 512, 1024, 1.};
        s.add({1}, {}, 0);
        complete(s, s.schedule_sarathi(cfg));
        s.add(std::vector<int>(512, 2), {}, 1);
        auto mixed = s.schedule_sarathi(cfg);
        assert(mixed.n_decode == 1 && mixed.scheduled.size() == 2);
        assert(mixed.scheduled[1]->num_scheduled_tokens == 511);
        complete(s, mixed);
        auto last = s.schedule_sarathi(cfg);
        assert(last.n_decode == 1 && last.scheduled.size() == 2);
        assert(last.scheduled[1]->num_scheduled_tokens == 1);
        assert(!last.scheduled[0]->is_prefill && last.scheduled[1]->is_prefill);

        // 1 个满块的 Decode 请求 + 已占 3 块的分块请求。Decode 被抢占时
        // 继续完成后者，不在同一步重新接纳刚被抢占的请求。
        Scheduler t(4, 256, 4096);
        t.add(std::vector<int>(256, 1), {}, 0);
        t.add(std::vector<int>(700, 2), {}, 0);
        complete(t, t.schedule_sarathi(cfg));
        auto resumed = t.schedule_sarathi(cfg);
        assert(resumed.preempted == std::vector<int>{0});
        assert(resumed.n_decode == 0 && resumed.scheduled.size() == 1);
        assert(resumed.scheduled.front()->seq_id == 1);
        assert(resumed.scheduled.front()->num_scheduled_tokens == 444);
        assert(t.waiting.front()->seq_id == 0 && t.bm.available() == 1);

        // 解答上一轮的 256 并发场景，三个请求需要追加一个块。
        Scheduler u(261, 256, 4096);
        for (int i = 0; i < 256; ++i)
            u.add(std::vector<int>(i < 3 ? 256 : 1, i + 1), {}, 0);
        SarathiConfig full{512, 16384, 1024, 1.};
        complete(u, u.schedule_sarathi(full));
        assert(u.bm.available() == 5);
        u.add(std::vector<int>(1536, 900), {}, 1);
        auto blocked = u.schedule_sarathi(full);
        assert(blocked.n_decode == 256 && blocked.scheduled.size() == 256);
        assert(u.bm.available() == 2 && u.waiting.front()->block_table.empty());
    }

    static void trace(bool sarathi) {
        int count, steps;
        AlternateConfig cfg;
        int policy_arg;
        while (std::cin >> count >> steps >> cfg.max_seqs >> cfg.token_budget
                        >> policy_arg >> cfg.watermark) {
            Scheduler s(count, 256, 8192);
            for (int step = 0; step < steps; ++step) {
                int arrivals;
                std::cin >> arrivals;
                for (int i = 0; i < arrivals; ++i) {
                    int n, token;
                    std::cin >> n >> token;
                    s.add(std::vector<int>(n, token), {1., 1024, true, 1}, step);
                }
                auto plan = sarathi
                    ? s.schedule_sarathi({cfg.max_seqs, cfg.token_budget, policy_arg, cfg.watermark})
                    : s.schedule_alternate({cfg.max_seqs, cfg.token_budget, policy_arg, cfg.watermark});
                std::cout << plan.n_decode << '|' << s.decode_step << '|' << s.bm.available();
                for (auto* q : plan.scheduled) {
                    std::cout << ' ' << q->seq_id << ':' << q->num_cached_tokens
                              << ':' << q->num_scheduled_tokens << ':';
                    for (int id : q->block_table) std::cout << id << ',';
                }
                auto ids = [](auto& queue) {
                    std::cout << '|';
                    for (auto& q : queue) std::cout << q->seq_id << ',';
                };
                ids(s.waiting);
                ids(s.running);
                ids(s.finished);
                std::cout << '|';
                for (auto id : plan.preempted) std::cout << id << ',';
                std::vector<int> samples;
                for (auto* q : plan.scheduled) samples.push_back(42 + q->seq_id + step);
                int outputs = s.postprocess(plan, samples, 0, step + 0.5);
                std::cout << '|' << outputs;
                for (auto* q : plan.scheduled)
                    std::cout << ' ' << q->num_cached_tokens << ':' << q->num_scheduled_tokens
                              << ':' << q->num_completion_tokens() << ':' << q->token_ids.back()
                              << ':' << q->token_times.size() << ':' << int(q->status);
                std::cout << '\n';
                s.take_finished();
            }
        }
    }
};

int main(int argc, char** argv) {
    AlternateTest::check();
    AlternateTest::check_sarathi();
    if (argc == 2 && std::string(argv[1]) == "--trace") AlternateTest::trace(false);
    else if (argc == 2 && std::string(argv[1]) == "--sarathi") AlternateTest::trace(true);
    else std::cout << "Alternate + Sarathi Fixed PASS\n";
}
