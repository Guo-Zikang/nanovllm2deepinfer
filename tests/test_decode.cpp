#include "../csrc/scheduler.hpp"
#include <cassert>
#include <iostream>
#include <string>

struct DecodeTest {
    // 模拟上一步刚生成一个 Token，KV 只计算到倒数第二个位置。
    static Sequence* load(Scheduler& s, int length, int output) {
        s.add(std::vector<int>(length - output, 7), {}, 1.);
        auto* p = s.waiting.front();
        s.waiting.pop_front();
        for (int i = 1; i < output; ++i) p->append_token(8, 2.);
        auto a = s.bm.allocate(*p);
        assert(a.status == AllocStatus::OK);
        p->num_cached_tokens = length - 1;
        p->append_token(9, 3.);
        s.admit_running(p);
        return p;
    }

    static void trace(Scheduler& s, int limit) {
        s.remove_finished();
        auto plan = s.decode(limit, 8);
        auto ids = [](const auto& q) {
            for (auto& p : q) std::cout << p->seq_id << ',';
            std::cout << '|';
        };
        ids(plan.scheduled);
        for (int id : plan.preempted) std::cout << id << ',';
        std::cout << '|';
        ids(s.running);
        ids(s.waiting);
        ids(s.finished);
        std::cout << s.bm.available() << '|' << s.recomputed_tokens << '\n';
        for (auto* p : plan.scheduled) {
            assert(!p->is_prefill && p->num_scheduled_tokens == 1);
            ++p->num_cached_tokens;
            p->num_scheduled_tokens = 0;
            p->append_token(9, 4.);
        }
    }

    static void pressure(bool stop) {
        Scheduler s(11, 256, 4096, PreemptionPolicy::Longest, stop);
        load(s, 513, 100);
        load(s, 400, 120);
        load(s, 769, 200);
        auto* d = load(s, 900, 300);
        auto plan = s.decode(8, 8);
        assert(plan.scheduled.size() == 3 && plan.preempted == std::vector<int>{3});
        assert(s.bm.available() == 2 && d->num_preemptions == 1);
        assert(d->block_table.empty() && d->num_completion_tokens() == 300);
        if (stop) {
            assert(!s.active.count(3) && s.recomputed_tokens == 0);
            auto out = s.take_finished();
            assert(out.size() == 1 && out[0].status == SequenceStatus::FINISHED_PREEMPTED);
        } else {
            assert(s.active.at(3).get() == d && s.waiting.front() == d);
            assert(d->status == SequenceStatus::WAITING && d->is_prefill);
            assert(d->num_cached_tokens == 0 && s.recomputed_tokens == 900);
        }
    }

    static void edges() {
        Scheduler s(2, 256, 4096, PreemptionPolicy::Tail);
        load(s, 257, 1);
        load(s, 257, 2);
        auto plan = s.decode(8, 8);
        assert(plan.scheduled.size() == 1 && plan.scheduled[0]->seq_id == 0);
        assert(plan.preempted == std::vector<int>{1});
        // 当前步已安排的请求不可再抢占，最后一个请求只能抢占自己。
        Scheduler t(2, 256, 4096);
        load(t, 10, 1);
        load(t, 257, 2);
        auto last = t.decode(8, 8);
        assert(last.preempted == std::vector<int>{1} && t.bm.available() == 1);

        Scheduler f(6, 256, 4096);
        auto* p = load(f, 601, 1);
        auto child = std::make_unique<Sequence>(f.bm.fork_child(*p));
        f.enqueue(std::move(child), f.prompted);
        auto fork = f.decode(2, 2);
        assert(fork.clone_pairs == BlockManager::Copies({{2, 3}}));
        assert(fork.scheduled.front()->seq_id == 1 && f.prompted.empty());
    }
};

int main(int argc, char** argv) {
    DecodeTest::pressure(false);
    DecodeTest::pressure(true);
    DecodeTest::edges();
    if (argc == 2 && std::string(argv[1]) == "--trace") {
        for (auto policy : {PreemptionPolicy::Tail, PreemptionPolicy::Longest})
            for (bool stop : {false, true}) {
                Scheduler s(11, 256, 4096, policy, stop);
                DecodeTest::load(s, 900, 300);
                DecodeTest::load(s, 513, 100);
                DecodeTest::load(s, 400, 100);
                DecodeTest::load(s, 769, 200);
                for (int limit : {2, 1, 8, 8}) DecodeTest::trace(s, limit);
            }
    } else std::cout << "Scheduler B2 PASS\n";
}
