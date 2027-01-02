#include "../csrc/scheduler.hpp"
#include <cassert>
#include <iostream>

void test_lifecycle() {
    Scheduler s(16, 256, 4);
    int a = s.add({1, 2}, {}, 1.0);
    int b = s.add({1, 2, 3, 4}, {}, 2.0);
    assert(a == 0 && b == 1);
    s.abort(b);  // 已拒绝的请求保留原来的终态
    s.abort(a);
    s.abort(a);
    s.abort(999);
    s.remove_finished();
    s.remove_finished();
    auto out = s.take_finished();
    assert(out.size() == 2);
    assert(out[0].seq_id == a && out[0].status == SequenceStatus::FINISHED_ABORTED);
    assert(out[1].seq_id == b && out[1].status == SequenceStatus::FINISHED_IGNORED);
    assert(out[1].arrival_time == 2.0 && out[1].num_preemptions == 0);
    assert(s.take_finished().empty());

    for (int i = 0; i < 4096; ++i)
        s.abort(s.add({7}, {}, 3.0));
    s.remove_finished();
    auto batch = s.take_finished();
    assert(batch.size() == 4096);
    for (int i = 0; i < 4096; ++i) assert(batch[i].seq_id == i + 2);
    assert(out[0].token_ids[1] == 2);
}

// 在 B2 调度路径接入前，直接构造一个持有共享 KV 的运行中请求。
struct SchedulerTest {
    static void test_shared_blocks() {
        Scheduler s(8, 256, 1024);
        int a = s.add(std::vector<int>(600, 7), {1., 64, false, 2}, 1.);
        auto* parent = s.waiting.front();
        s.waiting.pop_front();
        s.running.push_back(parent);
        parent->status = SequenceStatus::RUNNING;
        auto result = s.bm.allocate(*parent);
        assert(result.status == AllocStatus::OK);
        parent->num_cached_tokens = 600;
        parent->append_token(42, 1.1);
        auto child = std::make_unique<Sequence>(s.bm.fork_child(*parent));
        int b = s.enqueue(std::move(child), s.prompted);
        int x = s.add({3}, {}, 2.);
        int y = s.add({4}, {}, 3.);
        int z = s.add({5}, {}, 4.);

        s.abort(b);
        s.abort(y);
        s.abort(a);
        s.remove_finished();
        assert(s.waiting.size() == 2 && s.active.size() == 2);
        assert(s.waiting.front()->seq_id == x && s.waiting.back()->seq_id == z);
        assert(s.bm.available() == 5 && s.bm.refs(0) == 2);
        auto out = s.take_finished();
        assert(s.bm.available() == 8 && out.size() == 3);
        assert(out[0].seq_id == a && out[1].seq_id == y && out[2].seq_id == b);
        assert(out[0].token_ids.back() == 42 && out[0].token_times.front() == 1.1);
        assert(out[2].arrival_time == 1. && out[2].num_completion_tokens() == 0);
        for (const auto& seq : out) assert(seq.block_table.empty());
    }
};

int main() {
    test_lifecycle();
    SchedulerTest::test_shared_blocks();
    std::cout << "Scheduler B1 PASS\n";
}
