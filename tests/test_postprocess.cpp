#include "../csrc/scheduler.hpp"
#include <cassert>
#include <iostream>

using Status = SequenceStatus;

static void mixed_and_fork() {
    Scheduler s(64, 256, 8192);
    s.add(std::vector<int>(500, 1), {}, 0.);
    s.add(std::vector<int>(1024, 2), {}, 0.);
    s.add(std::vector<int>(2048, 3), {1., 64, false, 4}, 0.25);
    s.add(std::vector<int>(4096, 4), {}, 0.);
    auto first = s.schedule_sarathi({8, 4096, 2548, 1.});
    int outputs = s.postprocess(first, {8, 9, 10}, 0, 1.);
    assert(outputs == 2);
    auto step = s.schedule_sarathi({8, 4096, 1538, 1.});
    assert(step.n_decode == 2 && step.scheduled.size() == 4);
    outputs = s.postprocess(step, {100, 200, 300, 400}, 0, 2.);
    assert(outputs == 3);
    const int cached[] = {501, 1025, 2048, 512};
    for (int i = 0; i < 4; ++i) {
        auto& q = *step.scheduled[i];
        assert(q.num_cached_tokens == cached[i] && q.num_scheduled_tokens == 0);
        if (i == 3) {
            assert(q.token_ids.size() == 4096 && q.token_times.empty());
        } else {
            assert(int(q.token_ids.size()) == cached[i] + 1);
            assert(q.token_ids.back() == (i + 1) * 100 && q.token_times.back() == 2.);
        }
    }
    auto next = s.schedule_sarathi({8, 4096, 1538, 1.});
    assert(next.n_decode == 6 && next.clone_pairs.size() == 3);
    for (int i = 0; i < 3; ++i) {
        auto* child = next.scheduled[i];
        assert(child->seq_id == 4+i && child->sampling.n == 1);
        assert(child->token_ids.size() == 2048 && child->num_cached_tokens == 2047);
        assert(child->arrival_time == 0.25 && child->token_times.empty());
    }
}

static void eos_and_abort() {
    Scheduler s(16, 256, 6);
    s.add({1}, {1., 1, false, 2}, 0.);
    s.add({2}, {1., 1, true, 1}, 0.);
    s.add({3, 3, 3, 3, 3}, {}, 0.);
    int cancelled = s.add({4}, {}, 0.);
    auto plan = s.schedule_alternate({});
    s.abort(cancelled);
    try {
        s.postprocess(plan, {0}, 0, 1.);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(plan.scheduled.front()->token_times.empty());
    int outputs = s.postprocess(plan, {0, 0, 8, 9}, 0, 1.);
    assert(outputs == 3);
    s.remove_finished();
    auto out = s.take_finished();
    assert(out.size() == 4);
    assert(out[0].status == Status::FINISHED_STOPPED);
    assert(out[1].status == Status::FINISHED_LENGTH_CAPPED);
    assert(out[2].status == Status::FINISHED_LENGTH_CAPPED);
    assert(out[3].status == Status::FINISHED_ABORTED && out[3].token_times.empty());
    auto next = s.schedule_alternate({});
    assert(next.n_decode == 1 && next.clone_pairs.empty());
    outputs = s.postprocess(next, {11}, 0, 2.);
    assert(outputs == 1);
    s.remove_finished();
    auto child = s.take_finished();
    assert(child.size() == 1 && child[0].seq_id == 4);
    assert(child[0].token_ids == std::vector<int>({1, 11}));
}

int main() {
    mixed_and_fork();
    eos_and_abort();
    std::cout << "Postprocess PASS\n";
}
