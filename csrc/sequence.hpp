#pragma once

#include <vector>
#include <stdexcept>

struct SamplingScalars {
    double temperature = 1.0;
    int max_tokens = 64;
    bool ignore_eos = false;
    int n = 1;
};

enum class SequenceStatus {
    WAITING = 1,
    RUNNING,
    FINISHED_STOPPED,
    FINISHED_LENGTH_CAPPED,
    FINISHED_ABORTED,
    FINISHED_IGNORED,
    FINISHED_PREEMPTED
};

struct Sequence {
    int seq_id = -1;
    double arrival_time = 0;
    int num_preemptions = 0;

    SamplingScalars sampling;

    std::vector<int> token_ids;
    int num_prompt_tokens;

    std::vector<double> token_times;

    SequenceStatus status = SequenceStatus::WAITING;

    std::vector<int> block_table;

    int num_cached_tokens = 0;
    int num_scheduled_tokens = 0;
    int total_inflight_tokens = 0;

    bool is_prefill = true;

    Sequence(
        const std::vector<int>& ids,
        SamplingScalars params
    )
        : sampling(params),
          token_ids(ids),
          num_prompt_tokens(int(ids.size())) {
        if (ids.empty()) {
            throw std::invalid_argument("empty prompt");
        }
    }

    int num_completion_tokens() const {
        return int(token_ids.size()) - num_prompt_tokens;
    }

    void append_token(int id, double now) {
        token_ids.push_back(id);
        token_times.push_back(now);
    }

    bool is_finished() const {
        return status >= SequenceStatus::FINISHED_STOPPED;
    }

    void reset_for_recompute() {
        num_cached_tokens = 0;
        num_scheduled_tokens = 0;
        total_inflight_tokens = 0;
        is_prefill = true;
    }
};
