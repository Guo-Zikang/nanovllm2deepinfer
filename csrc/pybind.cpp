#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sequence.hpp"
#include "prepare_input.hpp"
#include <optional>
#include <mutex>
#include <tuple>

namespace py = pybind11;

static SamplingScalars sampling_scalars(const py::object& p) {
    return {
        p.attr("temperature").cast<double>(),
        p.attr("max_tokens").cast<int>(),
        p.attr("ignore_eos").cast<bool>(),
        p.attr("n").cast<int>()
    };
}

// Python 只持有调度器，BatchPlan 中的裸指针不跨越接口。
struct BoundScheduler : Scheduler {
    int block_size;
    std::optional<BatchPlan> current;

    BoundScheduler(int count, int size, int limit, const std::string& policy, bool stop)
        : Scheduler(count, size, limit, policy == "tail" ? PreemptionPolicy::Tail
                                                       : PreemptionPolicy::Longest, stop),
          block_size(size) {
        if (policy != "longest" && policy != "tail")
            throw std::invalid_argument("unknown preemption policy");
    }

    void require_idle() const {
        if (current) throw std::logic_error("postprocess the current batch first");
    }

    std::mutex mutex;

    // Python 参数转换和返回值构造都在锁外。先释放 GIL，再获取本实例的锁。
    template<class Fn>
    auto locked(Fn fn) {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> guard(mutex);
        return fn();
    }

    using Summary = std::tuple<std::size_t, std::size_t, BlockManager::Copies, std::vector<int>>;
    template<bool report = false>
    auto schedule(const std::string& policy, int max_seqs, int budget,
                     int mixed_budget, int interval, double watermark) {
        return locked([&] {
            require_idle();
            if (policy == "alternate")
                current = schedule_alternate({max_seqs, budget, interval, watermark});
            else if (policy == "sarathi")
                current = schedule_sarathi({max_seqs, budget, mixed_budget, watermark});
            else
                throw std::invalid_argument("unknown scheduler policy");
            auto& p = *current;
            Summary info{p.scheduled.size(), p.n_decode, std::move(p.clone_pairs),
                         std::move(p.preempted)};
            if (p.scheduled.empty()) current.reset();
            if constexpr (report) {
                std::vector<int> ids;
                ids.reserve(std::get<0>(info));
                int tokens = 0;
                if (current) for (auto* seq : current->scheduled) {
                    ids.push_back(seq->seq_id);
                    tokens += seq->num_scheduled_tokens;
                }
                return std::tuple_cat(std::move(info),
                    std::make_tuple(std::move(ids), tokens, take_recomputed()));
            } else return info;
        });
    }

    static py::buffer_info writable(py::buffer& buffer) {
        auto b = buffer.request(true);
        if (b.ndim != 1 || b.itemsize != 1 || b.strides[0] != 1 ||
            b.format != py::format_descriptor<unsigned char>::format())
            throw std::invalid_argument("expected a contiguous writable uint8 buffer");
        return b;
    }

    py::tuple prepare_decode(py::buffer buffer, int graph_rows, int max_blocks) {
        auto b = writable(buffer);
        auto layout = locked([this, data = static_cast<unsigned char*>(b.ptr),
                              size = b.size, graph_rows, max_blocks] {
            if (!current) throw std::logic_error("no scheduled batch");
            return fill_decode(*current, block_size, data, size, graph_rows, max_blocks);
        });
        return py::make_tuple(layout.rows, layout.width, layout.bytes);
    }

    py::tuple prepare_varlen(py::buffer buffer) {
        auto b = writable(buffer);
        auto l = locked([this, data = static_cast<unsigned char*>(b.ptr), size = b.size] {
            if (!current) throw std::logic_error("no scheduled batch");
            return fill_varlen(*current, block_size, data, size);
        });
        return py::make_tuple(l.tokens, l.rows, l.width, l.bytes, l.max_q, l.max_k, l.has_history);
    }

    template<bool report = false>
    auto complete(const std::vector<int>& ids, int eos, double now) {
        return locked([&] {
            if (!current) throw std::logic_error("no scheduled batch");
            int n = postprocess(*current, ids, eos, now);
            if constexpr (report) {
                std::vector<int> done;
                for (auto* seq : current->scheduled)
                    if (seq->is_finished()) done.push_back(seq->seq_id);
                current.reset();
                return std::make_tuple(n, std::move(done), kv_usage(), waiting_size(), running_size());
            } else {
                current.reset();
                return n;
            }
        });
    }
};

PYBIND11_MODULE(_C, m) {
    using S = SequenceStatus;

    py::enum_<S>(m, "SequenceStatus")
        .value("WAITING", S::WAITING)
        .value("RUNNING", S::RUNNING)
        .value("FINISHED_STOPPED", S::FINISHED_STOPPED)
        .value("FINISHED_LENGTH_CAPPED", S::FINISHED_LENGTH_CAPPED)
        .value("FINISHED_ABORTED", S::FINISHED_ABORTED)
        .value("FINISHED_IGNORED", S::FINISHED_IGNORED)
        .value("FINISHED_PREEMPTED", S::FINISHED_PREEMPTED);

    py::class_<Sequence>(m, "Sequence")
        .def(py::init([](
            const std::vector<int>& ids,
            py::object p
        ) {
            return Sequence(ids, sampling_scalars(p));
        }))

        .def_readonly("seq_id", &Sequence::seq_id)
        .def_readonly("arrival_time", &Sequence::arrival_time)
        .def_readonly("num_preemptions", &Sequence::num_preemptions)
        .def_readwrite("status", &Sequence::status)
        .def_readwrite(
            "num_cached_tokens",
            &Sequence::num_cached_tokens
        )
        .def_readwrite(
            "num_scheduled_tokens",
            &Sequence::num_scheduled_tokens
        )
        .def_readwrite(
            "total_inflight_tokens",
            &Sequence::total_inflight_tokens
        )
        .def_readwrite("is_prefill", &Sequence::is_prefill)

        .def_readonly(
            "block_table",
            &Sequence::block_table
        )

        .def_readonly(
            "num_prompt_tokens",
            &Sequence::num_prompt_tokens
        )

        .def_property_readonly(
            "last_token",
            [](const Sequence& s) {
                return s.token_ids.back();
            }
        )

        .def_property_readonly(
            "num_tokens",
            [](const Sequence& s) {
                return s.token_ids.size();
            }
        )

        .def(
            "__len__",
            [](const Sequence& s) {
                return s.token_ids.size();
            }
        )

        .def_readonly("token_ids", &Sequence::token_ids)
        .def_readonly("token_times", &Sequence::token_times)

        .def_property_readonly(
            "max_tokens",
            [](const Sequence& s) {
                return s.sampling.max_tokens;
            }
        )
        .def_property_readonly(
            "is_finished",
            &Sequence::is_finished
        )
        .def_property_readonly(
            "num_completion_tokens",
            &Sequence::num_completion_tokens
        )

        .def("append_token", &Sequence::append_token)
        .def(
            "reset_for_recompute",
            &Sequence::reset_for_recompute
        );

    py::enum_<AllocStatus>(m, "AllocStatus")
        .value("OK", AllocStatus::OK)
        .value("LATER", AllocStatus::LATER)
        .value("NEVER", AllocStatus::NEVER);

    py::class_<Admission>(m, "Admission")
        .def_readonly(
            "status",
            &Admission::status
        )
        .def_readonly(
            "cached",
            &Admission::cached
        )
        .def_readonly(
            "needed",
            &Admission::needed
        );

    using BM = BlockManager;

    py::class_<BM>(m, "BlockManager")
        .def(py::init<int, int>())

        .def("available", &BM::available)
        .def("refs", &BM::refs)
        .def("allocate", &BM::allocate)
        .def("deallocate", &BM::deallocate)
        .def("try_append", &BM::try_append)
        .def("hash_blocks", &BM::hash_blocks)
        .def("fork_child", &BM::fork_child)

        .def(
            "prepare_child",
            [](BM& bm, Sequence& child) {
                BM::Copies copies;

                bool ok = bm.prepare_child(
                    child,
                    copies
                );

                return py::make_tuple(ok, copies);
            }
        );

    py::class_<BoundScheduler>(m, "Scheduler")
        .def(py::init<int, int, int, const std::string&, bool>(),
             py::arg("count"), py::arg("size"), py::arg("limit"),
             py::arg("policy") = "longest", py::arg("stop") = false)
        .def("is_finished", [](BoundScheduler& s) {
            return s.locked([&] { return s.is_finished(); });
        })
        .def("schedule_report", &BoundScheduler::schedule<true>)
        .def("postprocess_report", &BoundScheduler::complete<true>)
        .def("add", [](BoundScheduler& s, const std::vector<int>& ids,
                       const py::object& p, double arrival) {
            auto params = sampling_scalars(p);
            return s.locked([&] { return s.add(ids, params, arrival); });
        })
        .def("abort", [](BoundScheduler& s, int id) {
            s.locked([&] { s.abort(id); });
        })
        .def("remove_finished", [](BoundScheduler& s) {
            s.locked([&] { s.require_idle(); s.remove_finished(); });
        })
        .def("take_finished", [](BoundScheduler& s) {
            return s.locked([&] { return s.take_finished(); });
        })
        .def("schedule", &BoundScheduler::schedule<false>, py::arg("policy") = "alternate",
             py::arg("max_seqs") = 512, py::arg("budget") = 16384,
             py::arg("mixed_budget") = 1024, py::arg("interval") = 70,
             py::arg("watermark") = 0.9)
        .def("prepare_decode", &BoundScheduler::prepare_decode)
        .def("prepare_varlen", &BoundScheduler::prepare_varlen)
        .def("postprocess", &BoundScheduler::complete<false>);
}
