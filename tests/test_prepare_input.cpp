#include "../csrc/prepare_input.hpp"
#include <cassert>
#include <iostream>

int main() {
    Scheduler s(4096, 256, 4096);
    for (int i = 0; i < 512; ++i) s.add(std::vector<int>(16, i), {}, 0.);
    auto pre = s.schedule_alternate({});
    const auto bytes = 20 * 8192 + 8 * 513 + 4 * 512 * 2;
    std::vector<unsigned char> raw(bytes + 2, 123);
    auto v = fill_varlen(pre, 256, raw.data() + 1, bytes);
    assert(v.bytes == bytes && !v.has_history && v.max_q == 16 && v.max_k == 16);
    assert(raw.front() == 123 && raw.back() == 123);
    try {
        fill_varlen(pre, 256, raw.data() + 1, bytes - 1);
        assert(false);
    } catch (const std::invalid_argument&) {}
    s.postprocess(pre, std::vector<int>(512, 17), 0, 1.);
    auto decode = s.schedule_alternate({});
    assert(decode.n_decode == 512);
    std::vector<unsigned char> buf(512 * (28 + 4 * 16) + 2, 123);
    for (int graph : {0, 512}) {
        auto layout = fill_decode(decode, 256, buf.data() + 1, buf.size() - 2, graph, 16);
        assert(layout.rows == 512 && layout.bytes == (graph ? 47104 : 16384));
        assert(buf.front() == 123 && buf.back() == 123);
        try {
            fill_decode(decode, 256, buf.data(), layout.bytes - 1, graph, 16);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    std::cout << "Varlen and decode buffers PASS\n";
}
