#include "../csrc/block_manager.hpp"

#include <cassert>
#include <iostream>

int main() {
    for (int n : {256, 257, 600, 2048, 2049}) {

        BlockManager m(16, 256);

        Sequence p(
            std::vector<int>(n, 7),
            {1.0, 64, false, 4}
        );

        auto result = m.allocate(p);

        assert(result.status == AllocStatus::OK);

        // 模拟 Parent 完成 Prefill
        p.num_cached_tokens = n;
        p.append_token(42, 0.1);

        int src = p.block_table.back();

        // 创建三个 Child
        auto a = m.fork_child(p);
        auto b = m.fork_child(p);
        auto c = m.fork_child(p);

        assert(m.refs(src) == 4);

        assert(a.num_cached_tokens == n - 1);
        assert(a.sampling.n == 1);
        assert(a.num_completion_tokens() == 0);

        BlockManager::Copies copies;

        // 执行 COW
        for (auto s : {&a, &b, &c}) {
            bool ok = m.prepare_child(
                *s,
                copies
            );

            assert(ok);
            assert(s->block_table.back() != src);
        }

        int expected_copies =
            (n - 1) % 256 ? 3 : 0;

        assert(copies.size() == expected_copies);
        assert(m.refs(src) == 1);

        std::cout
            << "Prompt length: " << n
            << " Copies: " << copies.size()
            << "\n";

        // 释放所有请求
        for (auto s : {&a, &b, &c, &p}) {
            m.deallocate(*s);
        }

        // 验证没有泄漏
        assert(m.available() == 16);
    }

    std::cout << "PASS\n";
}