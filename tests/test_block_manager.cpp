#include "../csrc/block_manager.hpp"

#include <cassert>
#include <iostream>

int main() {
    BlockManager m(4, 2);

    Sequence a({1, 2, 3, 4, 5}, {});
    Sequence b({1, 2, 3, 4, 6}, {});

    // 第一次分配
    auto first = m.allocate(a);

    assert(first.cached == 0);
    assert(m.available() == 1);

    // 模拟前四个 Token 已完成计算
    a.num_scheduled_tokens = 4;

    m.hash_blocks(a);

    // 释放，但保留缓存
    m.deallocate(a);

    assert(m.available() == 4);

    // 第二次分配，复用前两个 Block
    auto r = m.allocate(b);

    assert(r.status == AllocStatus::OK);
    assert(r.cached == 2);
    assert(r.needed == 3);

    assert(
        b.block_table
        == std::vector<int>({0, 1, 3})
    );

    assert(b.num_cached_tokens == 4);
    assert(m.available() == 1);

    // 第三个请求共享正在使用的 Block
    Sequence c({1, 2, 3, 4, 7}, {});

    auto result = m.allocate(c);

    assert(result.cached == 2);
    assert(result.needed == 1);
    assert(m.available() == 0);

    // 追加第六个 Token，不需要新 Block
    b.append_token(8, 0.1);

    assert(m.try_append(b));

    // 追加第七个 Token，需要新 Block
    b.append_token(9, 0.2);

    assert(!m.try_append(b));

    // 释放 C 后可以继续
    m.deallocate(c);

    assert(m.try_append(b));

    m.deallocate(b);

    assert(m.available() == 4);

    std::cout << "PASS\n";
}