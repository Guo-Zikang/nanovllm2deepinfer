#include "../csrc/prefix_cache.hpp"

#include <cassert>
#include <iostream>

int main() {
    PrefixCache cache(10, 2);

    Sequence a({1, 2, 5, 6, 7}, {});
    Sequence b({3, 4, 5, 6, 7}, {});

    auto h0 = cache.publish(
        0,
        std::nullopt,
        a.token_ids.data()
    );

    auto h1 = cache.publish(
        1,
        h0,
        a.token_ids.data() + 2
    );

    assert(h0 == 5411092459628516524ULL);
    assert(h1 == 12237852682851400452ULL);

    auto hits_a = cache.lookup(a);

    assert(hits_a == std::vector<int>({0, 1}));

    // 注册 B 的第一个 Block
    auto h2 = cache.publish(
        2,
        std::nullopt,
        b.token_ids.data()
    );

    auto hits_b = cache.lookup(b);

    // 第二块内容相同，前缀不同
    assert(hits_b == std::vector<int>({2}));

    auto h3 = cache.publish(
        3,
        h2,
        b.token_ids.data() + 2
    );

    assert(h1 != h3);

    assert(
        cache.lookup(b)
        == std::vector<int>({2, 3})
    );

    // 验证保留最后一个 Block
    Sequence c({1, 2, 5, 6}, {});

    assert(
        cache.lookup(c)
        == std::vector<int>({0})
    );

    // 验证删除旧映射
    cache.publish(
        4,
        std::nullopt,
        a.token_ids.data()
    );

    cache.erase(0);

    assert(
        cache.lookup(a)
        == std::vector<int>({4, 1})
    );

    std::cout << "PASS\n";
}