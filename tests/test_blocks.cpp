#include "../csrc/block_manager.hpp"

#include <cassert>
#include <iostream>

void test_admission() {
    Blocks blocks(5);

    blocks.acquire(0);
    blocks.acquire(1);
    blocks.acquire(2);

    assert(blocks.available() == 2);

    // 命中一个正在使用的 Block
    // 命中一个空闲 Block
    auto a = check_capacity(
        blocks, 3, {0, 3}
    );

    assert(a.status == AllocStatus::OK);
    assert(a.cached == 2);
    assert(a.needed == 2);

    // 命中两个空闲 Block
    auto b = check_capacity(
        blocks, 3, {3, 4}
    );

    assert(b.status == AllocStatus::LATER);
    assert(b.needed == 3);

    // 超过当前准入限制
    auto c = check_capacity(
        blocks, 5, {}
    );

    assert(c.status == AllocStatus::NEVER);

    // 检查过程不能改变状态
    assert(blocks.available() == 2);
    assert(blocks.refs(0) == 1);
    assert(blocks.refs(3) == 0);
}

int main() {
    Blocks blocks(4);

    assert(blocks.available() == 4);

    // 指定获取 Block 2
    blocks.acquire(2);

    assert(blocks.available() == 3);
    assert(blocks.refs(2) == 1);

    // 共享 Block 2
    blocks.acquire(2);

    assert(blocks.available() == 3);
    assert(blocks.refs(2) == 2);

    // 第一次释放
    blocks.release(2);

    assert(blocks.available() == 3);
    assert(blocks.refs(2) == 1);

    // 第二次释放
    blocks.release(2);

    assert(blocks.available() == 4);
    assert(blocks.refs(2) == 0);

    // 验证 FIFO 顺序
    assert(blocks.allocate() == 0);
    assert(blocks.allocate() == 1);
    assert(blocks.allocate() == 3);
    assert(blocks.allocate() == 2);

    assert(blocks.available() == 0);

    test_admission();

    std::cout << "PASS\n";
}