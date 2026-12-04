#include "uka/batch_decode.hpp"

#include <cassert>
#include <initializer_list>

int main() {
    constexpr int context = 8;
    constexpr std::size_t vocab = 100;
    std::array<int, uka::kPlainBatchSlots> positions{0, 3, 7, 8};
    auto valid = [&](std::initializer_list<uka::BatchReq> reqs) {
        return uka::valid_plain_batch({reqs.begin(), reqs.size()}, positions, context, vocab);
    };
    assert(valid({{0, 0}}));
    assert(valid({{2, 99}, {1, 0}, {0, 0}}));
    assert(!valid({}));
    assert(!valid({{4, 0}}));
    assert(!valid({{3, 0}}));
    assert(!valid({{2, -1}}));
    assert(!valid({{2, 100}}));
    assert(!valid({{1, 0}, {1, 99}}));
    assert(!valid({{0, 0}, {1, 0}, {2, 0}, {3, 0}}));
    positions[3] = 0;
    assert(valid({{3, 0}, {0, 0}, {2, 0}, {1, 0}}));
    assert(!valid({{3, 0}, {0, 0}, {2, 0}, {1, 0}, {3, 1}}));
}
