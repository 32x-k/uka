#include "uka/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " TOKENIZER_GGUF TEXT_FILE [REPS]\n";
        return 2;
    }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 1;
    uka::BpeTokenizer tokenizer;
    std::string err;
    if (!tokenizer.load_from_gguf(argv[1], err)) {
        std::cerr << err << "\n";
        return 1;
    }
    std::ifstream in(argv[2], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::vector<int32_t> ids;
    double best_ms = 1e100;
    for (int i = 0; i < reps; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        ids = tokenizer.encode(text, true);
        const auto end = std::chrono::steady_clock::now();
        best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(end - begin).count());
    }
    uint64_t hash = 1469598103934665603ull;
    for (int32_t id : ids) {
        hash ^= static_cast<uint32_t>(id);
        hash *= 1099511628211ull;
    }
    std::cout << "bytes=" << text.size() << " tokens=" << ids.size()
              << " best_ms=" << best_ms << " hash=" << std::hex << hash << std::dec << "\n";
    return 0;
}
