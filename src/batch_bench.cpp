#include "uka/engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;
using Tokens = std::array<std::vector<int32_t>, uka::kPlainBatchSlots>;

bool isolated(uka::UkaEngine& engine, const std::vector<int32_t>& prompt, int steps, bool stream_prompt,
              std::vector<int32_t>& output, double& seconds, std::string& err) {
    engine.reset_state();
    int32_t token = 0;
    if (stream_prompt) {
        for (int32_t id : prompt) {
            if (!engine.forward_token(id, token, err)) return false;
        }
    } else if (!engine.prefill_tokens(prompt, token, err)) {
        return false;
    }
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) {
        output.push_back(token);
        if (!engine.forward_token(token, token, err)) return false;
    }
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return true;
}

bool batched(uka::UkaEngine& engine, const Tokens& prompts, int width, int steps, bool stream_prompt,
             Tokens& output, double& seconds, std::string& err) {
    std::array<int32_t, uka::kPlainBatchSlots> next{};
    for (int slot = 0; slot < width; ++slot) {
        if (stream_prompt) {
            if (!engine.reset_batch_slot(slot, err)) return false;
            continue;
        }
        engine.reset_state();
        if (!engine.prefill_tokens(prompts[slot], next[slot], err) ||
            !engine.seed_batch_slot(slot, err)) return false;
    }
    std::vector<uka::BatchReq> requests;
    std::vector<int32_t> predictions;
    requests.reserve(width);
    predictions.reserve(width);
    auto forward = [&] {
        if (!engine.forward_batch_plain(requests, predictions, err)) return false;
        for (size_t row = 0; row < requests.size(); ++row) next[requests[row].slot] = predictions[row];
        return true;
    };
    for (size_t position = 0; stream_prompt; ++position) {
        requests.clear();
        for (int slot = width - 1; slot >= 0; --slot) {
            if (position < prompts[slot].size()) requests.push_back({size_t(slot), prompts[slot][position]});
        }
        if (requests.empty()) break;
        if (!forward()) return false;
    }

    const auto start = Clock::now();
    for (int step = 0; step < steps; ++step) {
        requests.clear();
        for (int row = 0; row < width; ++row) {
            const size_t slot = (row + step) % width;
            output[slot].push_back(next[slot]);
            requests.push_back({slot, next[slot]});
        }
        if (!forward()) return false;
    }
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return true;
}

bool positive_int(std::string_view value, int& result) {
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    return error == std::errc{} && end == value.data() + value.size() && result > 0;
}

} // namespace

int main(int argc, char** argv) {
    int steps = 128;
    int hot = 320;
    const bool stream_prompt = argc == 6 && std::string_view(argv[5]) == "--stream-prompt";
    if (argc < 3 || argc > 6 || (argc >= 4 && !positive_int(argv[3], steps)) ||
        (argc >= 5 && !positive_int(argv[4], hot)) || (argc == 6 && !stream_prompt) || steps > 4096) {
        std::fprintf(stderr, "Usage: uka-batch-bench MODEL_DIR EXL3_DIR [TOKENS=128] [HOT_EXPERTS=320] [--stream-prompt]\n");
        return 2;
    }
    uka::UkaEngine engine;
    engine.set_save_profile(false);
    std::string err;
    if (!engine.load(argv[1], steps + 256, hot, err, true, true, argv[2])) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    constexpr std::array<std::string_view, uka::kPlainBatchSlots> texts{
        "List seven practical uses for a telescope.",
        "冬の京都を舞台にした短い物語を書いてください。",
        "Explain how a stable merge sort works and walk through an example.",
        "Two trains leave different cities at noon. What information is needed to calculate when they meet?"
    };
    Tokens prompts;
    Tokens reference;
    std::array<double, uka::kPlainBatchSlots> rates{};
    for (size_t slot = 0; slot < prompts.size(); ++slot) {
        prompts[slot] = engine.tokenizer().encode(
            "<|im_start|>user\n" + std::string(texts[slot]) + "<|im_end|>\n<|im_start|>assistant\n");
        double seconds = 0;
        if (!isolated(engine, prompts[slot], steps, stream_prompt, reference[slot], seconds, err)) {
            std::fprintf(stderr, "B=1 slot %zu: %s\n", slot, err.c_str());
            return 1;
        }
        rates[slot] = steps / seconds;
        std::printf("isolated slot=%zu tok/s=%.3f\n", slot, rates[slot]);
        std::fflush(stdout);
    }

    bool all_match = true;
    for (int width : {1, 2, 4}) {
        Tokens output;
        double seconds = 0;
        if (!batched(engine, prompts, width, steps, stream_prompt, output, seconds, err)) {
            std::fprintf(stderr, "B=%d: %s\n", width, err.c_str());
            return 1;
        }
        double serial_seconds = 0;
        for (int slot = 0; slot < width; ++slot) {
            serial_seconds += steps / rates[slot];
            const auto diff = std::mismatch(output[slot].begin(), output[slot].end(), reference[slot].begin());
            const bool ids_match = diff.first == output[slot].end();
            const bool text_match = engine.tokenizer().decode(output[slot]) ==
                                    engine.tokenizer().decode(reference[slot]);
            all_match &= ids_match && text_match;
            std::printf("B=%d slot=%d tokens=%zu ids=%s text=%s", width, slot, output[slot].size(),
                        ids_match ? "PASS" : "FAIL", text_match ? "PASS" : "FAIL");
            if (!ids_match) {
                std::printf(" first_difference=%td got=%d expected=%d", diff.first - output[slot].begin(),
                            *diff.first, *diff.second);
            }
            std::putchar('\n');
        }
        const double gain = serial_seconds / seconds - 1;
        const double target = width == 2 ? 0.20 : 0.40;
        std::printf("B=%d aggregate_tok/s=%.3f per_session_tok/s=%.3f gain=%.2f%%",
                    width, width * steps / seconds, steps / seconds, 100 * gain);
        if (width > 1) std::printf(" gate=%s", gain >= target ? "PASS" : "FAIL");
        std::putchar('\n');
        std::fflush(stdout);
    }
    return all_match ? 0 : 1;
}
