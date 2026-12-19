// CPU regression test for MIX1 multi-turn prefix reuse (no GPU required).
//
// A thinking-off chat prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`,
// while the next turn re-renders that assistant message without the think block.
// The previous live state therefore diverges four tokens before its prompt end,
// and hybrid GDN state cannot be rewound, so reuse needs a checkpoint taken at
// the assistant-header branch point. This test drives the real chat renderer,
// the MIX1 prefill chunk planner and the CheckpointStore through the same save
// and restore decisions the engine makes, over several turns. It checks that:
//   * every turn after the first restores the previous generation header;
//   * the restored chunk history plus the warm continuation equals the cold
//     prefill chunk history exactly (identical kernel batches, so the 0-ULP
//     cold/warm contract carries over to the device state);
//   * prompts without boundaries keep the legacy fixed-size chunking.
#include "uka/checkpoint_cache.hpp"
#include "uka/prefill_branch.hpp"
#include "uka/server.hpp"
#include "uka/server_format.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using uka::CheckpointStore;
using uka::SequenceCheckpoint;

constexpr int kRows = 1024;        // UkaEngine::kMixPrefillRows
constexpr int kAlignment = 1024; // prefill_checkpoint_alignment() for max_seq > 65536
const char* const kIdentity = "mix1-fixture";
int passed_checks = 0;

void check(bool ok, const char* description) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
    ++passed_checks;
}

uka::JsonVal parse_json(const std::string& text) {
    uka::JsonVal root;
    uka::JsonParser parser{text.data(), text.data() + text.size()};
    check(parser.parse_value(root), "test JSON parses");
    return root;
}

struct RenderedPrompt {
    std::vector<int32_t> ids;
    int fixed_prefix = 0;
    std::vector<int> branch_points;
};

// Mirrors server.cpp prepare_prompt: every part is tokenized independently and
// appended. One token per byte keeps the per-part arithmetic exact.
RenderedPrompt render_json(const std::string& json);

RenderedPrompt render(const std::vector<std::pair<std::string, std::string>>& messages,
                      bool thinking_off) {
    std::string json = "{\"messages\":[";
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i) json += ",";
        json += "{\"role\":\"" + messages[i].first + "\",\"content\":\"" + messages[i].second + "\"}";
    }
    json += "]";
    if (thinking_off) json += ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
    json += "}";
    return render_json(json);
}

RenderedPrompt render_json(const std::string& json) {
    const uka::JsonVal root = parse_json(json);
    std::vector<uka::PromptRenderPart> parts;
    std::string err;
    check(uka::render_qwen_chat_prompt(root, parts, err), "chat prompt renders");
    RenderedPrompt out;
    bool fixed_open = true;
    for (const auto& part : parts) {
        if (!part.fixed_prefix) fixed_open = false;
        for (unsigned char c : part.text) out.ids.push_back(c);
        if (fixed_open) out.fixed_prefix += static_cast<int>(part.text.size());
        if (part.branch_point) out.branch_points.push_back(static_cast<int>(out.ids.size()));
    }
    return out;
}

std::vector<int> boundaries_of(const RenderedPrompt& p) {
    std::vector<int> b = p.branch_points;
    if (p.fixed_prefix > 0) b.push_back(p.fixed_prefix);
    return b;
}

using Chunks = std::vector<std::pair<int, int>>; // [begin, end) per prefill batch

struct Session {
    CheckpointStore store;
    std::map<std::string, Chunks> history; // device-state provenance per checkpoint
    std::vector<int32_t> live_tokens;
    Chunks live_chunks;
    int saved_branch = 0;
    int saved_aligned = 0;
};

std::string auto_key(const std::vector<int32_t>& tokens) {
    char key[32];
    std::snprintf(key, sizeof(key), "auto:%016llx",
                  static_cast<unsigned long long>(uka::ckpt_hash_tokens(tokens)));
    return key;
}

void save(Session& s, int32_t hint, bool deliberate, bool decode_produced) {
    SequenceCheckpoint ck;
    ck.key = auto_key(s.live_tokens);
    ck.tokens = s.live_tokens;
    ck.cur_pos = static_cast<int>(ck.tokens.size());
    ck.next_token_hint = hint;
    ck.fixed_prefix_boundary = deliberate;
    ck.decode_produced = decode_produced;
    ck.alignment_boundary = ck.cur_pos > 0 && ck.cur_pos % kAlignment == 0;
    ck.cache_identity = kIdentity;
    s.history[ck.key] = s.live_chunks;
    bool skipped_tail = false;
    const bool stored = s.store.put(std::move(ck), &skipped_tail);
    if (decode_produced && s.store.max_slots() == 1) {
        check(!stored && skipped_tail, "one-slot store declines decode instead of evicting prefill");
    } else {
        check(stored, "checkpoint stored");
    }
}

// UkaEngine::prefill_mix + maybe_save_aligned_prefill_checkpoint, CPU-side.
void prefill(Session& s, const RenderedPrompt& p, size_t from) {
    const std::vector<int> boundaries = boundaries_of(p);
    const int abs_end = static_cast<int>(p.ids.size());
    const int branch = uka::last_interior_branch_point(p.branch_points, static_cast<int>(from), abs_end);
    const int stable_end = p.branch_points.empty() ? abs_end : p.branch_points.back();
    const int aligned = stable_end / kAlignment * kAlignment;
    int cur = static_cast<int>(from);
    while (cur < abs_end) {
        const int rows = uka::boundary_prefill_chunk_rows(cur, abs_end - cur, kRows, boundaries, kRows);
        check(rows >= 1 && rows <= kRows, "chunk fits the MIX1 verify route capacity");
        s.live_tokens.insert(s.live_tokens.end(), p.ids.begin() + cur, p.ids.begin() + cur + rows);
        s.live_chunks.emplace_back(cur, cur + rows);
        cur += rows;
        if (p.fixed_prefix > 0 && cur == p.fixed_prefix) {
            save(s, -1, true, false);
        } else if (branch > 0 && cur == branch) {
            save(s, -1, true, false);
            ++s.saved_branch;
        } else if (aligned != abs_end && cur == aligned) {
            save(s, -1, false, false);
            ++s.saved_aligned;
        }
    }
}

Chunks cold_chunks(const RenderedPrompt& p) {
    Session cold;
    prefill(cold, p, 0);
    return cold.live_chunks;
}

// One server request: lookup, restore, suffix prefill, post-prefill and
// post-decode autosaves (UKA_PREFIX_CHECKPOINT=1). Returns the cache hit.
size_t run_turn(Session& s, const RenderedPrompt& p, const std::string& reply_tokens,
                bool tools = false) {
    size_t hit = 0;
    const SequenceCheckpoint* ck =
        s.store.best_prefix_match_aligned(p.ids, hit, kAlignment, true, kIdentity, false, !tools);
    size_t live_overlap = 0;
    while (live_overlap < s.live_tokens.size() && live_overlap < p.ids.size() &&
           s.live_tokens[live_overlap] == p.ids[live_overlap]) ++live_overlap;
    const bool live_hit = !s.live_tokens.empty() && live_overlap == s.live_tokens.size();
    if (ck && hit > (live_hit ? s.live_tokens.size() : 0)) {
        s.store.note_hit(ck->key);
        s.live_tokens = ck->tokens;
        s.live_chunks = s.history.at(ck->key);
    } else if (live_hit) {
        hit = s.live_tokens.size();
    } else {
        hit = 0;
        s.live_tokens.clear();
        s.live_chunks.clear();
    }
    prefill(s, p, hit);
    check(s.live_tokens == p.ids, "restored prefix plus suffix reproduces the prompt");
    const Chunks cold = cold_chunks(p);
    if (s.live_chunks != cold) {
        size_t i = 0;
        while (i < cold.size() && i < s.live_chunks.size() && cold[i] == s.live_chunks[i]) ++i;
        std::fprintf(stderr, "hit=%zu chunk %zu: warm=[%d,%d) cold=[%d,%d) (warm %zu / cold %zu chunks)\n", hit, i,
                     i < s.live_chunks.size() ? s.live_chunks[i].first : -2,
                     i < s.live_chunks.size() ? s.live_chunks[i].second : -2,
                     i < cold.size() ? cold[i].first : -2, i < cold.size() ? cold[i].second : -2,
                     s.live_chunks.size(), cold.size());
    }
    check(s.live_chunks == cold, "warm chunk history equals the cold prefill (0-ULP contract)");
    const bool branch_end = !p.branch_points.empty() &&
        p.branch_points.back() == static_cast<int>(p.ids.size());
    if (!tools || branch_end) save(s, tools ? -1 : 'A', branch_end, false);
    for (unsigned char c : reply_tokens) s.live_tokens.push_back(c); // decode is one row at a time
    s.live_chunks.emplace_back(-1, static_cast<int>(s.live_tokens.size()));
    save(s, -1, false, true);
    return hit;
}

std::string filler(const char* tag, int bytes) {
    std::string out;
    while (static_cast<int>(out.size()) < bytes) out += tag;
    out.resize(static_cast<size_t>(bytes));
    return out;
}

void test_render_branch_points() {
    const std::string sys = "You are terse.";
    const RenderedPrompt t1 = render({{"system", sys}, {"user", "hello"}}, true);
    const std::string think_off = "<think>\n\n</think>\n\n";
    check(t1.branch_points.size() == 1, "turn 1 has one generation branch point");
    check(t1.branch_points[0] == static_cast<int>(t1.ids.size() - think_off.size()),
          "thinking-off branch point precedes the empty think block");
    const RenderedPrompt t2 = render({{"system", sys}, {"user", "hello"},
                                      {"assistant", "hi"}, {"user", "more"}}, true);
    size_t diff = 0;
    while (diff < t1.ids.size() && t1.ids[diff] == t2.ids[diff]) ++diff;
    check(static_cast<int>(diff) == t1.branch_points[0],
          "turn 2 diverges from turn 1 exactly at its generation branch point");
    check(t2.branch_points.size() == 2 && t2.branch_points[0] == t1.branch_points[0],
          "turn 2 re-renders the turn 1 branch point for the historical assistant");
    check(t1.fixed_prefix == t2.fixed_prefix && t1.fixed_prefix > 0, "system fixed prefix is stable");

    const RenderedPrompt on = render({{"user", "hello"}}, false);
    check(on.branch_points.size() == 1 && on.branch_points[0] == static_cast<int>(on.ids.size()),
          "thinking-on generation prompt ends at its branch point");
}

void test_chunk_planner() {
    const std::vector<int> none;
    for (int start : {0, 7, 64, 1000}) {
        int cur = start;
        while (cur < 2000) {
            const int rows = uka::boundary_prefill_chunk_rows(cur, 2000 - cur, kRows, none, kRows);
            check(rows == std::min(kRows, 2000 - cur), "no boundaries keeps the legacy fixed-size chunker");
            cur += rows;
        }
    }
    const std::vector<int> b{101, 456, 3925};
    const std::vector<int> c{3925, 101, 456}; // same set, different order
    int cur = 0;
    std::vector<int> ends;
    while (cur < 4000) {
        const int rows = uka::boundary_prefill_chunk_rows(cur, 4000 - cur, kRows, b, kRows);
        check(rows == uka::boundary_prefill_chunk_rows(cur, 4000 - cur, kRows, c, kRows),
              "boundary order does not change the plan");
        cur += rows;
        ends.push_back(cur);
        check(cur % kRows == 0 || cur == 101 || cur == 456 || cur == 3925 || cur == 4000,
              "every chunk ends on a boundary, the 1024-row grid, or the prompt end");
    }
    for (int boundary : b) {
        check(std::find(ends.begin(), ends.end(), boundary) != ends.end(), "every boundary ends a chunk");
    }
    check(uka::last_interior_branch_point(b, 0, 3929) == 3925, "last interior branch point is selected");
    check(uka::last_interior_branch_point(b, 0, 3925) == 456, "a branch point at the prompt end is excluded");
    check(uka::last_interior_branch_point(b, 3925, 5000) == 0, "restored branch points are not re-saved");
}

void test_multiturn_reuse(bool thinking_off) {
    Session s;
    const std::string sys = filler("system rules. ", 300);
    std::vector<std::pair<std::string, std::string>> messages{{"system", sys}, {"user", filler("q1 ", 140)}};
    const std::vector<int> user_sizes{2600, 1500, 3200, 2200, 2700};
    size_t previous_header = 0;
    for (size_t turn = 0; turn <= user_sizes.size(); ++turn) {
        const RenderedPrompt prompt = render(messages, thinking_off);
        const std::string reply = filler("answer ", 120 + int(turn) * 7);
        // Thinking-on generations start with reasoning that the next turn's
        // history drops (thinking-off prompts already carry the empty block).
        const std::string generated = (thinking_off ? "" : "<think>\nreasoning\n</think>\n\n") + reply;
        const size_t hit = run_turn(s, prompt, generated);
        if (turn == 0) {
            check(hit == 0, "first turn is cold");
        } else {
            check(hit == previous_header, "next turn restores the previous generation branch point");
        }
        previous_header = static_cast<size_t>(prompt.branch_points.back());
        messages.emplace_back("assistant", reply);
        messages.emplace_back("user", filler("next question ", user_sizes[std::min(turn, user_sizes.size() - 1)]));
    }
    if (thinking_off) {
        check(s.saved_branch == static_cast<int>(user_sizes.size()) + 1, "one branch checkpoint per turn");
    } else {
        check(s.saved_branch == 0, "thinking-on branch points are post-prefill checkpoints");
    }
    check(s.saved_aligned > 0, "aligned checkpoints are taken against the absolute prompt end");
}

void test_tool_replay(bool thinking_off) {
    Session s;
    s.store.set_max_slots(1);
    std::string messages = R"({"role":"user","content":"read pages"})";
    size_t previous_header = 0, previous_hit = 0;
    for (int i = 0; i < 6; ++i) {
        const auto p = render_json(
            R"({"tools":[{"type":"function","function":{"name":"read","parameters":{}}}],)"
            R"("chat_template_kwargs":{"enable_thinking":)" + std::string(thinking_off ? "false" : "true") +
            R"(},"messages":[)" + messages + "]}");
        const size_t hit = run_turn(s, p, "<think>plan</think><tool_call>raw</tool_call>", true);
        check(hit == previous_header && (!i || hit > previous_hit), "tool replay advances to the last header");
        previous_hit = hit;
        previous_header = p.branch_points.back();
        messages += R"(,{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"read","arguments":"{}"}}]},)"
                    R"({"role":"tool","content":")" + filler("data ", 1300) + R"("})";
    }
}

} // namespace

int main() {
    test_render_branch_points();
    test_tool_replay(false);
    test_tool_replay(true);
    test_chunk_planner();
    const std::vector<int> points{7300, 17, 3200};
    auto plan = [&](int pos, int remaining) {
        return uka::layer_first_prefill_rows(pos, remaining, 1024, 4096, points);
    };
    check(plan(0, 8192) == 17 && plan(17, 8175) == 1007, "split and realign");
    check(plan(1024, 7168) == 2048 && plan(3072, 5120) == 128, "stop before branch");
    check(plan(4096, 4096) == 3072 && plan(4096, 2024) == 1024, "pool only whole chunks");
    check(uka::layer_first_prefill_rows(1024, 8192, 1024, 4096, {}) == 3072,
          "never skip an aligned checkpoint");
    test_multiturn_reuse(true);
    test_multiturn_reuse(false);
    std::printf("prefill branch test: %d checks passed\n", passed_checks);
    return 0;
}
