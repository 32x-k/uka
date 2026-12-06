#include "uka/engine.hpp"
#include "uka/tree_evict_lut.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct PromptCase {
    std::string label;
    std::string text;
};

std::vector<PromptCase> read_prompts(const std::string& path) {
    std::ifstream in(path);
    std::vector<PromptCase> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        out.push_back({line.substr(0, tab), line.substr(tab + 1)});
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

struct DecodeResult {
    int generated = 0;
    double seconds = 0.0;
    int steps = 0;
    int accepted = 0;
    int drafts = 0;
    std::array<int, uka::kTreeEvictWideNodes.back() + 1> rounds{};
};

bool decode_prompt(uka::UkaEngine& engine, const PromptCase& pc, int max_tokens,
                   const std::filesystem::path& stdout_path,
                   const std::filesystem::path& ids_path,
                   DecodeResult& result, std::string& err) {
    engine.reset_state();
    const std::string formatted =
        "<|im_start|>user\n" + pc.text + "<|im_end|>\n<|im_start|>assistant\n";
    const auto prompt_ids = engine.tokenizer().encode(formatted);
    int32_t next_tok = 0;
    if (!engine.prefill_tokens(prompt_ids, next_tok, err)) return false;

    std::ofstream text_out(stdout_path, std::ios::binary);
    std::ofstream ids_out(ids_path, std::ios::binary);
    if (!text_out || !ids_out) {
        err = "failed to open benchmark output files";
        return false;
    }
    const auto emit = [&](int32_t tok) {
        const std::string piece = engine.tokenizer().decode(tok);
        text_out.write(piece.data(), static_cast<std::streamsize>(piece.size()));
        ids_out << tok << '\n';
    };

    const bool evict_stats = uka::tree_evict_requested() && engine.tree_spec_enabled();
    const auto t0 = std::chrono::steady_clock::now();
    while (result.generated < max_tokens) {
        if (next_tok == engine.tokenizer().eos_id()) break;
        emit(next_tok);
        ++result.generated;
        if (result.generated >= max_tokens) break;

        std::vector<int32_t> batch_out;
        int nd = 0, na = 0;
        if (!engine.speculative_step(next_tok, batch_out, nd, na, err)) return false;
        result.drafts += nd;
        result.accepted += na;
        ++result.steps;
        const int selected_nodes = engine.tree_last_nodes();
        if (evict_stats && selected_nodes > 0 &&
            static_cast<size_t>(selected_nodes) < result.rounds.size()) {
            ++result.rounds[selected_nodes];
        }

        bool hit_eos = false;
        for (size_t j = 0; j + 1 < batch_out.size() && result.generated < max_tokens; ++j) {
            if (batch_out[j] == engine.tokenizer().eos_id()) { hit_eos = true; break; }
            emit(batch_out[j]);
            ++result.generated;
        }
        if (hit_eos) break;
        next_tok = batch_out.back();
    }
    const auto t1 = std::chrono::steady_clock::now();
    result.seconds = std::chrono::duration<double>(t1 - t0).count();

    text_out << "\n\n=== Uka Stats ===\n";
    text_out << "Decode : " << result.generated << " tok in " << result.seconds
             << " s (" << (result.generated / std::max(1e-9, result.seconds)) << " tok/s)\n";
    if (evict_stats) {
        text_out << "EVICT rounds:";
        const char* sep = " ";
        for (int n : uka::tree_evict_nodes(uka::tree_evict_set())) {
            text_out << sep << "N=" << n << " " << result.rounds[n];
            sep = ", ";
        }
        text_out << "\n";
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const auto env_or_home = [](const char* name, const char* leaf) {
        const char* env = std::getenv(name);
        if (env && env[0]) return std::string(env);
        const char* home = std::getenv("HOME");
        return home && home[0] ? std::string(home) + "/models/" + leaf
                               : std::string("models/") + leaf;
    };
    std::string model_dir = env_or_home("UKA_MODEL_DIR", "UD-Q4_K_XL");
    std::string dflash2_dir = env_or_home("UKA_DFLASH2_DIR", "dflash2");
    std::string exl3_dir = env_or_home("UKA_EXL3_DIR", "Qwen3.8-Flash-Next-exl3");
    std::string prompts_path;
    std::string out_dir;
    int max_tokens = 256;
    int max_seq = 4096;
    int hot_experts = 150;
    int tree_nodes = 8;
    int reps = 1;
    bool kv_int8 = false;
    bool hot_uniform = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (++i >= argc) {
                std::fprintf(stderr, "%s requires a value\n", name);
                std::exit(2);
            }
            return argv[i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--dflash2") dflash2_dir = need("--dflash2");
        else if (a == "--exl3") exl3_dir = need("--exl3");
        else if (a == "--prompts-file") prompts_path = need("--prompts-file");
        else if (a == "--out-dir") out_dir = need("--out-dir");
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens").c_str());
        else if (a == "--max-seq") max_seq = std::atoi(need("--max-seq").c_str());
        else if (a == "--hot-experts") hot_experts = std::atoi(need("--hot-experts").c_str());
        else if (a == "--tree-spec") tree_nodes = std::atoi(need("--tree-spec").c_str());
        else if (a == "--reps") reps = std::atoi(need("--reps").c_str());
        else if (a == "--kv-int8") kv_int8 = true;
        else if (a == "--hot-uniform") hot_uniform = true;
    }
    if (prompts_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "usage: uka-evict-n1-bench --prompts-file TSV --out-dir DIR [model flags]\n");
        return 2;
    }
    const auto prompts = read_prompts(prompts_path);
    if (prompts.empty()) {
        std::fprintf(stderr, "no prompts in %s\n", prompts_path.c_str());
        return 2;
    }
    std::filesystem::create_directories(out_dir);

    uka::UkaEngine engine;
    std::string err;
    if (!engine.load(model_dir, max_seq, hot_experts, err, kv_int8, hot_uniform, exl3_dir)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    if (!engine.load_dflash2(dflash2_dir, 7, err, true)) {
        std::fprintf(stderr, "DFlash2 load failed: %s\n", err.c_str());
        return 1;
    }
    if (!engine.set_tree_spec(tree_nodes, err)) {
        std::fprintf(stderr, "tree spec failed: %s\n", err.c_str());
        return 1;
    }
    if (!engine.warm_prefill_scratch(err)) {
        std::fprintf(stderr, "prefill scratch alloc failed: %s\n", err.c_str());
        return 1;
    }
    uka::SamplingParams sampling{};
    engine.set_sampling(sampling);

    std::ofstream jsonl(std::filesystem::path(out_dir) / "results.jsonl", std::ios::binary);
    if (!jsonl) {
        std::fprintf(stderr, "failed to open results.jsonl\n");
        return 1;
    }

    for (int rep = 1; rep <= reps; ++rep) {
        int prompt_index = 0;
        for (const auto& pc : prompts) {
            ++prompt_index;
            const bool base_first = ((rep + prompt_index) % 2) == 0;
            for (int arm = 0; arm < 2; ++arm) {
                const bool n1 = base_first ? (arm == 1) : (arm == 0);
                const char* mode = n1 ? "n1" : "base";
                setenv("UKA_TREE_EVICT_ALLOW_N1", n1 ? "1" : "0", 1);
                DecodeResult r;
                const auto stem = std::filesystem::path(out_dir) /
                    (pc.label + "." + mode + ".rep" + std::to_string(rep));
                std::fprintf(stderr, "[bench] %s %s rep%d\n", pc.label.c_str(), mode, rep);
                if (!decode_prompt(engine, pc, max_tokens, stem.string() + ".stdout",
                                   stem.string() + ".ids", r, err)) {
                    std::fprintf(stderr, "decode failed for %s/%s: %s\n", pc.label.c_str(), mode, err.c_str());
                    return 1;
                }
                jsonl << "{\"label\":\"" << json_escape(pc.label) << "\",\"mode\":\"" << mode
                      << "\",\"rep\":" << rep << ",\"generated\":" << r.generated
                      << ",\"decode_s\":" << r.seconds
                      << ",\"tok_s\":" << (r.generated / std::max(1e-9, r.seconds))
                      << ",\"steps\":" << r.steps << ",\"accepted\":" << r.accepted
                      << ",\"drafts\":" << r.drafts << ",\"n1_rounds\":" << r.rounds[1]
                      << ",\"n2_rounds\":" << r.rounds[2] << ",\"n4_rounds\":" << r.rounds[4]
                      << ",\"n6_rounds\":" << r.rounds[6] << ",\"n8_rounds\":" << r.rounds[8]
                      << "}\n";
                jsonl.flush();
            }
        }
    }
    setenv("UKA_TREE_EVICT_ALLOW_N1", "0", 1);
    std::fprintf(stderr, "[bench] complete\n");
    return 0;
}
