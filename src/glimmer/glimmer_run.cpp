#include "uka/sampling_options.hpp"
// Standalone runner for the Muse Glimmer 1.5 30B text model (P2) and its
// official DFlash-2 block drafter (P4).
//
//   uka-glimmer-run --model <dir> --prompt 1,2,3 --max-new 16 [--device N]
//   uka-glimmer-run --model <dir> --drafter <dir> --draft-width 7
//   uka-glimmer-run --model <dir> --prompt-batch F --dump-features DIR --max-new 176
//   uka-glimmer-run --synthetic [--device N]
//
// The runner never downloads weights: `--model` points at a local packed INT4
// checkpoint directory, `--drafter` at the local drafter directory, and
// `--synthetic` builds a deterministic mini model in memory so the executor can
// be exercised without any checkpoint.

#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_graph.hpp"
#include "uka/glimmer_loader.hpp"
#include "uka/glimmer_server.hpp"
#include "uka/glimmer_chat.hpp"
#include "uka/glimmer_speculative_gpu.hpp"
#include "uka/glimmer_tokenizer.hpp"

#include "glimmer_hcp.hpp"
#include "glimmer_resident.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <sstream>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;

#ifndef UKA_GLIMMER_BACKEND
#define UKA_GLIMMER_BACKEND "hip"
#endif

void usage() {
    std::printf(
        "usage: uka-glimmer-run [--model DIR | --synthetic] [--device N]\n"
        "                       [--prompt 1,2,3] [--max-new N] [--chunk N] [--cpu]\n"
        "                       [--drafter DIR] [--draft-width N|auto] [--adaptive-draft]\n"
        "\n"
        "  --model DIR    local packed INT4 checkpoint (config.json + *.safetensors)\n"
        "  --backend " UKA_GLIMMER_BACKEND "    select the matching Glimmer worker via uka\n"
        "  --pclq-cache DIR   Hybrid decoder cache with --model CONFIG_DIR (INT4 boundaries by default)\n"
        "  --pclq-bf16 DIR    use BF16 embedding, final norm and LM head\n"
        "  --gpu-spec     experimental GPU-controlled PCLQ drafting on gfx1201\n"
        "                 with --drafter, --draft-width auto (default), 3, 7 or 15\n"
        "  --pclq-fixed       benchmark only, continue greedy decoding past EOS\n"
        "  --pclq-dense       use cache INT8 control for parity testing\n"
        "  --synthetic    deterministic mini model, no checkpoint needed\n"
        "  --device N     HIP device index (default 0; gpu-run selects the GPU)\n"
        "  --prompt IDS   comma-separated token ids (default: 200000)\n"
        "  --prompt-file F  read token ids from F (comma or whitespace separated)\n"
        "  --max-new N    greedy tokens to decode (default 16)\n"
        "  --chunk N      prefill chunk size (default 1024, clamped to the ring slack)\n"
        "  --cpu          run the scalar CPU reference instead of the GPU executor\n"
        "  --drafter DIR  local DFlash-2 drafter directory (block speculative decode)\n"
        "  --draft-width N  draft width per round: 0 (plain greedy), 1, 3, 7 or 15\n"
        "                 (default 7 with --drafter; 0 without)\n"
        "  --draft-width auto  choose 0/3/7/15 from acceptance (and round cost on host)\n"
        "  --adaptive-draft   alias for --draft-width auto (needs --drafter)\n"
        "  --prompt-batch F  one prompt per line (comma/whitespace separated ids);\n"
        "                 used with --dump-features\n"
        "  --dump-features DIR  generate for every --prompt-batch line and write\n"
        "                 DIR/sample_NNNNN.bin: header + token ids + target taps\n"
        "  --features-only  skip generation; dump taps for the prompt lines as-is\n"
        "  --dump-f32     store the taps as float32 (default bfloat16)\n"
        "  --max-seq N    KV capacity in tokens (default: prompt + max-new + 1)\n"
        "  --eval-logits FILE  FP32 next-token logits for --prompt-batch (fresh KV per line)\n"
        "  --ppl          teacher-forced PPL / KL of the fast attention path against\n"
        "                 the scalar one over --prompt-file, then exit\n"
        "  --tokenizer F  tokenizer.json (default: DIR/tokenizer.json)\n"
        "  --prompt-text T  encode T with the tokenizer instead of --prompt ids\n"
        "  --prompt-text-file F  encode the file contents with the tokenizer\n"
        "  --print-text   print the generated tokens decoded as text\n"
        "  --tokenize T   print the token ids for T and exit\n"
        "  --detokenize IDS  print the text for comma/space separated ids and exit\n"
        "  --serve HOST:PORT  OpenAI-compatible HTTP server (needs --model)\n"
        "  --reuse-prefix  reuse plain prompt KV across requests (one trusted client only)\n"
        "  --hcp MODE     uka-hcp v3.3 contracts: off, probe, dispatch, auto\n");
}

bool parse_ids(const char* text, std::vector<int32_t>& out) {
    out.clear();
    const char* cursor = text;
    while (*cursor != '\0') {
        char* end = nullptr;
        const long value = std::strtol(cursor, &end, 10);
        if (end == cursor || value < 0) return false;
        out.push_back(static_cast<int32_t>(value));
        cursor = end;
        if (*cursor == ',') ++cursor;
        else if (*cursor != '\0') return false;
    }
    return !out.empty();
}

void print_vram(const char* stage) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return;
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("vram %s: used %.2f / %.2f GiB (free %.2f GiB)\n", stage,
                static_cast<double>(total_bytes - free_bytes) / gib,
                static_cast<double>(total_bytes) / gib,
                static_cast<double>(free_bytes) / gib);
}

bool gpu_arch_present(const char* arch) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
    for (int index = 0; index < count; ++index) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, index) == hipSuccess &&
            std::strstr(prop.gcnArchName, arch) != nullptr) {
            return true;
        }
    }
    return false;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int64_t drafter_default_width(const std::string& dir) { return dir.empty() ? 0 : 7; }

// Teacher-forced scoring over a token corpus, run twice in lockstep: once with
// the fast global-attention kernels and once with the scalar reference. The two
// KV caches see the same rows, so the only difference is the attention kernel.
// Reports PPL of both paths, the relative gap, and the per-position KL of the
// fast distribution against the scalar one (mean / p95 / p99 / max), which is
// the distribution-fidelity gate for approximate fast prefill paths.
struct PplResult {
    int64_t positions = 0;
    int64_t top1_match = 0;
    int64_t first_divergence = -1;
    double nll_fast = 0.0;
    double nll_scalar = 0.0;
    double kl_sum = 0.0;
    double kl_max = 0.0;
    std::vector<double> kl;
};

void ppl_accumulate_row(const float* fast, const float* scalar, int64_t vocab, int32_t target,
                        int64_t position, PplResult& out) {
    double max_fast = -INFINITY;
    double max_scalar = -INFINITY;
    for (int64_t i = 0; i < vocab; ++i) {
        if (fast[i] > max_fast) max_fast = fast[i];
        if (scalar[i] > max_scalar) max_scalar = scalar[i];
    }
    double sum_fast = 0.0;
    double sum_scalar = 0.0;
    double cross = 0.0;
    int64_t best_fast = 0;
    int64_t best_scalar = 0;
    for (int64_t i = 0; i < vocab; ++i) {
        const double pf = std::exp(static_cast<double>(fast[i]) - max_fast);
        sum_fast += pf;
        sum_scalar += std::exp(static_cast<double>(scalar[i]) - max_scalar);
        cross += pf * (static_cast<double>(fast[i]) - static_cast<double>(scalar[i]));
        if (fast[i] > fast[best_fast]) best_fast = i;
        if (scalar[i] > scalar[best_scalar]) best_scalar = i;
    }
    const double log_z_fast = std::log(sum_fast) + max_fast;
    const double log_z_scalar = std::log(sum_scalar) + max_scalar;
    out.nll_fast += log_z_fast - static_cast<double>(fast[target]);
    out.nll_scalar += log_z_scalar - static_cast<double>(scalar[target]);
    // KL(fast || scalar) = sum_v p_f (log p_f - log p_s)
    //                     = sum_v p_f (z_f - z_s) + log Z_s - log Z_f
    const double kl = cross / sum_fast + log_z_scalar - log_z_fast;
    out.kl.push_back(kl);
    out.kl_sum += kl;
    if (kl > out.kl_max) out.kl_max = kl;
    ++out.positions;
    if (best_fast == best_scalar) {
        ++out.top1_match;
    } else if (out.first_divergence < 0) {
        out.first_divergence = position;
    }
}

bool run_ppl(gpu::Model& model, const GlimmerConfig& config, const std::vector<int32_t>& prompt,
             int64_t capacity, int64_t chunk, std::string& error) {
    const int64_t vocab = config.vocab;
    gpu::Cache* fast_cache = gpu::create_cache(config, capacity, error);
    if (fast_cache == nullptr) return false;
    gpu::Cache* scalar_cache = gpu::create_cache(config, capacity, error);
    if (scalar_cache == nullptr) {
        gpu::destroy_cache(fast_cache);
        return false;
    }
    std::vector<float> fast_logits(static_cast<size_t>(chunk * vocab));
    std::vector<float> scalar_logits(static_cast<size_t>(chunk * vocab));
    PplResult result;
    int64_t position = 0;
    bool ok = true;
    const double start = now_seconds();
    for (size_t offset = 0; ok && offset < prompt.size(); offset += static_cast<size_t>(chunk)) {
        const size_t count = std::min<size_t>(static_cast<size_t>(chunk), prompt.size() - offset);
        const std::span<const int32_t> batch(prompt.data() + offset, count);
        setenv("UKA_GLIMMER_ATTN_FAST", "1", 1);
        ok = gpu::forward(model, *fast_cache, batch, position, 0,
                          std::span<float>(fast_logits.data(), count * static_cast<size_t>(vocab)),
                          error);
        if (ok) {
            setenv("UKA_GLIMMER_ATTN_FAST", "0", 1);
            ok = gpu::forward(model, *scalar_cache, batch, position, 0,
                              std::span<float>(scalar_logits.data(),
                                               count * static_cast<size_t>(vocab)),
                              error);
        }
        for (size_t row = 0; ok && row < count; ++row) {
            const int64_t next = static_cast<int64_t>(offset + row) + 1;
            if (next >= static_cast<int64_t>(prompt.size())) break;
            ppl_accumulate_row(fast_logits.data() + row * static_cast<size_t>(vocab),
                               scalar_logits.data() + row * static_cast<size_t>(vocab), vocab,
                               prompt[static_cast<size_t>(next)], static_cast<int64_t>(offset + row),
                               result);
        }
        position += static_cast<int64_t>(count);
        std::printf("  scored %lld / %zu positions (%.1f s)\n",
                    static_cast<long long>(result.positions), prompt.size() - 1,
                    now_seconds() - start);
        std::fflush(stdout);
    }
    unsetenv("UKA_GLIMMER_ATTN_FAST");
    gpu::destroy_cache(fast_cache);
    gpu::destroy_cache(scalar_cache);
    if (!ok || result.positions == 0) {
        if (ok) error = "ppl needs at least two tokens";
        return false;
    }
    std::sort(result.kl.begin(), result.kl.end());
    auto quantile = [&](double q) {
        const size_t index = static_cast<size_t>(q * static_cast<double>(result.kl.size() - 1));
        return result.kl[std::min(index, result.kl.size() - 1)];
    };
    const double ppl_fast = std::exp(result.nll_fast / static_cast<double>(result.positions));
    const double ppl_scalar = std::exp(result.nll_scalar / static_cast<double>(result.positions));
    std::printf("ppl: positions %lld, fast %.4f, scalar %.4f, delta %+.3f %%\n",
                static_cast<long long>(result.positions), ppl_fast, ppl_scalar,
                100.0 * (ppl_fast - ppl_scalar) / ppl_scalar);
    std::printf("kl: mean %.6f nat, p95 %.6f, p99 %.6f, max %.6f\n",
                result.kl_sum / static_cast<double>(result.positions), quantile(0.95),
                quantile(0.99), result.kl_max);
    std::printf("top-1 agreement: %lld / %lld (first divergence at position %lld)\n",
                static_cast<long long>(result.top1_match), static_cast<long long>(result.positions),
                static_cast<long long>(result.first_divergence));
    std::printf("ppl elapsed %.1f s\n", now_seconds() - start);
    return true;
}

int argmax(const float* values, int64_t count) {
    int64_t best = 0;
    for (int64_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return static_cast<int>(best);
}

// One prompt per line; blank lines and lines starting with '#' are ignored.
bool read_prompt_batch(const std::string& path, std::vector<std::vector<int32_t>>& out) {
    std::ifstream file(path);
    if (!file) return false;
    std::string line;
    while (std::getline(file, line)) {
        size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::vector<int32_t> ids;
        const char* cursor = line.c_str();
        while (true) {
            while (*cursor == ',' || std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
            if (*cursor == '\0') break;
            char* end = nullptr;
            const long token = std::strtol(cursor, &end, 10);
            if (end == cursor || token < 0 || token > INT32_MAX) return false;
            ids.push_back(static_cast<int32_t>(token));
            cursor = end;
        }
        if (!ids.empty()) out.push_back(std::move(ids));
    }
    return !out.empty();
}

// A line of N raw IDs yields N-1 full-vocabulary FP32 rows. The last
// ID is a label only. Never retain a previous line's KV or append to a run.
bool write_eval_logits(gpu::Model& model, const GlimmerConfig& config,
                       const std::string& input, const std::string& output,
                       int64_t capacity, int64_t chunk, std::string& error) {
    std::vector<std::vector<int32_t>> blocks;
    if (!read_prompt_batch(input, blocks)) {
        error = "cannot parse evaluation batch";
        return false;
    }
    for (const auto& ids : blocks) {
        if (ids.size() < 2 || ids.size() > size_t(capacity) ||
            std::any_of(ids.begin(), ids.end(), [&](int32_t id) { return id >= config.vocab; })) {
            error = "invalid evaluation block length or token ID";
            return false;
        }
    }
    std::ofstream out(output, std::ios::binary | std::ios::noreplace);
    if (!out) {
        error = "cannot create new evaluation output";
        return false;
    }
    size_t positions = 0;
    for (const auto& ids : blocks) {
        std::unique_ptr<gpu::Cache, decltype(&gpu::destroy_cache)> cache(
            gpu::create_cache(config, capacity, error), gpu::destroy_cache);
        if (!cache) return false;
        for (size_t offset = 0; offset < ids.size() - 1;) {
            const size_t n = std::min(size_t(chunk), ids.size() - 1 - offset);
            std::vector<float> logits(n * config.vocab);
            if (!gpu::forward(model, *cache, std::span(ids).subspan(offset, n), offset, 0,
                              logits, error)) return false;
            if (!out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float))) {
                error = "evaluation output write failed";
                return false;
            }
            offset += n;
            positions += n;
        }
    }
    out.close();
    if (!out) {
        error = "evaluation output close failed";
        return false;
    }
    std::printf("evaluated blocks=%zu positions=%zu vocab=%lld chunk=%lld\n", blocks.size(),
                positions, static_cast<long long>(config.vocab), static_cast<long long>(chunk));
    return true;
}

// Writes one sample: magic "UKAFEAT1", five int32 (count, taps, hidden, bf16,
// reserved), the token ids, then count * taps * hidden tap values in
// [token][tap][hidden] order. The taps are the target residual stream after
// layers `tap_layers`, exactly what the drafter's fc consumes.
bool dump_target_features(gpu::Model& model, const GlimmerConfig& config,
                          const std::vector<int32_t>& tokens,
                          const std::vector<int64_t>& tap_layers, const std::string& path,
                          bool store_f32, std::string& error) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t taps = static_cast<int64_t>(tap_layers.size());
    const int64_t hidden = config.hidden;
    const int64_t chunk = std::min<int64_t>(config.slack_rows, count);
    gpu::Cache* cache = gpu::create_cache(config, count + 1, error);
    if (cache == nullptr) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "cannot open " + path;
        gpu::destroy_cache(cache);
        return false;
    }
    const char magic[8] = {'U', 'K', 'A', 'F', 'E', 'A', 'T', '1'};
    const int32_t header[5] = {static_cast<int32_t>(count), static_cast<int32_t>(taps),
                               static_cast<int32_t>(hidden), store_f32 ? 0 : 1, 0};
    out.write(magic, sizeof(magic));
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(tokens.data()),
              static_cast<std::streamsize>(count * static_cast<int64_t>(sizeof(int32_t))));
    std::vector<float> tap_buffer(static_cast<size_t>(chunk * taps * hidden));
    std::vector<uint16_t> tap_bf16;
    for (int64_t offset = 0; offset < count; offset += chunk) {
        const int64_t rows = std::min(chunk, count - offset);
        std::span<float> view(tap_buffer.data(), static_cast<size_t>(rows * taps * hidden));
        gpu::VerifyOptions options;
        options.commit_rows = 0;
        options.tap_layers = std::span<const int64_t>(tap_layers);
        options.tap_rows = view;
        const std::span<const int32_t> batch(tokens.data() + offset, static_cast<size_t>(rows));
        if (!gpu::forward_verify(model, *cache, batch, offset, -1, std::span<float>(), options,
                                 error)) {
            gpu::destroy_cache(cache);
            return false;
        }
        if (store_f32) {
            out.write(reinterpret_cast<const char*>(view.data()),
                      static_cast<std::streamsize>(view.size_bytes()));
        } else {
            tap_bf16.resize(view.size());
            for (size_t i = 0; i < view.size(); ++i) tap_bf16[i] = f32_to_bf16_bits(view[i]);
            out.write(reinterpret_cast<const char*>(tap_bf16.data()),
                      static_cast<std::streamsize>(tap_bf16.size() * sizeof(uint16_t)));
        }
    }
    gpu::destroy_cache(cache);
    if (!out) {
        error = "short write to " + path;
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir, pclq_cache, bf16_dir;
    bool backend_set = false;
    bool pclq_dense = false, pclq_fixed = false;
    bool gpu_spec = false;
    std::string drafter_dir;
    std::string dump_features_dir;
    std::string prompt_batch_file, eval_logits;
    std::string serve_addr;
    bool reuse_prefix = false;
    std::string hcp_text;
    std::string tokenizer_path;
    uka::reasoning::Options reasoning_options;
    bool chat = false;
    std::string prompt_text;
    std::string prompt_text_file;
    std::string tokenize_text;
    std::string detokenize_ids;
    bool features_only = false;
    bool dump_f32 = false;
    bool print_text = false;
    bool prompt_text_set = false;
    bool prompt_ids_set = false;
    std::vector<int32_t> prompt{200000};
    int device = 0;
    int64_t max_new = 16;
    int64_t max_seq = 0;
    int64_t chunk = 1024;
    uka::SamplingParams sampling;
    int64_t draft_width = -1;
    bool adaptive = false;
    bool fixed_width_set = false;
    bool synthetic = false;
    bool cpu = false;
    bool ppl = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::printf("error: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (uka::sampling::option(arg)) {
            if (!uka::sampling::set_option(sampling, arg, value(arg.c_str()))) {
                std::printf("error: invalid %s\n", arg.c_str());
                return 2;
            }
        }
        else if (arg == "--backend") {
            if (backend_set || std::strcmp(value("--backend"), UKA_GLIMMER_BACKEND)) {
                std::fprintf(stderr, "expected a single --backend %s for this worker\n",
                             UKA_GLIMMER_BACKEND);
                return 2;
            }
            backend_set = true;
        }
        else if (arg == "--pclq-bf16") bf16_dir = value("--pclq-bf16");
        else if (arg == "--pclq-cache") pclq_cache = value("--pclq-cache");
        else if (arg == "--gpu-spec") gpu_spec = true;
        else if (arg == "--pclq-fixed") pclq_fixed = true;
        else if (arg == "--pclq-dense") pclq_dense = true;
        else if (arg == "--model") model_dir = value("--model");
        else if (arg == "--drafter") drafter_dir = value("--drafter");
        else if (arg == "--dump-features") dump_features_dir = value("--dump-features");
        else if (arg == "--eval-logits") eval_logits = value("--eval-logits");
        else if (arg == "--prompt-batch") prompt_batch_file = value("--prompt-batch");
        else if (arg == "--features-only") features_only = true;
        else if (arg == "--dump-f32") dump_f32 = true;
        else if (arg == "--draft-width") {
            fixed_width_set = true;
            const char* text = value("--draft-width");
            if (std::strcmp(text, "auto") == 0) {
                adaptive = true;
            } else {
                const auto end = text + std::strlen(text);
                const auto parsed = std::from_chars(text, end, draft_width);
                if (parsed.ec != std::errc{} || parsed.ptr != end || draft_width < 0) {
                    std::fprintf(stderr, "invalid --draft-width\n");
                    return 2;
                }
            }
        }
        else if (arg == "--adaptive-draft") adaptive = true;
        else if (arg == "--synthetic") synthetic = true;
        else if (arg == "--cpu") cpu = true;
        else if (arg == "--ppl") ppl = true;
        else if (arg == "--device") device = std::atoi(value("--device"));
        else if (arg == "--max-new") max_new = std::atoll(value("--max-new"));
        else if (arg == "--max-seq") max_seq = std::atoll(value("--max-seq"));
        else if (arg == "--tokenizer") tokenizer_path = value("--tokenizer");
        else if (arg == "--chat") chat = true;
        else if (arg == "--reasoning-effort") {
            if (reasoning_options.effort) return 2;
            reasoning_options.effort = value("--reasoning-effort");
            chat = true;
        }
        else if (arg == "--prompt-text") {
            prompt_text = value("--prompt-text");
            prompt_text_set = true;
        }
        else if (arg == "--prompt-text-file") {
            prompt_text_file = value("--prompt-text-file");
            prompt_text_set = true;
        }
        else if (arg == "--print-text") print_text = true;
        else if (arg == "--tokenize") tokenize_text = value("--tokenize");
        else if (arg == "--detokenize") detokenize_ids = value("--detokenize");
        else if (arg == "--serve") serve_addr = value("--serve");
        else if (arg == "--reuse-prefix") reuse_prefix = true;
        else if (arg == "--hcp") hcp_text = value("--hcp");
        else if (arg.rfind("--hcp=", 0) == 0) hcp_text = arg.substr(6);
        else if (arg == "--chunk") chunk = std::atoll(value("--chunk"));
        else if (arg == "--prompt-file") {
            std::ifstream file(value("--prompt-file"));
            if (!file) {
                std::printf("error: cannot read --prompt-file\n");
                return 2;
            }
            std::stringstream buffer;
            buffer << file.rdbuf();
            const std::string ids = buffer.str();
            prompt.clear();
            const char* cursor = ids.c_str();
            while (true) {
                while (*cursor == ',' || std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
                if (*cursor == '\0') break;
                char* end = nullptr;
                const long token = std::strtol(cursor, &end, 10);
                if (end == cursor || token < 0) {
                    std::printf("error: --prompt-file must hold comma or whitespace separated ids\n");
                    return 2;
                }
                prompt.push_back(static_cast<int32_t>(token));
                cursor = end;
            }
            if (prompt.empty()) {
                std::printf("error: --prompt-file is empty\n");
                return 2;
            }
            prompt_ids_set = true;
        } else if (arg == "--prompt") {
            if (!parse_ids(value("--prompt"), prompt)) {
                std::printf("error: --prompt must be a comma-separated id list\n");
                return 2;
            }
            prompt_ids_set = true;
        } else if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else {
            std::printf("error: unknown argument %s\n", arg.c_str());
            usage();
            return 2;
        }
    }
    if ((pclq_dense && pclq_cache.empty()) ||
        (pclq_fixed && (!sampling.plain_argmax() || max_new < 2)) ||
        ((!pclq_cache.empty() || !bf16_dir.empty() || pclq_fixed) && (cpu || synthetic)) ||
        (pclq_fixed && !serve_addr.empty())) {
        std::fprintf(stderr, "Invalid GPU benchmark options (dense needs cache, fixed needs greedy CLI with >=2 tokens)\n");
        return 1;
    }
    if (model_dir.empty() && !synthetic && tokenize_text.empty() && detokenize_ids.empty()) {
        usage();
        return 2;
    }
    const char* hcp_env = std::getenv("UKA_GLIMMER_HCP");
    const auto hcp_mode = nano::hcp::resolve_mode(
        hcp_text.empty() ? std::nullopt : std::optional<std::string_view>(hcp_text),
        hcp_env ? std::optional<std::string_view>(hcp_env) : std::nullopt);
    if (!hcp_mode) {
        std::printf("error: --hcp must be off, probe, dispatch or auto\n");
        return 2;
    }
    if ((!pclq_cache.empty() || !bf16_dir.empty()) && (*hcp_mode != nano::hcp::Mode::Off || ppl ||
                                !dump_features_dir.empty() || max_new > 1048576)) {
        std::fprintf(stderr, "PCLQ supports plain text generation only\n");
        return 2;
    }
    if (cpu && *hcp_mode != nano::hcp::Mode::Off) {
        std::printf("error: --hcp needs the GPU executor (drop --cpu)\n");
        return 2;
    }
    if (reuse_prefix && serve_addr.empty()) {
        std::printf("error: --reuse-prefix needs --serve\n");
        return 2;
    }
    if (max_new < 0 || chunk <= 0) {
        std::printf("error: --max-new must be >= 0 and --chunk > 0\n");
        return 2;
    }
    if (!sampling.plain_argmax() && serve_addr.empty()) {
        drafter_dir.clear();
        adaptive = false;
        draft_width = 0;
    }
    if (gpu_spec) {
        const char* graph = std::getenv("UKA_GLIMMER_GRAPH");
        if (!fixed_width_set) adaptive = true;
        if (pclq_cache.empty() || pclq_dense || drafter_dir.empty() ||
            !serve_addr.empty() || !sampling.plain_argmax() || (graph && !std::strcmp(graph, "0")) ||
            (!adaptive && draft_width != 3 && draft_width != 7 && draft_width != 15)) {
            std::fprintf(stderr, "--gpu-spec needs PCLQ graphs, a drafter and greedy CLI "
                                 "decoding with width auto, 3, 7 or 15\n");
            return 2;
        }
    }
    if (adaptive && drafter_dir.empty()) {
        std::printf("error: --adaptive-draft/--draft-width auto needs --drafter\n");
        return 2;
    }
    if (adaptive && fixed_width_set && draft_width >= 0) {
        std::printf("error: --adaptive-draft cannot be combined with a fixed --draft-width\n");
        return 2;
    }
    if (!adaptive && draft_width < 0) draft_width = drafter_default_width(drafter_dir);
    if (!drafter_dir.empty() && cpu) {
        std::printf("error: --drafter needs the GPU executor (drop --cpu)\n");
        return 2;
    }
    if (!eval_logits.empty()) {
        if (prompt_batch_file.empty() || !dump_features_dir.empty() || features_only ||
            !drafter_dir.empty() || cpu || synthetic || !serve_addr.empty() || ppl || pclq_fixed ||
            prompt_text_set || prompt_ids_set || max_seq < 2 || !tokenize_text.empty() ||
            !detokenize_ids.empty() || *hcp_mode != nano::hcp::Mode::Off) {
            std::fprintf(stderr, "--eval-logits needs GPU, --model, --prompt-batch and --max-seq\n");
            return 2;
        }
        max_new = 0;
    } else if (!dump_features_dir.empty()) {
        if (cpu || synthetic || prompt_batch_file.empty()) {
            std::printf("error: --dump-features needs --model, --prompt-batch and the GPU\n");
            return 2;
        }
        if (!drafter_dir.empty()) {
            std::printf("error: --dump-features cannot be combined with --drafter\n");
            return 2;
        }
    } else if (!prompt_batch_file.empty() || features_only) {
        std::printf("error: --prompt-batch/--features-only need --dump-features\n");
        return 2;
    }
    if (ppl && (cpu || synthetic || prompt_text_set || !serve_addr.empty())) {
        std::printf("error: --ppl needs --model, --prompt-file and the GPU\n");
        return 2;
    }
    if (ppl && prompt.empty()) {
        std::printf("error: --ppl needs --prompt-file with at least two tokens\n");
        return 2;
    }
    if (!adaptive && draft_width != 0 && draft_width != 1 && draft_width != 3 &&
        draft_width != 7 && draft_width != 15) {
        std::printf("error: --draft-width must be 0, 1, 3, 7, 15 or auto\n");
        return 2;
    }
    if (max_seq < 0) {
        std::printf("error: --max-seq must be >= 0\n");
        return 2;
    }
    if (chat && !prompt_text_set) { std::fprintf(stderr, "--chat requires --prompt-text or --prompt-text-file\n"); return 2; }
    if (prompt_ids_set && prompt_text_set) {
        std::printf("error: --prompt/--prompt-file cannot be combined with --prompt-text\n");
        return 2;
    }
    const std::string tok_path =
        tokenizer_path.empty() ? model_dir + "/tokenizer.json" : tokenizer_path;
    if (!tokenize_text.empty() || !detokenize_ids.empty()) {
        GlimmerTokenizer tokenizer;
        std::string tok_error;
        if (!tokenizer.load(tok_path, tok_error)) {
            std::printf("error: %s\n", tok_error.c_str());
            return 1;
        }
        if (!tokenize_text.empty()) {
            const std::vector<int32_t> ids = tokenizer.encode(tokenize_text);
            std::printf("tokens %zu\n", ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                std::printf("%s%d", i == 0 ? "" : ",", ids[i]);
            }
            std::printf("\n");
        } else {
            std::vector<int32_t> ids;
            const char* cursor = detokenize_ids.c_str();
            while (*cursor != '\0') {
                while (*cursor == ',' || std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
                if (*cursor == '\0') break;
                char* end = nullptr;
                const long token = std::strtol(cursor, &end, 10);
                if (end == cursor || token < 0) {
                    std::printf("error: --detokenize needs comma/space separated ids\n");
                    return 2;
                }
                ids.push_back(static_cast<int32_t>(token));
                cursor = end;
            }
            std::printf("%s", tokenizer.decode(ids, false).c_str());
        }
        return 0;
    }
    if (!serve_addr.empty()) {
        if (synthetic) {
            std::printf("error: --serve needs --model\n");
            return 2;
        }
        if (cpu) {
            std::printf("error: --serve needs the GPU executor (drop --cpu)\n");
            return 2;
        }
        if (!dump_features_dir.empty() || !prompt_batch_file.empty() || features_only ||
            prompt_text_set || prompt_ids_set) {
            std::printf("error: --serve cannot be combined with prompt/dump options\n");
            return 2;
        }
        std::string host = "127.0.0.1";
        int port = 18080;
        const size_t colon = serve_addr.rfind(':');
        if (colon == std::string::npos) {
            port = std::atoi(serve_addr.c_str());
        } else {
            host = serve_addr.substr(0, colon);
            port = std::atoi(serve_addr.c_str() + colon + 1);
        }
        if (port <= 0 || port > 65535) {
            std::printf("error: --serve needs HOST:PORT with a valid port\n");
            return 2;
        }
        GlimmerServerOptions options;
        options.host = host;
        options.port = port;
        options.model_dir = model_dir;
        options.pclq_cache = pclq_cache;
        options.bf16_dir = bf16_dir;
        options.pclq_dense = pclq_dense;
        if (!pclq_cache.empty()) options.model_id = "muse-glimmer-1.5-30b-pclq";
        options.drafter_dir = drafter_dir;
        options.tokenizer_path = tokenizer_path;
        options.device = device;
        options.max_seq = max_seq > 0 ? max_seq : 32768;
        options.chunk = chunk;
        options.reuse_prefix = reuse_prefix;
        options.sampling = sampling;
        options.draft_width = draft_width;
        options.adaptive_draft = adaptive;
        options.hcp = hcp_text;
        return run_glimmer_server(options);
    }

    std::string error;
    GlimmerConfig config;
    GlimmerWeights weights;
    if (synthetic) {
        config = synthetic_glimmer_config();
        weights = make_synthetic_glimmer_weights(config, 20240601);
        std::printf("synthetic mini model: hidden %lld, layers %lld, vocab %lld\n",
                    static_cast<long long>(config.hidden), static_cast<long long>(config.layers),
                    static_cast<long long>(config.vocab));
    } else {
        if (!load_glimmer_config(model_dir, config, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        GlimmerLoadStats stats;
        if (!load_glimmer_weights(model_dir, config, weights, error, &stats, pclq_cache, bf16_dir)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        std::printf("loaded %lld shard(s), skipped %lld vision shard(s), %lld matrices, %.2f GiB\n",
                    static_cast<long long>(stats.shards_read),
                    static_cast<long long>(stats.vision_shards_skipped),
                    static_cast<long long>(stats.matrices),
                    static_cast<double>(stats.payload_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    if (chunk > config.slack_rows) chunk = config.slack_rows;
    weights.pclq_dense = pclq_dense;
    if (!weights.validate(error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }

    // The tokenizer is only needed for text prompts, --print-text and the
    // server. Loading it is cheap (one 28 MB JSON) but not free, so keep it
    // out of the id-only paths.
    GlimmerTokenizer tokenizer;
    if (prompt_text_set || print_text) {
        if (!tokenizer.load(tok_path, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        if (!prompt_text_file.empty()) {
            std::ifstream text_file(prompt_text_file);
            if (!text_file) {
                std::printf("error: cannot read --prompt-text-file %s\n",
                            prompt_text_file.c_str());
                return 2;
            }
            std::stringstream buffer;
            buffer << text_file.rdbuf();
            prompt_text = buffer.str();
        }
        if (prompt_text_set) {
            if (chat) {
                GlimmerChatOptions options;
                std::vector<GlimmerChatMessage> messages(1);
                messages.front().role = "user";
                messages.front().content = prompt_text;
                if (!glimmer_prepare(messages, reasoning_options, options, error)) {
                    std::fprintf(stderr, "%s\n", error.c_str());
                    return 2;
                }
                prompt_text = glimmer_render_chat(messages, {}, options);
            }
            prompt = tokenizer.encode(prompt_text);
            if (prompt.empty()) {
                std::printf("error: --prompt-text encoded to zero tokens\n");
                return 2;
            }
            std::printf("prompt text: %zu tokens\n", prompt.size());
        }
    }

    // The drafter is optional: without it the runner decodes one token per step.
    DrafterConfig drafter_config;
    DrafterWeights drafter_weights;
    const bool have_drafter = !drafter_dir.empty();
    if (have_drafter) {
        if (drafter_dir == "synthetic") {
            if (!synthetic) {
                std::printf("error: --drafter synthetic needs --synthetic\n");
                return 2;
            }
            drafter_config = synthetic_drafter_config();
            // The mini target has four layers, so only the first three taps exist.
            drafter_config.target_layer_ids = {1, 2, 3};
            drafter_weights = make_synthetic_drafter_weights(drafter_config, 424242);
            std::printf("synthetic mini drafter: layers %lld, block %lld, taps %zu\n",
                        static_cast<long long>(drafter_config.layers),
                        static_cast<long long>(drafter_config.block_size),
                        drafter_config.target_layer_ids.size());
        } else {
            if (!load_drafter_config(drafter_dir, drafter_config, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            DrafterLoadStats stats;
            if (!load_drafter_weights(drafter_dir, drafter_config, drafter_weights, error,
                                      &stats)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            std::printf("loaded drafter: %lld tensors (%lld fractional_q4, %lld bf16), %.2f GiB\n",
                        static_cast<long long>(stats.tensors),
                        static_cast<long long>(stats.fractional_q4),
                        static_cast<long long>(stats.bf16),
                        static_cast<double>(stats.payload_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
        if (!drafter_weights.validate(error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        if (drafter_config.hidden != config.hidden || drafter_config.vocab != config.vocab) {
            std::printf("error: the drafter does not match the target hidden/vocab\n");
            return 1;
        }
        for (int64_t layer : drafter_config.target_layer_ids) {
            if (layer < 0 || layer >= config.layers) {
                std::printf("error: drafter tap layer %lld is outside the target\n",
                            static_cast<long long>(layer));
                return 1;
            }
        }
    }

    const int64_t need = static_cast<int64_t>(prompt.size()) + max_new + 1;
    if (max_seq > 0 && need > max_seq) {
        std::printf("error: prompt (%zu) + max-new (%lld) + 1 exceeds --max-seq %lld\n",
                    prompt.size(), static_cast<long long>(max_new),
                    static_cast<long long>(max_seq));
        return 2;
    }
    const int64_t capacity = max_seq > 0 ? max_seq : need;
    if (!pclq_cache.empty() && capacity > 1048576) {
        std::fprintf(stderr, "PCLQ context exceeds 1048576 positions\n");
        return 2;
    }
    const int64_t vocab = config.vocab;

    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
    uka::sampling::Sampler sampler;
    sampler.reset(sampling, prompt);
    auto pick = [&](const std::vector<float>& row) {
        return sampler.active() ? sampler.next(row) : argmax(row.data(), vocab);
    };
    std::vector<int32_t> generated;
    hcp::Adapter hcp_adapter;
    // Canonical stop tokens of the Muse Glimmer chat format: <|end_of_text|> and
    // <|eot|>. Both plain and speculative greedy emit the stop token and then
    // stop; without this the plain loop runs on past EOS and repeats it.
    std::vector<int32_t> eos{200001, 200008};
    if (pclq_fixed) eos.clear();
    auto is_eos = [&](int32_t token) {
        return std::find(eos.begin(), eos.end(), token) != eos.end();
    };

    if (cpu) {
        GlimmerKvCache cache;
        if (!cache.init(config, capacity, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        std::vector<float> full;
        const double start = now_seconds();
        int64_t position = 0;
        for (size_t offset = 0; offset < prompt.size(); offset += static_cast<size_t>(chunk)) {
            const size_t count = std::min<size_t>(static_cast<size_t>(chunk), prompt.size() - offset);
            full.assign(count * static_cast<size_t>(vocab), 0.0f);
            const std::span<const int32_t> batch(prompt.data() + offset, count);
            if (!glimmer_forward_cpu(weights, cache, batch, position, full, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            position += static_cast<int64_t>(count);
            std::memcpy(logits.data(), full.data() + (count - 1) * static_cast<size_t>(vocab),
                        static_cast<size_t>(vocab) * sizeof(float));
        }
        const double prefill = now_seconds() - start;
        int32_t next = pick(logits);
        for (int64_t step = 0; step < max_new; ++step) {
            if (next < 0) { std::printf("error: no eligible token\n"); return 1; }
            generated.push_back(next);
            if (is_eos(next)) break;
            const std::span<const int32_t> one(&next, 1);
            if (!glimmer_forward_cpu(weights, cache, one, position, logits, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            ++position;
            next = pick(logits);
        }
        const double total = now_seconds() - start;
        std::printf("cpu prefill %.3f s, decode %.2f tok/s\n", prefill,
                    !generated.empty()
                        ? static_cast<double>(generated.size()) / std::max(1e-9, total - prefill)
                        : 0.0);
    } else {
        if (hipSetDevice(device) != hipSuccess) {
            std::printf("error: cannot select HIP device %d\n", device);
            return 1;
        }
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) == hipSuccess) {
            std::printf("device %d: %s (%s)\n", device, properties.name, properties.gcnArchName);
        }
        if (!pclq_cache.empty() || pclq_fixed) std::printf("glimmer backend: %s\n", UKA_GLIMMER_BACKEND);
        const bool r9700_present = gpu_arch_present("gfx1201");
        const bool igpu_present = gpu_arch_present("gfx1151");
        hcp_adapter = hcp::Adapter(*hcp_mode, config, r9700_present, igpu_present,
                                   static_cast<uint64_t>(capacity));
        hcp_adapter.validate_weights(weights, r9700_present ? hcp::Device::R9700
                                                            : hcp::Device::Igpu);
        if (*hcp_mode != nano::hcp::Mode::Off) {
            std::printf("hcp: %s (%llu matrices, %.2f GiB packed)\n",
                        hcp_adapter.status().c_str(),
                        static_cast<unsigned long long>(hcp_adapter.matrices()),
                        static_cast<double>(hcp_adapter.payload_bytes()) /
                            (1024.0 * 1024.0 * 1024.0));
        }
        if (!gpu::check_pclq_memory(weights, capacity, have_drafter, r9700_present, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        gpu::Model* model = gpu::create_model(weights, error);
        if (model == nullptr) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        print_vram("after model");
        if (pclq_fixed)
            std::printf("resident model bytes=%zu\n", size_t(gpu::model_bytes(*model)));
        if (!eval_logits.empty()) {
            bool ok = write_eval_logits(*model, config, prompt_batch_file, eval_logits,
                                        capacity, chunk, error);
            gpu::destroy_model(model);
            if (!ok) std::fprintf(stderr, "evaluation failed: %s\n", error.c_str());
            return ok ? 0 : 1;
        }
        if (!dump_features_dir.empty()) {
            std::vector<std::vector<int32_t>> prompts;
            if (!read_prompt_batch(prompt_batch_file, prompts)) {
                std::printf("error: cannot read --prompt-batch %s\n", prompt_batch_file.c_str());
                gpu::destroy_model(model);
                return 2;
            }
            const std::vector<int64_t> tap_layers{1, 13, 25, 37, 49};
            for (int64_t layer : tap_layers) {
                if (layer < 0 || layer >= config.layers) {
                    std::printf("error: dump tap layer %lld is outside the target\n",
                                static_cast<long long>(layer));
                    gpu::destroy_model(model);
                    return 1;
                }
            }
            const std::vector<int32_t> stop{200001, 200008};
            const int64_t vocab = config.vocab;
            std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
            for (size_t sample = 0; sample < prompts.size(); ++sample) {
                const std::vector<int32_t>& prompt = prompts[sample];
                std::vector<int32_t> tokens = prompt;
                if (!features_only) {
                    sampler.reset(sampling, prompt);
                    gpu::Cache* gen_cache =
                        gpu::create_cache(config, static_cast<int64_t>(prompt.size()) + max_new + 1,
                                          error);
                    if (gen_cache == nullptr) {
                        std::printf("error: %s\n", error.c_str());
                        gpu::destroy_model(model);
                        return 1;
                    }
                    int64_t position = 0;
                    bool ok = true;
                    for (size_t offset = 0; offset < prompt.size(); offset += static_cast<size_t>(chunk)) {
                        const size_t rows =
                            std::min<size_t>(static_cast<size_t>(chunk), prompt.size() - offset);
                        const bool last = offset + rows >= prompt.size();
                        const std::span<const int32_t> batch(prompt.data() + offset, rows);
                        const std::span<float> out_logits =
                            last ? std::span<float>(logits.data(), logits.size())
                                 : std::span<float>();
                        if (!gpu::forward(*model, *gen_cache, batch, position, last ? 1 : -1,
                                          out_logits, error)) {
                            ok = false;
                            break;
                        }
                        position += static_cast<int64_t>(rows);
                    }
                    int32_t next = ok ? pick(logits) : 0;
                    for (int64_t step = 0; ok && step < max_new; ++step) {
                        if (next < 0) { error = "no eligible token"; ok = false; break; }
                        tokens.push_back(next);
                        if (std::find(stop.begin(), stop.end(), next) != stop.end()) break;
                        if (!gpu::forward_decode(*model, *gen_cache, next, position, logits,
                                                 error)) {
                            ok = false;
                            break;
                        }
                        ++position;
                        next = pick(logits);
                    }
                    gpu::destroy_cache(gen_cache);
                    if (!ok) {
                        std::printf("error: %s\n", error.c_str());
                        gpu::destroy_model(model);
                        return 1;
                    }
                }
                char name[64];
                std::snprintf(name, sizeof(name), "sample_%05zu.bin", sample);
                const std::string path = dump_features_dir + "/" + name;
                if (!dump_target_features(*model, config, tokens, tap_layers, path, dump_f32,
                                          error)) {
                    std::printf("error: %s\n", error.c_str());
                    gpu::destroy_model(model);
                    return 1;
                }
                std::printf("sample %zu: prompt %zu + generated %zu = %zu tokens -> %s\n", sample,
                            prompt.size(), tokens.size() - prompt.size(), tokens.size(),
                            path.c_str());
                std::fflush(stdout);
            }
            gpu::destroy_model(model);
            return 0;
        }
        gpu::Cache* cache = gpu::create_cache(config, capacity, error);
        if (cache == nullptr) {
            std::printf("error: %s\n", error.c_str());
            gpu::destroy_model(model);
            return 1;
        }
        print_vram("after cache");
        std::printf("weights %.2f GiB on device, KV cache %.2f MiB\n",
                    static_cast<double>(gpu::model_bytes(*model)) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(gpu::cache_bytes(*cache)) / (1024.0 * 1024.0));

        if (ppl) {
            // One extra cache so both attention paths see identical rows; the
            // logits of a chunk are scored before the next chunk is appended.
            const int64_t ppl_chunk = chunk < 256 ? chunk : 256;
            const bool ok = run_ppl(*model, config, prompt, capacity, ppl_chunk, error);
            gpu::destroy_cache(cache);
            gpu::destroy_model(model);
            if (!ok) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            return 0;
        }

        gpu::Drafter* device_drafter = nullptr;
        gpu::DrafterCache* device_drafter_cache = nullptr;
        if (have_drafter) {
            device_drafter = gpu::create_drafter(drafter_weights, error);
            if (device_drafter == nullptr) {
                std::printf("error: %s\n", error.c_str());
                gpu::destroy_cache(cache);
                gpu::destroy_model(model);
                return 1;
            }
            device_drafter_cache = gpu::create_drafter_cache(
                drafter_config, capacity, error, !pclq_cache.empty());
            if (device_drafter_cache == nullptr) {
                std::printf("error: %s\n", error.c_str());
                gpu::destroy_drafter(device_drafter);
                gpu::destroy_cache(cache);
                gpu::destroy_model(model);
                return 1;
            }
            std::printf("drafter %.2f MiB on device, drafter KV cache %.2f MiB\n",
                        static_cast<double>(gpu::drafter_bytes(*device_drafter)) /
                            (1024.0 * 1024.0),
                        static_cast<double>(gpu::drafter_cache_bytes(*device_drafter_cache)) /
                            (1024.0 * 1024.0));
        }

        const double start = now_seconds();
        int64_t position = 0;
        for (size_t offset = 0; !have_drafter && offset < prompt.size();
             offset += static_cast<size_t>(chunk)) {
            const size_t count = std::min<size_t>(static_cast<size_t>(chunk), prompt.size() - offset);
            const bool last = offset + count >= prompt.size();
            const std::span<const int32_t> batch(prompt.data() + offset, count);
            const std::span<float> out_logits =
                last ? std::span<float>(logits.data(), logits.size()) : std::span<float>();
            if (!gpu::forward(*model, *cache, batch, position, last ? 1 : -1, out_logits, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            hcp_adapter.observe({hcp::specialize::PlanPhase::Prefill,
                                 static_cast<uint32_t>(count),
                                 static_cast<uint32_t>(position + static_cast<int64_t>(count))});
            position += static_cast<int64_t>(count);
        }
        if (have_drafter) {
            std::vector<int64_t> taps(drafter_config.target_layer_ids.begin(),
                                      drafter_config.target_layer_ids.end());
            gpu::GpuSpecTarget spec_target(*model, *cache, config, taps, chunk);
            gpu::GpuSpecDrafter spec_drafter(*device_drafter, *device_drafter_cache, *model,
                                             drafter_config);
            SpeculativeResult result;
            AdaptiveDraftWidth adaptive_policy;
            std::unique_ptr<hcp::TxTarget> tx_target;
            SpecTarget* target = &spec_target;
            if (hcp_adapter.active()) {
                tx_target = std::make_unique<hcp::TxTarget>(spec_target, hcp_adapter, config, 0,
                                                            capacity);
                target = tx_target.get();
            }
            const double spec_start = now_seconds();
            bool ok;
            if (gpu_spec) {
                gpu::spec::Submit submit = nullptr;
#ifdef UKA_GLIMMER_AQL
                submit = uka_glimmer_submit_steps;
#endif
                ok = gpu::spec::decode(*model, *cache, config, *device_drafter,
                                       *device_drafter_cache, prompt, max_new,
                                       adaptive ? -1 : draft_width, eos, result, error, submit);
            } else if (adaptive) {
                ok = speculative_greedy_adaptive(*target, spec_drafter, prompt, max_new,
                                                 adaptive_policy, eos, result, error);
            } else {
                ok = speculative_greedy(*target, spec_drafter, prompt, max_new, draft_width, eos,
                                        result, error);
            }
            if (!ok) {
                std::printf("error: %s\n", error.c_str());
                gpu::destroy_drafter_cache(device_drafter_cache);
                gpu::destroy_drafter(device_drafter);
                gpu::destroy_cache(cache);
                gpu::destroy_model(model);
                return 1;
            }
            const double total = now_seconds() - spec_start;
            generated = result.tokens;
            const SpeculativeStats& stats = result.stats;
            if (pclq_fixed)
                std::printf("pclq speculative decode %.2f tok/s\n",
                            generated.size() / std::max(1e-9, stats.decode_seconds));
            const double rate = stats.accepted > 0
                                    ? static_cast<double>(stats.accepted) /
                                          std::max<double>(1.0, static_cast<double>(stats.drafted))
                                    : 0.0;
            if (adaptive) {
                std::printf("speculative width auto: final %lld, switches %lld, probes %lld, "
                            "rounds %lld (w0 %lld, w3 %lld, w7 %lld, w15 %lld), drafted %lld, "
                            "accepted %lld (%.1f%%), target forwards %lld, %.2f tok/s\n",
                            static_cast<long long>(stats.final_width),
                            static_cast<long long>(stats.width_switches),
                            static_cast<long long>(stats.probes),
                            static_cast<long long>(stats.rounds),
                            static_cast<long long>(stats.rounds_width_0),
                            static_cast<long long>(stats.rounds_width_3),
                            static_cast<long long>(stats.rounds_width_7),
                            static_cast<long long>(stats.rounds_width_15),
                            static_cast<long long>(stats.drafted),
                            static_cast<long long>(stats.accepted), 100.0 * rate,
                            static_cast<long long>(stats.target_forwards),
                            static_cast<double>(generated.size()) / std::max(1e-9, total));
            } else {
                std::printf("speculative width %lld: rounds %lld, drafted %lld, accepted %lld "
                            "(%.1f%%), target forwards %lld, %.2f tok/s\n",
                            static_cast<long long>(draft_width),
                            static_cast<long long>(stats.rounds),
                            static_cast<long long>(stats.drafted),
                            static_cast<long long>(stats.accepted), 100.0 * rate,
                            static_cast<long long>(stats.target_forwards),
                            static_cast<double>(generated.size()) / std::max(1e-9, total));
            }
            gpu::destroy_drafter_cache(device_drafter_cache);
            gpu::destroy_drafter(device_drafter);
        }
        const double prefill = now_seconds() - start;
        int32_t next = have_drafter ? 0 : pick(logits);
        const double ttft = now_seconds() - start;
        print_vram("after prefill");
        double replay_start = 0.0;
        const double decode_start = now_seconds();
        for (int64_t step = 0; !have_drafter && step < max_new; ++step) {
            if (next < 0) { std::printf("error: no eligible token\n"); return 1; }
            generated.push_back(next);
            if (!pclq_fixed && is_eos(next)) break;
            if (step == 1) replay_start = now_seconds();
            if (!gpu::forward_decode(*model, *cache, next, position, logits, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            hcp_adapter.observe({hcp::specialize::PlanPhase::Decode, 1,
                                 static_cast<uint32_t>(position + 1)});
            ++position;
            next = pick(logits);
        }
        const double decode_end = now_seconds();
        const double decode = decode_end - decode_start;
        if (pclq_fixed && !have_drafter) {
            std::printf("pclq prompt=%zu prefill_s=%.9f ttft_s=%.9f replays=%lld replay_s=%.9f\n",
                        prompt.size(), prefill, ttft, static_cast<long long>(max_new-1),
                        decode_end-replay_start);
        }
        print_vram("after decode");
        if (!have_drafter) {
            std::printf("gpu prefill %.3f s (%.1f tok/s), decode %.2f tok/s\n", prefill,
                        prefill > 0.0 ? static_cast<double>(prompt.size()) / prefill : 0.0,
                        !generated.empty() ? static_cast<double>(generated.size()) /
                                                 std::max(1e-9, decode)
                                           : 0.0);
        }
        gpu::destroy_cache(cache);
        gpu::destroy_model(model);
    }

    std::printf("prompt:");
    if (!pclq_fixed || prompt.size() < 2048) {
        for (int32_t id : prompt) std::printf(" %d", id);
    } else {
        std::printf(" %zu tokens", prompt.size());
    }
    std::printf("\ngenerated:");
    for (int32_t id : generated) std::printf(" %d", id);
    std::printf("\n");
    if (print_text) {
        std::printf("text: %s\n", tokenizer.decode(generated, true).c_str());
    }
    if (*hcp_mode != nano::hcp::Mode::Off && !cpu) {
        std::printf("hcp: %s\n", hcp_adapter.summary().c_str());
    }
    return 0;
}
