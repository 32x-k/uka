#include "uka/server.hpp"

#include <cstdio>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>

namespace uka {

// Friend seam declared in vision.hpp: the fixture can accept syntactically
// valid image data URIs without touching the GPU-backed encoder.
struct VisionEncoderTestAccess {
    static void mark_configured(VisionEncoder& v) { v.configured_ = true; }
};

// The HTTP server and tokenizer are real. Keep model execution off the GPU
// and expose exactly the token IDs handed to prefill.
UkaEngine::~UkaEngine() = default;
GgufModel::~GgufModel() = default;
UkaRuntime::~UkaRuntime() = default;
MtpDrafter::~MtpDrafter() = default;
DFlash2Drafter::~DFlash2Drafter() = default;
VisionEncoder::~VisionEncoder() = default;
Dfly2ShardWriter::~Dfly2ShardWriter() = default;
Dfly2Safetensors::~Dfly2Safetensors() = default;
void SharedBuffer::free() {}

static void print_ids(const std::vector<int32_t>& ids) {
    for (int32_t id : ids) std::printf("%d ", id);
    std::puts("");
    std::fflush(stdout);
}

namespace {
int single_steps = 0;
std::array<int, kPlainBatchSlots> batch_steps{};

void decode_delay() {
    if (const char* value = std::getenv("UKA_FIXTURE_DECODE_DELAY_MS")) {
        const int ms = std::atoi(value);
        if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

int prefill_delay_ms() {
    if (const char* value = std::getenv("UKA_FIXTURE_PREFILL_DELAY_MS")) {
        const int ms = std::atoi(value);
        if (ms > 0) return ms;
    }
    return 0;
}

void record_batch_width(std::size_t width) {
    if (const char* path = std::getenv("UKA_FIXTURE_BATCH_STATS")) {
        std::ofstream out(path, std::ios::app);
        out << width << '\n';
    }
}

bool prefix_checkpoint_autosave_enabled() {
    const char* legacy = std::getenv("UKA_CKPT_AUTOSAVE");
    const char* feature = std::getenv("UKA_PREFIX_CHECKPOINT");
    return (legacy && legacy[0] == '1') || (feature && feature[0] == '1');
}

void store_fixed_prefix_checkpoint(CheckpointStore& store, const std::vector<int32_t>& ids,
                                   int fixed_prefix_pos) {
    if (!prefix_checkpoint_autosave_enabled() || fixed_prefix_pos <= 0 ||
        fixed_prefix_pos > static_cast<int>(ids.size())) return;
    SequenceCheckpoint ck;
    ck.tokens.assign(ids.begin(), ids.begin() + fixed_prefix_pos);
    ck.cur_pos = fixed_prefix_pos;
    char auto_key[32];
    std::snprintf(auto_key, sizeof(auto_key), "auto:%016llx",
                  static_cast<unsigned long long>(ckpt_hash_tokens(ck.tokens)));
    ck.key = auto_key;
    ck.fixed_prefix_boundary = true;
    ck.cache_identity = "fixture";
    store.put(std::move(ck));
}
} // namespace

bool UkaEngine::set_sampling(const SamplingParams& p) { return p.valid(); }
double UkaEngine::model_bpw() const { return 0.0; }
bool UkaEngine::prefill_tokens_cached(const std::vector<int32_t>& ids, int32_t& next,
                                     int& cache_hit, std::string&, const std::vector<VisionInjection>*,
                                     PrefixCacheObservation* observation, int fixed_prefix_pos,
                                     const std::vector<int>*) {
    const std::vector<int32_t> prior_cached_ids = cached_tokens_;
    const char* mode = std::getenv("UKA_FIXTURE_CACHE_MODE");
    if (mode && std::string(mode) == "stateful") {
        size_t overlap = 0;
        const size_t limit = std::min(prior_cached_ids.size(), ids.size());
        while (overlap < limit && prior_cached_ids[overlap] == ids[overlap]) ++overlap;
        const bool reusable = !prior_cached_ids.empty() &&
            prior_cached_ids.size() < ids.size() && overlap == prior_cached_ids.size();
        const size_t live_hit = reusable ? prior_cached_ids.size() : 0;

        size_t ck_hit = 0;
        const SequenceCheckpoint* ck = ckpt_store_.best_prefix_match_aligned(
            ids, ck_hit, 1024, true, "fixture", false);
        std::string checkpoint_key;
        if (ck && ck_hit > live_hit) checkpoint_key = ck->key;
        cache_hit = static_cast<int>(std::max(live_hit, ck_hit));
        if (!checkpoint_key.empty()) ckpt_store_.note_hit(checkpoint_key);
        if (observation) {
            observation->first_diff_pos = cache_hit > 0
                ? (static_cast<size_t>(cache_hit) < ids.size() ? cache_hit : -1)
                : (!prior_cached_ids.empty() && overlap < ids.size() ? static_cast<int>(overlap) : -1);
            if (cache_hit > 0) observation->miss_reason = "none";
            else if (prior_cached_ids.empty() && ckpt_store_.size() == 0) observation->miss_reason = "cold";
            else observation->miss_reason = "prefix_mismatch";
        }
    } else {
        cache_hit = 2;
        if (observation) {
            observation->first_diff_pos = -1;
            observation->miss_reason = "none";
        }
    }

    if (fixed_prefix_pos > cache_hit) {
        store_fixed_prefix_checkpoint(ckpt_store_, ids, fixed_prefix_pos);
    }

    const int new_prefill = std::max(0, static_cast<int>(ids.size()) - cache_hit);
    report_prefill_progress(0, new_prefill);
    const int delay_ms = prefill_delay_ms();
    if (delay_ms > 0 && new_prefill > 0) {
        const int slices = std::min(4, delay_ms);
        for (int slice = 0; slice < slices; ++slice) {
            const int slice_ms = delay_ms / slices + (slice < delay_ms % slices ? 1 : 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(slice_ms));
            report_prefill_progress((slice + 1) * new_prefill / slices, new_prefill);
        }
    } else if (new_prefill > 0) {
        report_prefill_progress(new_prefill, new_prefill);
    }

    print_ids(ids);
    single_steps = 0;
    batch_steps.fill(0);
    if (const char* output = std::getenv("UKA_FIXTURE_OUTPUT"); output && *output) {
        const auto scripted = tok_.encode(output);
        next = scripted.empty() ? tok_.eos_id() : scripted.at(0);
    } else {
        next = tok_.encode("A").at(0);
    }

    cached_tokens_ = ids;
    cur_pos_ = static_cast<int>(ids.size());
    return true;
}
bool UkaEngine::forward_token(int32_t token, int32_t& next, std::string&, bool) {
    decode_delay();
    ++single_steps;
    if (const char* output = std::getenv("UKA_FIXTURE_OUTPUT"); output && *output) {
        const auto scripted = tok_.encode(output);
        next = single_steps >= static_cast<int>(scripted.size()) ? tok_.eos_id() : scripted.at(size_t(single_steps));
    } else {
        next = single_steps >= 4 ? tok_.eos_id() : token + 1;
    }
    cached_tokens_.push_back(token);
    cur_pos_ = static_cast<int>(cached_tokens_.size());
    return true;
}
bool UkaEngine::plain_batch_capable() const { return true; }
bool UkaEngine::seed_batch_slot(std::size_t slot, std::string&) {
    if (slot < batch_steps.size()) batch_steps[slot] = 0;
    return true;
}
bool UkaEngine::reset_batch_slot(std::size_t slot, std::string&) {
    if (slot < batch_steps.size()) batch_steps[slot] = 0;
    return true;
}
bool UkaEngine::forward_batch_plain(const std::vector<BatchReq>& requests,
                                    std::vector<int32_t>& next_tokens, std::string&) {
    decode_delay();
    record_batch_width(requests.size());
    next_tokens.clear();
    next_tokens.reserve(requests.size());
    for (const BatchReq& req : requests) {
        if (req.slot >= batch_steps.size()) return false;
        const int steps = ++batch_steps[req.slot];
        if (const char* output = std::getenv("UKA_FIXTURE_OUTPUT"); output && *output) {
            const auto scripted = tok_.encode(output);
            next_tokens.push_back(steps >= static_cast<int>(scripted.size()) ? tok_.eos_id() : scripted.at(size_t(steps)));
        } else {
            next_tokens.push_back(steps >= 4 ? tok_.eos_id() : req.token_id + 1);
        }
    }
    return true;
}
bool UkaEngine::checkpoint_identity_ready() const { return true; }
// The fixture models the GGUF prefix-cache contract (no branch-point chunking).
bool UkaEngine::prefill_branch_points_supported() const { return false; }
bool UkaEngine::save_checkpoint(const std::string& key, std::string&, int32_t next_token_hint, bool,
                                bool, bool fixed_prefix_boundary, bool decode_produced) {
    SequenceCheckpoint ck;
    if (key.empty()) {
        char auto_key[32];
        std::snprintf(auto_key, sizeof(auto_key), "auto:%016llx",
                      static_cast<unsigned long long>(ckpt_hash_tokens(cached_tokens_)));
        ck.key = auto_key;
    } else {
        ck.key = key;
    }
    ck.tokens = cached_tokens_;
    ck.cur_pos = cur_pos_;
    ck.next_token_hint = next_token_hint;
    ck.fixed_prefix_boundary = fixed_prefix_boundary;
    ck.decode_produced = decode_produced;
    ck.cache_identity = "fixture";
    return ckpt_store_.put(std::move(ck));
}
bool UkaEngine::clear_runtime_cache(std::string& err) {
    cached_tokens_.clear();
    cur_pos_ = 0;
    ckpt_store_.clear();
    if (ckpt_disk_enabled_ && !ckpt_disk_.clear()) {
        err = "failed to remove one or more disk checkpoint entries";
        return false;
    }
    single_steps = 0;
    batch_steps.fill(0);
    return true;
}
bool UkaEngine::speculative_step(int32_t, std::vector<int32_t>&, int&, int&, std::string&) { std::abort(); }
bool VisionEncoder::encode_image_bytes(const uint8_t*, size_t, std::vector<float>& out_embeds,
                                      int& out_n_tokens, hipStream_t, std::string&) {
    out_n_tokens = 1;
    out_embeds.assign(size_t(VisionEncoder::kProjDim), 0.0f);
    return true;
}
bool VisionEncoder::encode_image_file(const std::string&, std::vector<float>&, int&, hipStream_t,
                                     std::string&) { std::abort(); }

} // namespace uka

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    uka::UkaEngine engine;
    engine.configure_prefix_checkpoint_store_from_env();
    auto& tokenizer = const_cast<uka::BpeTokenizer&>(engine.tokenizer());
    std::string err;
    if (!tokenizer.load_from_gguf(argv[1], err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    // Reference encodings for the fixed test message. The first uses the same
    // boundaries as the original server.
    std::vector<int32_t> ids;
    for (const char* piece : {"<|im_start|>user\n", "Hello", "<|im_end|>\n", "<|im_start|>assistant\n"}) {
        auto encoded = tokenizer.encode(piece);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
    }
    uka::print_ids(ids);
    const auto newline = tokenizer.encode("\n\n");
    for (const std::string tag : {"<think>", "</think>"}) {
        // Find the dedicated vocabulary entry independently of encode().
        uint32_t id = 0;
        while (id < tokenizer.vocab_size() && tokenizer.decode(id) != tag) ++id;
        if (id == tokenizer.vocab_size()) {
            std::fprintf(stderr, "Tokenizer does not have the dedicated token %s\n", tag.c_str());
            return 1;
        }
        ids.push_back(static_cast<int32_t>(id));
        ids.insert(ids.end(), newline.begin(), newline.end());
    }
    uka::print_ids(ids);
    if (const char* vision = std::getenv("UKA_FIXTURE_VISION"); vision && *vision) {
        uka::VisionEncoderTestAccess::mark_configured(engine.vision());
    }
    uka::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    if (const char* host = std::getenv("UKA_FIXTURE_BIND_HOST"); host && *host) cfg.host = host;
    cfg.port = std::atoi(argv[2]);
    if (const char* mb = std::getenv("UKA_HTTP_MAX_BATCH")) cfg.max_batch_size = std::atoi(mb);
    if (const char* format = std::getenv("UKA_TOOL_CALL_FORMAT")) {
        const std::string value(format);
        if (value == "xml" || value == "native" || value == "native-xml") {
            cfg.tool_call_format = uka::ToolCallPromptFormat::NativeXml;
        } else if (value == "json" || value == "legacy" || value == "legacy-json") {
            cfg.tool_call_format = uka::ToolCallPromptFormat::LegacyJson;
        }
    }
    cfg.translate = uka::translate_config_from_env();
    const int status = uka::run_http_server(engine, cfg);
    // Keep the process alive so shutdown tests can distinguish worker
    // cleanup from the OS closing all descriptors at process exit.
    if (std::getenv("UKA_FIXTURE_HOLD_AFTER_RETURN")) std::getchar();
    return status;
}
