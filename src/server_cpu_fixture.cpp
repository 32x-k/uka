#include "uka/server.hpp"

#include <cstdio>
#include <cstdlib>

namespace uka {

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

void UkaEngine::set_sampling(const SamplingParams&) {}
bool UkaEngine::prefill_tokens_cached(const std::vector<int32_t>& ids, int32_t& next,
                                     int& cache_hit, std::string&, const std::vector<VisionInjection>*) {
    print_ids(ids);
    next = tok_.encode("A").at(0);
    cache_hit = 2;
    return true;
}
bool UkaEngine::forward_token(int32_t, int32_t& next, std::string&, bool) {
    next = tok_.eos_id();
    return true;
}
bool UkaEngine::save_checkpoint(const std::string&, std::string&, int32_t, bool, bool) { std::abort(); }
bool UkaEngine::speculative_step(int32_t, std::vector<int32_t>&, int&, int&, std::string&) { std::abort(); }
bool VisionEncoder::encode_image_bytes(const uint8_t*, size_t, std::vector<float>&, int&, hipStream_t,
                                      std::string&) { std::abort(); }
bool VisionEncoder::encode_image_file(const std::string&, std::vector<float>&, int&, hipStream_t,
                                     std::string&) { std::abort(); }

} // namespace uka

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    uka::UkaEngine engine;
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
    uka::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = std::atoi(argv[2]);
    return uka::run_http_server(engine, cfg);
}
