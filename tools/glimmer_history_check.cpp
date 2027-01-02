// Diagnostic only. Keep the target sequence intact and replace only the
// assistant's context rows, at the same absolute positions and lengths.
#include "uka/glimmer_loader.hpp"
#include "uka/glimmer_speculative_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace uka::glimmer;
constexpr int capacity = 4096, budget = 256, width = 3, donor_rows = 512;

void require(bool valid, const std::string& error) {
    if (!valid) throw std::runtime_error(error);
}

std::vector<int32_t> tokens(const std::string& line) {
    std::istringstream stream(line);
    std::vector<int32_t> ids;
    while (stream >> std::ws && !stream.eof()) {
        int32_t id;
        require((stream >> id) && id >= 0 && id < 202048, "invalid token ID");
        ids.push_back(id);
    }
    return ids;
}

struct Reference {
    std::vector<int32_t> prompt, generated;

    explicit Reference(const char* path) {
        std::ifstream log(path);
        for (std::string line; std::getline(log, line);) {
            if (line.starts_with("prompt: ")) {
                require(prompt.empty(), "duplicate prompt");
                prompt = tokens(line.substr(8));
                require(!prompt.empty(), "empty prompt");
            } else if (line.starts_with("generated: ")) {
                require(generated.empty(), "duplicate output");
                generated = tokens(line.substr(11));
                require(generated.size() == budget, "expected 256 reference tokens");
            }
        }
        require(log.eof() && !log.bad() && !generated.empty() && !prompt.empty() &&
                prompt.size() + budget + width <= donor_rows, "invalid short Plain log");
    }
};

class History final : public SpecDrafter {
    SpecDrafter& source_;
    const std::span<const float> donor_;
    const size_t stride_;
public:
    size_t rows = 0, changed = 0;
    History(SpecDrafter& source, std::span<const float> donor, size_t stride)
        : source_(source), donor_(donor), stride_(stride) {}

    int64_t block_size() const override { return source_.block_size(); }
    int64_t begin_prefill(int64_t n) override { return source_.begin_prefill(n); }
    void truncate(int64_t n) override { source_.truncate(n); }
    bool propose(int32_t anchor, int64_t pos, int64_t n, std::span<int32_t> out,
                 std::string& error) override {
        return source_.propose(anchor, pos, n, out, error);
    }
    bool append(std::span<const float> taps, int64_t first, std::string& error) override {
        require(first == int64_t(rows) && taps.size() % stride_ == 0, "non-contiguous context");
        if (!donor_.empty()) {
            require(rows * stride_ + taps.size() <= donor_.size(), "short donor");
            auto other = donor_.subspan(rows * stride_, taps.size());
            for (size_t offset = 0; offset < taps.size(); offset += stride_)
                changed += !std::equal(taps.begin() + offset, taps.begin() + offset + stride_,
                                       other.begin() + offset);
            taps = other;
        }
        rows += taps.size() / stride_;
        return source_.append(taps, first, error);
    }
};
} // namespace

int main(int argc, char** argv) try {
    using namespace uka::glimmer;
    if (argc < 7) {
        std::cerr << "usage: uka-glimmer-history-check MODEL DRAFTER CACHE|- BF16|- full.ids PLAIN.log...\n";
        return 2;
    }
    std::vector<Reference> panel;
    for (int i = 6; i < argc; ++i) panel.emplace_back(argv[i]);
    std::ifstream corpus(argv[5]);
    std::string line;
    for (int i = 0; i < 9; ++i)
        require(bool(std::getline(corpus, line)), "missing WikiText block");
    auto ids = tokens(line);
    require(ids.size() == donor_rows + 1, "invalid donor block");
    ids.pop_back();

    hipDeviceProp_t props{};
    require(hipGetDeviceProperties(&props, 0) == hipSuccess &&
            std::string_view(props.gcnArchName).starts_with("gfx1201"), "requires R9700");
    auto path = [](std::string name) { return name == "-" ? std::string{} : name; };
    const auto cache = path(argv[3]);
    GlimmerConfig cfg;
    GlimmerWeights weights;
    DrafterConfig dc;
    DrafterWeights dw;
    std::string error;
    require(load_glimmer_config(argv[1], cfg, error) &&
            load_glimmer_weights(argv[1], cfg, weights, error, nullptr, cache, path(argv[4])) &&
            load_drafter_config(argv[2], dc, error) && load_drafter_weights(argv[2], dc, dw, error) &&
            dw.validate(error) && gpu::check_pclq_memory(weights, capacity, true, true, error), error);
    require(dc.hidden == cfg.hidden && dc.vocab == cfg.vocab && !dc.target_layer_ids.empty(),
            "incompatible drafter");
    auto own = [&]<class T>(T* object, void (*destroy)(T*)) {
        require(object != nullptr, error);
        return std::unique_ptr<T, decltype(destroy)>(object, destroy);
    };
    auto model = own(gpu::create_model(weights, error), gpu::destroy_model);
    auto drafter = own(gpu::create_drafter(dw, error), gpu::destroy_drafter);
    const std::vector<int64_t> layers(dc.target_layer_ids.begin(), dc.target_layer_ids.end());
    const size_t stride = cfg.hidden * layers.size();
    std::vector<float> donor(donor_rows * stride, std::numeric_limits<float>::quiet_NaN());
    auto fresh = [&] {
        return own(gpu::create_cache(cfg, capacity, error), gpu::destroy_cache);
    };
    {
        auto kv = fresh();
        gpu::GpuSpecTarget target(*model, *kv, cfg, layers);
        for (int pos = 0; pos < donor_rows; pos += 256)
            require(target.prefill(std::span(ids).subspan(pos, 256), pos, {},
                                   std::span(donor).subspan(pos * stride, 256 * stride),
                                   false, error), error);
        require(std::ranges::all_of(donor, [](float x) { return std::isfinite(x); }),
                "nonfinite context");
        for (int row = 0; row < donor_rows; ++row)
            require(std::ranges::any_of(std::span(donor).subspan(row * stride, stride),
                                        [](float x) { return x != 0; }), "empty context row");
    }
    for (size_t i = 0; i < panel.size(); ++i) {
        const auto& ref = panel[i];
        for (int arm = 0; arm < 2; ++arm) {
            const bool replace = (i + arm) % 2;
            auto kv = fresh();
            auto history = own(gpu::create_drafter_cache(dc, capacity, error, !cache.empty()),
                               gpu::destroy_drafter_cache);
            gpu::GpuSpecTarget target(*model, *kv, cfg, layers);
            gpu::GpuSpecDrafter base(*drafter, *history, *model, dc);
            History control(base, replace ? std::span<const float>(donor) : std::span<const float>{},
                            stride);
            SpeculativeResult result;
            require(speculative_greedy(target, control, ref.prompt, budget, width, {}, result, error),
                    error);
            const auto& s = result.stats;
            require(result.tokens == ref.generated, "greedy ID mismatch");
            require(s.drafted == width * s.rounds && s.rounds + s.accepted >= budget &&
                    s.rounds + s.accepted <= budget + width &&
                    control.rows == ref.prompt.size() + s.rounds + s.accepted &&
                    (replace ? control.changed > 0 : control.changed == 0), "invalid history counts");
            std::cout << "history " << i << (replace ? " unrelated " : " matched ")
                      << s.rounds << ' ' << s.drafted << ' ' << s.accepted << ' '
                      << control.rows << ' ' << control.changed << " 256" << std::endl;
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "history check failed: " << e.what() << '\n';
    return 1;
}
