// TWX1 format from MistVVK/llm-weight-tools (twindex_fit.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#include "uka/twx_loader.hpp"
#include "float_bits.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace uka {

std::expected<TwxModel, std::string> TwxModel::load(const std::filesystem::path& path,
                                                    const TwxVerifyOptions& options) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto error = [&](std::string_view reason) {
        return std::unexpected(path.string() + ": " + std::string(reason));
    };
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff file_bytes = file.tellg();
    if (!file)
        return error("cannot open or size TWX1 file");
    std::array<uint8_t, TWX_HEADER_SIZE> header{};
    if (file_bytes < std::streamoff(TWX_HEADER_SIZE) || !file.seekg(0) || !file.read(reinterpret_cast<char*>(header.data()), header.size()))
        return error("truncated TWX1 header");
    if (!std::equal(TWX_MAGIC.begin(), TWX_MAGIC.end(), header.begin()))
        return error("invalid TWX1 magic");
    if (detail::le<uint32_t>(header.data() + 4) != TWX_VERSION)
        return error("unsupported TWX1 version");
    if (std::ranges::any_of(std::span(header).subspan(60), [](uint8_t b) { return b != 0; }))
        return error("nonzero TWX1 header padding");

    TwxModel model;
    std::copy_n(header.data() + 8, model.indexer_sha256_.size(), model.indexer_sha256_.begin());
    model.layers_ = detail::le<uint32_t>(header.data() + 40);
    model.dim_ = detail::le<uint32_t>(header.data() + 44);
    model.proj_ = detail::le<uint32_t>(header.data() + 48);
    model.rot_ = detail::le<uint32_t>(header.data() + 52);
    model.flags_ = detail::le<uint32_t>(header.data() + 56);
    if (!model.layers_ || !model.proj_ || model.proj_ > model.dim_ ||
        model.rot_ > model.dim_ || model.rot_ % 2 || model.flags_ > 2 ||
        (model.flags_ == 2 && !std::has_single_bit(model.proj_)))
        return error("invalid TWX1 geometry or flags");
    if ((options.expected_layers && *options.expected_layers != model.layers_) ||
        (options.expected_dim && *options.expected_dim != model.dim_) ||
        (options.expected_proj && *options.expected_proj != model.proj_) ||
        (options.expected_rot && *options.expected_rot != model.rot_) ||
        (options.expected_flags && *options.expected_flags != model.flags_))
        return error("TWX1 geometry or flags mismatch");
    if (options.expected_indexer_sha256 && *options.expected_indexer_sha256 != model.indexer_sha256_)
        return error("TWX1 indexer SHA-256 mismatch");

    const auto body_bytes = uint64_t(file_bytes - TWX_HEADER_SIZE);
    const auto count = body_bytes / sizeof(float);
    const uint64_t groups = uint64_t(model.layers_) * model.dim_;
    if (body_bytes % sizeof(float) || count % groups ||
        count / groups != 1 + 2 * uint64_t(model.proj_) || count > model.body_.max_size())
        return error("incorrect TWX1 body length");
    model.body_.resize(count);
    if (!file.read(reinterpret_cast<char*>(model.body_.data()), body_bytes) ||
        file.peek() != std::char_traits<char>::eof() || file.bad())
        return error("could not read exact TWX1 body");
    for (float& value : model.body_) {
        if constexpr (std::endian::native == std::endian::big)
            value = detail::le<float>(reinterpret_cast<const uint8_t*>(&value));
        if (!std::isfinite(value))
            return error("nonfinite TWX1 body value");
    }
    return model;
}

std::optional<TwxLayer> TwxModel::layer(size_t index) const {
    if (index >= layers_ || body_.empty())
        return std::nullopt;
    const size_t matrix_size = size_t(dim_) * proj_;
    const auto data = body().subspan(index * (dim_ + 2 * matrix_size));
    return TwxLayer{data.first(dim_), data.subspan(dim_, matrix_size),
                    data.subspan(dim_ + matrix_size, matrix_size)};
}

} // namespace uka
