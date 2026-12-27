// PLE GGUF layout from MistVVK/llm-weight-tools (ple_export.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#include "uka/ple_q8_loader.hpp"
#include "uka/dfly2_export.hpp"
#include "gguf_index.hpp"
#include "float_bits.hpp"

#include <algorithm>
#include <fcntl.h>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uka {
namespace {

constexpr auto block = quant_spec(TensorType::Q8_0);

bool zero_bytes(std::span<const uint8_t> bytes) {
    return std::ranges::all_of(bytes, [](uint8_t byte) { return byte == 0; });
}

} // namespace

struct PleQ8Model::Impl {
    void* mapping = MAP_FAILED;
    size_t file_bytes = 0;
    const long page_size = ::sysconf(_SC_PAGESIZE);
    std::map<std::string, GgufTensor, std::less<>> tensors;

    ~Impl() {
        if (mapping != MAP_FAILED)
            ::munmap(mapping, file_bytes);
    }

    const GgufTensor* find(std::string_view name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

PleQ8Model::PleQ8Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PleQ8Model::~PleQ8Model() = default;
PleQ8Model::PleQ8Model(PleQ8Model&&) noexcept = default;
PleQ8Model& PleQ8Model::operator=(PleQ8Model&&) noexcept = default;

std::expected<PleQ8Model, std::string> PleQ8Model::load(const std::filesystem::path& path) {
    const auto error = [&](std::string_view reason) {
        return std::unexpected(path.string() + ": " + std::string(reason));
    };
    auto impl = std::make_unique<Impl>();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return error("cannot open PLE GGUF");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || uintmax_t(st.st_size) > PTRDIFF_MAX) {
        ::close(fd);
        return error("invalid PLE GGUF file size or type");
    }
    impl->file_bytes = static_cast<size_t>(st.st_size);
    impl->mapping = ::mmap(nullptr, impl->file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (impl->mapping == MAP_FAILED)
        return error("cannot mmap PLE GGUF");

    const std::span file(static_cast<const uint8_t*>(impl->mapping), impl->file_bytes);
    detail::GgufIndex index;
    std::string parse_error;
    if (!detail::read_gguf_index(file, path.string(), index, parse_error, true))
        return std::unexpected(std::move(parse_error));
    if (index.tensors.empty())
        return error("PLE GGUF contains no tensors");
    if (const auto format = index.metadata.find("strata.ple.format"); format != index.metadata.end()) {
        const auto* name = std::get_if<std::string>(&format->second);
        if (!name || *name != "Q8_0")
            return error("invalid strata.ple.format for PLE Q8_0");
    }

    std::ranges::sort(index.tensors, {}, &GgufTensor::data_offset);
    size_t end = index.header_end;
    size_t next = index.data_begin;
    for (auto& t : index.tensors) {
        if (t.ndims != 2 || t.type != TensorType::Q8_0)
            return error("expected a 2D Q8_0 tensor: " + t.name);
        if (t.data_offset != next)
            return error("incorrect PLE tensor offset: " + t.name);
        if (!zero_bytes(file.subspan(end, next - end)))
            return error("nonzero PLE GGUF padding");

        end = t.data_offset + t.nbytes;
        const size_t padding = (index.data_begin - end) & (index.alignment - 1);
        next = end + padding;
        const auto name = t.name;
        if (!impl->tensors.emplace(name, std::move(t)).second)
            return error("duplicate PLE tensor name: " + name);
    }
    if (end != file.size())
        return error("incorrect PLE GGUF payload length");
    return PleQ8Model(std::move(impl));
}

std::optional<PleQ8Shape> PleQ8Model::shape(std::string_view tensor) const {
    const auto* t = impl_ ? impl_->find(tensor) : nullptr;
    if (!t)
        return std::nullopt;
    return PleQ8Shape{size_t(t->dims[0]), t->dims[1]};
}

template<class T>
std::expected<void, std::string> PleQ8Model::decode(std::string_view tensor, std::span<const uint64_t> rows,
                                                  std::span<T> output) const {
    const auto* t = impl_ ? impl_->find(tensor) : nullptr;
    if (!t)
        return std::unexpected("unknown PLE tensor: " + std::string(tensor));
    const size_t columns = t->dims[0];
    const size_t row_bytes = t->nbytes / t->dims[1];
    if (output.size() % columns || output.size() / columns != rows.size())
        return std::unexpected("incorrect PLE output span length");
    // Each n-gram head names an unrelated short row. Let the filesystem
    // issue those reads together before validating the scales. A row
    // crossing a page boundary needs both pages. Advice is optional:
    // validation and decoding below always read the original mapping.
    if (rows.size() > 1 && impl_->page_size > 0 && row_bytes <= size_t(impl_->page_size)) {
        const size_t page = size_t(impl_->page_size);
        for (uint64_t row : rows) {
            if (row >= t->dims[1]) break; // Preserve the original error order.
            const size_t offset = t->data_offset + row * row_bytes;
            const size_t begin = offset - offset % page;
            (void)::madvise(static_cast<uint8_t*>(impl_->mapping) + begin,
                            offset - begin + row_bytes, MADV_WILLNEED);
        }
    }
    for (uint64_t row : rows) {
        if (row >= t->dims[1])
            return std::unexpected("PLE row index out of range");
        const auto* encoded = t->ptr + row * row_bytes;
        for (size_t offset = 0; offset < row_bytes; offset += block.block_bytes) {
            if ((detail::le<uint16_t>(encoded + offset) & 0x7c00u) == 0x7c00u)
                return std::unexpected("nonfinite PLE Q8_0 scale");
        }
    }
    for (uint64_t row : rows) {
        const auto* encoded = t->ptr + row * row_bytes;
        for (size_t col = 0; col < columns; col += block.block_elems, encoded += block.block_bytes) {
            const float scale = dfly2_f16_to_f32(detail::le<uint16_t>(encoded));
            const size_t count = std::min(columns - col, size_t(block.block_elems));
            const auto* quants = encoded + sizeof(uint16_t);
            for (size_t i = 0; i < count; ++i) {
                const float value = scale * std::bit_cast<int8_t>(quants[i]);
                if constexpr (std::is_same_v<T, float>)
                    output[col + i] = value;
                else
                    output[col + i] = detail::f32_to_bf16_bits(value);
            }
        }
        output = output.subspan(columns);
    }
    return {};
}

std::expected<void, std::string> PleQ8Model::lookup(std::string_view tensor, std::span<const uint64_t> rows,
                                                  std::span<float> output) const {
    return decode(tensor, rows, output);
}

std::expected<void, std::string> PleQ8Model::lookup_bf16(std::string_view tensor, std::span<const uint64_t> rows,
                                                       std::span<uint16_t> output) const {
    return decode(tensor, rows, output);
}

} // namespace uka
