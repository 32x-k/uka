// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "uka/mix_reader.hpp"
#include "common.hpp"
#include "../sha256.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <optional>
#include <ranges>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace uka::mix {
namespace {

using detail::le;
using detail::product;
using detail::require;

constexpr size_t align_meta = 8;
constexpr size_t align_data = 2 * 1024 * 1024;
constexpr size_t align_layer = 4096;
constexpr size_t align_plane = 256;
constexpr uint32_t tiled = 0, table = 1;

size_t align_up(size_t n, size_t boundary) {
    const size_t pad = (size_t{0} - n) & (boundary - 1);
    require(pad <= SIZE_MAX - n, "aligned offset overflows");
    return n + pad;
}

// Records are read from already bounds-checked spans, in ABI field order.
struct Wire {
    const uint8_t* next;

    template<class T> void read(T& v) {
        v = le<T>(next);
        next += sizeof(v);
    }
    template<class T, size_t N> void read(T (&v)[N]) {
        for (auto& item : v)
            read(item);
    }
    template<class... T> void fields(T&... v) { (read(v), ...); }

    void read(MixSection& v) {
        fields(v.offset, v.count);
    }
    void read(MixHeader& v) {
        fields(v.magic, v.version, v.file_bytes, v.arch_id, v.model_name);
        fields(v.quant, v.recipe, v.created_by, v.str, v.meta);
        fields(v.dir, v.plane, v.enc, v.vocab, v.prof);
        fields(v.data, v.reserved);
    }
    void read(MixMetaKv& v) {
        fields(v.key, v.type, v.reserved, v.value);
    }
    void read(MixDirEntry& v) {
        fields(v.name, v.quant, v.origin, v.encoding, v.rank);
        fields(v.shape, v.layer, v.expert, v.slot, v.n_planes);
        fields(v.plane_first, v.offset, v.bytes, v.reserved);
    }
    void read(MixPlane& v) {
        fields(v.offset, v.bytes);
    }
    void read(MixEncPlane& v) {
        fields(v.role, v.dtype, v.kind, v.block, v.extent);
    }
    void read(MixEncoding& v) {
        fields(v.scheme, v.transform, v.n_planes, v.reserved, v.planes);
    }
    void read(MixVocabHeader& v) {
        fields(v.kind, v.n_tokens, v.n_merges, v.n_steps, v.tok_text);
        fields(v.tok_score, v.tok_type, v.merge, v.step, v.bos);
        fields(v.eos, v.eot, v.pad_id, v.unk, v.sep);
        fields(v.add_bos, v.add_eos, v.chat_template, v.flags, v.reserved);
    }
    void read(MixVocabStep& v) {
        fields(v.kind, v.flags, v.arg0, v.arg1, v.iarg);
    }
    void read(MixProfileRec& v) {
        fields(v.layer, v.expert, v.share, v.reserved);
    }
};

template<class T>
T record_at(Bytes raw, size_t index = 0) {
    T record{};
    Wire{raw.data() + index * sizeof(T)}.read(record);
    return record;
}

bool all_zero(const auto& range) {
    return std::ranges::all_of(range, [](auto v) { return v == 0; });
}

// A MAD1 directory can have thousands of small alignment gaps spread
// across a multi-GiB file. Check independent mapped ranges concurrently,
// then report the first bad gap in directory order.
struct Padding {
    Bytes bytes;
    size_t entry;
};

void validate_padding(const std::vector<Padding>& gaps, const std::vector<MixEntry>& entries) {
    if (gaps.empty()) return;
    constexpr size_t workers = 8;
    std::atomic<size_t> next{0};
    std::array<size_t, workers> failures;
    failures.fill(gaps.size());
    auto check = [&](size_t worker) {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= gaps.size()) return;
            if (!all_zero(gaps[i].bytes)) {
                failures[worker] = i;
                return;
            }
        }
    };
    if (gaps.size() >= 512) {
        std::jthread threads[workers - 1];
        for (size_t i = 1; i < workers; ++i) {
            try {
                threads[i - 1] = std::jthread(check, i);
            } catch (const std::system_error&) {
                break;
            }
        }
        check(0);
    } else {
        check(0);
    }
    const size_t bad = std::ranges::min(failures);
    if (bad != gaps.size())
        throw MixError(std::string(entries[gaps[bad].entry].name) + ": non-zero padding or overlapping spans");
}

bool valid_utf8(std::string_view text) {
    for (size_t i = 0; i < text.size();) {
        const auto lead = static_cast<uint8_t>(text[i++]);
        if (lead < 0x80)
            continue;
        if (lead < 0xc2 || lead > 0xf4)
            return false;
        const size_t tail = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (tail > text.size() - i)
            return false;
        const auto next = static_cast<uint8_t>(text[i]);
        if ((lead == 0xe0 && next < 0xa0) || (lead == 0xed && next >= 0xa0) ||
            (lead == 0xf0 && next < 0x90) || (lead == 0xf4 && next >= 0x90))
            return false;
        for (size_t end = i + tail; i < end; ++i) {
            if ((static_cast<uint8_t>(text[i]) & 0xc0) != 0x80)
                return false;
        }
    }
    return true;
}

void check_fixed(std::span<const char> raw) {
    const auto nul = std::ranges::find(raw, '\0');
    require(nul != raw.end() && all_zero(std::ranges::subrange(nul, raw.end())),
            "encoding fixed string lacks a NUL terminator or zero padding");
    require(valid_utf8({raw.data(), size_t(nul - raw.begin())}), "invalid encoding UTF-8");
}

std::string sha256(Bytes bytes) {
    char hex[65];
    uka::detail::sha256_hex(bytes.data(), bytes.size(), hex);
    return hex;
}

auto directory_key(const MixEntry& e) {
    const auto& d = e.record;
    return std::tuple(d.layer, d.expert >= 0,
                      d.expert < 0 ? e.name : std::string_view{}, d.expert, d.slot);
}

void check_encoding(const MixEncoding& ev, const MixEntry& e, bool strict) {
    const std::string_view scheme(ev.scheme), transform(ev.transform);
    const auto& p = ev.planes;
    const auto dtype = [](const MixEncPlane& plane) { return static_cast<DType>(plane.dtype); };
    const auto expect = [&](size_t i, std::string_view role, DType dt, uint32_t kind,
                            int64_t b0, int64_t b1, int64_t e0 = 0, int64_t e1 = 0) {
        require(i < size_t(ev.n_planes) && p[i].role == role && dtype(p[i]) == dt &&
                p[i].kind == kind && p[i].block[0] == b0 && p[i].block[1] == b1 &&
                p[i].extent[0] == e0 && p[i].extent[1] == e1, "invalid encoding plane descriptor");
    };

    const auto bits = dtype_bits(dtype(p[0]));
    if (scheme == "plain") {
        require(transform.empty() && ev.n_planes == 1 && bits >= 8, "invalid plain encoding");
        expect(0, "codes", dtype(p[0]), tiled, 1, 1);
        return;
    }
    require(e.record.rank == 2 && e.cols % BLOCK_K == 0, "quantized entry needs rank 2 and K divisible by 128");
    if (scheme == "i8") {
        require((transform.empty() || transform == "fwht128") && ev.n_planes == 2, "invalid i8 encoding");
        expect(0, "codes", DType::i8, tiled, 1, 1);
        expect(1, "scale", DType::bf16, tiled, 1, BLOCK_K);
        return;
    }
    const bool mad1 = scheme == "mix.mad1";
    require((mad1 || scheme == "mix.madg") && transform == "fwht128", "unknown scheme or transform");
    require(ev.n_planes >= 3 && ev.n_planes <= (mad1 ? 4 : 3), "invalid MAD plane count");
    const auto g = p[0].block[0], run = p[1].block[0], state = p[1].block[1];
    require(mad1 ? g == 1 : (g == 2 || g == 4), "invalid MAD group width");
    require(bits >= 2 && bits <= (mad1 ? 6u : 7u), "invalid MAD code width");
    require(run >= 16 && run <= 256 && std::has_single_bit(uint64_t(run)) && e.rows % size_t(run) == 0,
            "invalid MAD run_rows");
    require(state > bits && state <= MAX_STATE_BITS && bits * run / g >= state, "invalid MAD state width");
    expect(0, "codes", dtype(p[0]), tiled, g, 1);
    expect(1, "trellis.madg", DType::u32, table, run, state, g, 2);
    const bool row_scale = dtype(p[2]) == DType::f32;
    if (mad1 && !row_scale) {
        require(ev.n_planes == 3, "BF16 scales cannot use scale.col");
        expect(2, "scale", DType::bf16, tiled, 1, BLOCK_K);
    } else {
        expect(2, "scale", DType::f32, tiled, 1, 0);
        if (ev.n_planes == 4)
            expect(3, "scale.col", DType::f32, tiled, 0, BLOCK_K);
    }

    if (strict) {
        const bool recipe = mad1
            ? ((bits == 2 ? state == 15 : state == 16) || state == 10 || state == 12)
            : (g == 2 ? (bits <= 3 && (state == 10 || state == 11))
                      : (bits >= 4 && (state == 10 || state == 12 || state == 14 || state == 15)));
        require(recipe, "MAD recipe is outside strict_v1");
        require(e.record.expert < 0 || (run == 256 && row_scale && ev.n_planes == 3),
                "strict_v1 experts require run_rows=256 and RowF32 scales");
    }
}

} // namespace

struct MixReader::Impl {
    void* mapping = MAP_FAILED;
    Bytes file;
    MixHeader header{};
    struct StringRecord { std::string_view value; bool used; };
    std::unordered_map<uint64_t, StringRecord> strings;
    std::map<std::string_view, MetaValue> meta;
    std::vector<MixEncoding> encodings;
    std::vector<MixEntry> entries;
    std::unordered_map<std::string_view, size_t> names;
    std::optional<MixVocab> vocab;
    std::vector<MixProfileRec> profile;

    ~Impl() {
        if (mapping != MAP_FAILED)
            ::munmap(mapping, file.size());
    }

    void map(const std::filesystem::path& path);
    Bytes span(uint64_t offset, uint64_t count) const {
        require(offset <= file.size() && count <= file.size() - offset, "span outside file");
        return file.subspan(size_t(offset), size_t(count));
    }
    Bytes section(MixSection s, size_t stride = 1) const {
        require(s.count <= file.size() / stride, "section count outside file");
        return span(s.offset, s.count * stride);
    }
    void gap(size_t cur, size_t next) const {
        require(cur <= next && all_zero(span(cur, next - cur)), "non-zero padding or overlapping spans");
    }
    size_t place(size_t cur, uint64_t offset, uint64_t count, size_t stride,
                 size_t align, size_t limit) const;
    void parse(bool strict);
    void parse_strings();
    std::string_view use_string(uint64_t offset);
    void parse_meta();
    void parse_encodings();
    void parse_directory(bool strict);
    void parse_vocab();
    void parse_profile();

    MixPlane plane(uint64_t index) const {
        return record_at<MixPlane>(section(header.plane, sizeof(MixPlane)), size_t(index));
    }
};

void MixReader::Impl::map(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        throw MixError("open: " + std::error_code(errno, std::generic_category()).message());
    struct stat st{};
    const bool valid = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                       st.st_size >= static_cast<off_t>(sizeof(MixHeader)) && uint64_t(st.st_size) <= SIZE_MAX;
    if (valid)
        mapping = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_error = errno;
    ::close(fd);
    require(valid, "expected a regular file at least 248 bytes long");
    if (mapping == MAP_FAILED)
        throw MixError("mmap: " + std::error_code(map_error, std::generic_category()).message());
    file = {static_cast<const uint8_t*>(mapping), size_t(st.st_size)};
}

size_t MixReader::Impl::place(size_t cur, uint64_t offset, uint64_t count, size_t stride,
                              size_t align, size_t limit) const {
    if (!count) {
        require(offset == 0, "empty section has a non-zero offset");
        return cur;
    }
    const size_t want = align_up(cur, align);
    require(offset == want && offset <= limit && count <= (limit - offset) / stride,
            "noncanonical offset or range outside section");
    gap(cur, want);
    return want + size_t(count) * stride;
}

void MixReader::Impl::parse(bool strict) {
    header = record_at<MixHeader>(file);
    require(header.magic == MIX_MAGIC && header.version == MIX_VERSION, "bad MIX1 magic or version");
    require(header.file_bytes == file.size() && all_zero(header.reserved), "bad file size or header reserved field");
    require(header.str.count != 0, "missing string section");
    require((header.dir.count == 0) == (header.data.count == 0), "directory/data presence mismatch");
    size_t end = sizeof(MixHeader);
    end = place(end, header.str.offset, header.str.count, 1, 1, file.size());
    for (const auto& [s, stride] : {std::pair{header.meta, sizeof(MixMetaKv)}, {header.dir, sizeof(MixDirEntry)},
                                   {header.plane, sizeof(MixPlane)}, {header.enc, sizeof(MixEncoding)},
                                   {header.vocab, size_t{1}}, {header.prof, sizeof(MixProfileRec)}})
        end = place(end, s.offset, s.count, stride, align_meta, file.size());
    end = place(end, header.data.offset, header.data.count, 1, align_data, file.size());
    require(end == file.size(), "trailing bytes after final section");

    parse_strings();
    for (auto offset : {header.arch_id, header.model_name, header.quant, header.recipe, header.created_by})
        use_string(offset);
    parse_meta();
    parse_encodings();
    parse_directory(strict);
    parse_vocab();
    parse_profile();
    for (const auto& [offset, s] : strings)
        require(offset == 0 || s.used, "unreferenced string");
}

void MixReader::Impl::parse_strings() {
    const auto raw = section(header.str);
    require(raw.front() == 0 && raw.back() == 0, "string section must start and end with NUL");
    const std::string_view blob(reinterpret_cast<const char*>(raw.data()), raw.size());
    std::unordered_set<std::string_view> seen;
    for (size_t p = 0; p < blob.size();) {
        const auto end = blob.find('\0', p);
        const auto text = blob.substr(p, end - p);
        require(valid_utf8(text), "invalid string section UTF-8");
        require(seen.insert(text).second, "duplicate string");
        strings.emplace(p, StringRecord{text, false});
        p = end + 1;
    }
}

std::string_view MixReader::Impl::use_string(uint64_t offset) {
    const auto it = strings.find(offset);
    require(it != strings.end(), "offset does not point to a string start");
    it->second.used = true;
    return it->second.value;
}

void MixReader::Impl::parse_meta() {
    const auto raw = section(header.meta, sizeof(MixMetaKv));
    std::string_view previous;
    for (size_t i = 0; i < header.meta.count; ++i) {
        const auto kv = record_at<MixMetaKv>(raw, i);
        const auto key = use_string(kv.key);
        require(key > previous && kv.reserved == 0, "empty, duplicate or unsorted metadata key, or non-zero reserved field");
        previous = key;
        switch (kv.type) {
        case 1: meta.emplace(key, std::bit_cast<int64_t>(kv.value)); break;
        case 2: meta.emplace(key, use_string(kv.value)); break;
        case 100: {
            const auto value = std::bit_cast<double>(kv.value);
            require(std::isfinite(value), "non-finite metadata value");
            meta.emplace(key, value);
            break;
        }
        default: throw MixError("unknown metadata type");
        }
    }
}

void MixReader::Impl::parse_encodings() {
    const auto raw = section(header.enc, sizeof(MixEncoding));
    std::unordered_set<std::string_view> seen;
    for (size_t i = 0; i < header.enc.count; ++i) {
        const auto block = raw.subspan(i * sizeof(MixEncoding), sizeof(MixEncoding));
        require(seen.emplace(reinterpret_cast<const char*>(block.data()), block.size()).second, "duplicate encoding");
        auto enc = record_at<MixEncoding>(block);
        require(enc.n_planes >= 1 && size_t(enc.n_planes) <= MAX_PLANES && enc.reserved == 0,
                "invalid encoding plane count or reserved field");
        check_fixed(enc.scheme);
        check_fixed(enc.transform);
        std::unordered_set<std::string_view> roles;
        for (int j = 0; j < enc.n_planes; ++j) {
            auto& p = enc.planes[j];
            check_fixed(p.role);
            require(roles.emplace(p.role).second, "duplicate encoding plane role");
            require(dtype_bits(static_cast<DType>(p.dtype)) != 0, "unknown plane dtype");
        }
        require(all_zero(block.subspan(offsetof(MixEncoding, planes) + enc.n_planes * sizeof(MixEncPlane))),
                "non-zero unused encoding plane slot");
        encodings.push_back(enc);
    }
}

void MixReader::Impl::parse_directory(bool strict) {
    const auto raw = section(header.dir, sizeof(MixDirEntry));
    size_t next_plane = 0, enc_seen = 0, cur = header.data.offset;
    std::vector<Padding> gaps;
    int32_t previous_layer = -2;
    for (size_t i = 0; i < header.dir.count; ++i) {
        const auto d = record_at<MixDirEntry>(raw, i);
        MixEntry e{i, d, use_string(d.name), use_string(d.quant), use_string(d.origin), 1, 0};
        try {
            require(!e.name.empty() && d.rank >= 1 && d.rank <= MAX_RANK && all_zero(d.reserved),
                    "invalid entry name, rank or reserved fields");
            for (size_t j = 0; j < MAX_RANK; ++j) {
                if (j >= d.rank) {
                    require(d.shape[j] == 0, "non-zero unused dimension");
                } else {
                    require(d.shape[j] > 0 && uint64_t(d.shape[j]) <= SIZE_MAX, "invalid dimension");
                    if (j + 1 == d.rank)
                        e.cols = size_t(d.shape[j]);
                    else
                        e.rows = product(e.rows, size_t(d.shape[j]));
                }
            }
            product(e.rows, e.cols);
            require(d.layer >= -1 && d.expert >= -1 && (d.layer >= 0 || d.expert == -1) &&
                    (d.expert == -1 ? d.slot == -1 : (d.slot == 0 || d.slot == 1)), "invalid layer/expert/slot");
            require(entries.empty() || directory_key(entries.back()) < directory_key(e), "directory order or duplicate key");
            require(names.emplace(e.name, i).second, "duplicate entry name");
            require(d.encoding < encodings.size() && d.encoding <= enc_seen, "encoding index or first-use order");
            enc_seen = std::max(enc_seen, size_t(d.encoding) + 1);
            const auto& enc = encodings[d.encoding];
            check_encoding(enc, e, strict);
            require(d.n_planes == uint32_t(enc.n_planes) && d.plane_first == next_plane &&
                    d.n_planes <= header.plane.count - next_plane, "invalid directory plane range");
            const size_t want = align_up(cur, d.layer != previous_layer ? align_layer : align_plane);
            require(d.offset == want && want <= file.size(), "noncanonical entry offset");
            auto pad_to = [&](size_t aligned) {
                if (cur != aligned) gaps.push_back({span(cur, aligned - cur), i});
                cur = aligned;
            };
            pad_to(want);
            previous_layer = d.layer;
            for (size_t j = 0; j < d.n_planes; ++j) {
                const auto p = plane(next_plane++);
                const auto& desc = enc.planes[j];
                const auto dim = [](size_t n, int64_t block) {
                    return block ? detail::ceil_div(n, size_t(block)) : size_t{1};
                };
                const size_t rows = desc.kind == table ? size_t(desc.extent[0]) : dim(e.rows, desc.block[0]);
                const size_t cols = desc.kind == table ? size_t(desc.extent[1]) : dim(e.cols, desc.block[1]);
                const size_t bits = product(cols, dtype_bits(static_cast<DType>(desc.dtype)));
                const size_t stride = detail::ceil_div(bits, 8);
                require(p.bytes == product(rows, stride), "incorrect plane byte size");
                pad_to(align_up(cur, align_plane));
                cur = place(cur, p.offset, p.bytes, 1, align_plane, file.size());
                if (bits % 8) {
                    const auto bytes = span(p.offset, p.bytes);
                    for (size_t r = 0; r < rows; ++r)
                        require((bytes[(r + 1) * stride - 1] >> (bits % 8)) == 0, "non-zero sub-byte row padding");
                }
                if (strict && j == 1 && std::string_view(enc.scheme) == "mix.mad1") {
                    const auto ab = span(p.offset, p.bytes);
                    require(le<uint32_t>(ab.data()) == MAD_A && le<uint32_t>(ab.data() + 4) == MAD_B,
                            "MAD1 constants are outside strict_v1");
                }
            }
            require(d.bytes == cur - want, "incorrect entry byte size");
            entries.push_back(e);
        } catch (const MixError& err) {
            throw MixError(std::string(e.name) + ": " + err.what());
        }
    }
    require(next_plane == header.plane.count && enc_seen == encodings.size(), "unreferenced planes or encodings");
    require(!header.dir.count || cur == file.size(), "trailing bytes after final plane");
    validate_padding(gaps, entries);
}

void MixReader::Impl::parse_vocab() {
    const auto s = header.vocab;
    if (!s.count)
        return;
    require(s.count >= sizeof(MixVocabHeader), "short vocab header");
    const auto h = record_at<MixVocabHeader>(section(s));
    require(h.kind == 1 && h.n_tokens && all_zero(h.reserved) && h.flags <= 1 &&
            h.add_bos <= 1 && h.add_eos <= 1, "invalid vocab header");
    for (auto id : {h.bos, h.eos, h.eot, h.pad_id, h.unk, h.sep})
        require(id == -1 || (id >= 0 && uint32_t(id) < h.n_tokens), "invalid vocab special token ID");
    require(h.tok_text && bool(h.n_merges) == bool(h.merge) && bool(h.n_steps) == bool(h.step),
            "vocab offsets inconsistent with counts");

    const size_t end = size_t(s.offset + s.count);
    size_t cur = size_t(s.offset) + sizeof(MixVocabHeader);
    const auto take = [&](uint64_t offset, uint32_t count, size_t stride) -> Bytes {
        if (!offset)
            return {};
        cur = place(cur, offset, count, stride, align_meta, end);
        return span(offset, cur - offset);
    };
    const auto text = take(h.tok_text, h.n_tokens, 8);
    const auto score = take(h.tok_score, h.n_tokens, 4);
    const auto type = take(h.tok_type, h.n_tokens, 1);
    const auto merge = take(h.merge, h.n_merges, 8);
    const auto step = take(h.step, h.n_steps, sizeof(MixVocabStep));
    require(cur == end, "incorrect vocab section length");

    auto& v = vocab.emplace();
    v.header = h;
    v.chat_template = use_string(h.chat_template);
    for (size_t i = 0; i < h.n_tokens; ++i)
        v.tokens.push_back(use_string(le<uint64_t>(text.data() + i * 8)));
    for (size_t i = 0; i < score.size(); i += 4) {
        const auto val = le<float>(score.data() + i);
        require(std::isfinite(val), "non-finite vocab score");
        v.scores.push_back(val);
    }
    for (auto val : type) {
        require((val >= 1 && val <= 4) || val == 6, "invalid vocab token type");
        v.types.push_back(val);
    }
    for (size_t i = 0; i < merge.size(); i += 8) {
        const auto a = le<uint32_t>(merge.data() + i), b = le<uint32_t>(merge.data() + i + 4);
        require(a < h.n_tokens && b < h.n_tokens, "vocab merge token ID out of range");
        v.merges.push_back({a, b});
    }
    for (size_t i = 0; i < h.n_steps; ++i) {
        const auto st = record_at<MixVocabStep>(step, i);
        const auto k = st.kind;
        require((k >= 1 && k <= 9) || (k >= 32 && k <= 40) || (k >= 64 && k <= 69),
                "unknown vocab step kind");
        v.steps.push_back({k, st.flags, use_string(st.arg0), use_string(st.arg1), st.iarg});
    }
}

void MixReader::Impl::parse_profile() {
    const auto raw = section(header.prof, sizeof(MixProfileRec));
    int32_t layer = -1, expert = -1;
    double sum = 0;
    for (size_t i = 0; i < header.prof.count; ++i) {
        const auto p = record_at<MixProfileRec>(raw, i);
        require(p.layer >= 0 && p.expert >= 0 && p.reserved == 0 && p.share >= 0 && p.share <= 1,
                "invalid profile record");
        require(std::pair{layer, expert} < std::pair{p.layer, p.expert}, "profile order or duplicate");
        if (p.layer != layer) {
            require(layer < 0 || std::abs(sum - 1) <= 1e-5, "profile shares must sum to one per layer");
            sum = 0;
        }
        layer = p.layer;
        expert = p.expert;
        sum += p.share;
        profile.push_back(p);
    }
    require(layer < 0 || std::abs(sum - 1) <= 1e-5, "profile shares must sum to one per layer");
}

MixReader::MixReader(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MixReader::~MixReader() = default;
MixReader::MixReader(MixReader&&) noexcept = default;
MixReader& MixReader::operator=(MixReader&&) noexcept = default;

std::expected<MixReader, std::string> MixReader::open(const std::filesystem::path& path, OpenOptions options) {
    try {
        auto impl = std::make_unique<Impl>();
        impl->map(path);
        impl->parse(options.strict_v1);
        MixReader reader(std::move(impl));
        if (options.deep_validate) {
            for (size_t i = 0; i < reader.entries().size(); ++i) {
                if (std::string_view(reader.encoding(i).scheme) == "plain")
                    continue;
                try {
                    detail::QuantEntry(reader, i).validate();
                } catch (const MixError& err) {
                    throw MixError(std::string(reader.entries()[i].name) + ": " + err.what());
                }
            }
        }
        return reader;
    } catch (const MixError& err) {
        return std::unexpected(path.string() + ": " + err.what());
    }
}

const MixHeader& MixReader::header() const { return impl_->header; }
std::string_view MixReader::string_at(uint64_t offset) const { return impl_->strings.at(offset).value; }
std::span<const MixEntry> MixReader::entries() const { return impl_->entries; }
const std::map<std::string_view, MetaValue>& MixReader::meta() const { return impl_->meta; }
const MixVocab* MixReader::vocab() const { return impl_->vocab ? &*impl_->vocab : nullptr; }
std::span<const MixProfileRec> MixReader::profile() const { return impl_->profile; }

const MixEntry* MixReader::find_entry(std::string_view name) const {
    const auto it = impl_->names.find(name);
    return it == impl_->names.end() ? nullptr : &impl_->entries[it->second];
}

const MixEntry* MixReader::find_expert(int32_t layer, int32_t expert, int32_t slot) const {
    if (layer < 0 || expert < 0 || (slot != 0 && slot != 1))
        return nullptr;
    const auto key = std::tuple(layer, expert, slot);
    const auto project = [](const MixEntry& e) { return std::tuple(e.record.layer, e.record.expert, e.record.slot); };
    const auto it = std::ranges::lower_bound(entries(), key, {}, project);
    return it != entries().end() && project(*it) == key ? &*it : nullptr;
}

const MixEncoding& MixReader::encoding(size_t entry) const {
    return impl_->encodings[impl_->entries.at(entry).record.encoding];
}

Bytes MixReader::plane_span(size_t entry, size_t plane) const {
    const auto& d = impl_->entries.at(entry).record;
    require(plane < d.n_planes, "plane index out of range");
    const auto p = impl_->plane(d.plane_first + plane);
    return impl_->span(p.offset, p.bytes);
}

Bytes MixReader::plane_span(size_t entry, std::string_view role) const {
    const auto& enc = encoding(entry);
    for (int i = 0; i < enc.n_planes; ++i)
        if (enc.planes[i].role == role)
            return plane_span(entry, size_t(i));
    throw MixError("unknown plane role");
}

MixManifest MixReader::compute_manifest_sha256() const {
    MixManifest result{"MIX1", header().version, header().file_bytes, sha256(impl_->file), {}};
    for (size_t i = 0; i < entries().size(); ++i) {
        const auto& e = entries()[i];
        const auto& d = e.record;
        const auto& enc = encoding(i);
        EntryDigest digest{std::string(e.name), d.layer, d.expert, d.slot, d.offset, d.bytes,
                           sha256(impl_->span(d.offset, d.bytes)), {}};
        for (size_t j = 0; j < d.n_planes; ++j) {
            const auto p = impl_->plane(d.plane_first + j);
            digest.planes.push_back({enc.planes[j].role, p.offset, p.bytes, sha256(plane_span(i, j))});
        }
        result.entries.push_back(std::move(digest));
    }
    return result;
}

// Consumer byte contract from MistVVK/llm-weight-tools (quantize_pack.py).
// Copyright (c) 2026 MistVVK, 0BSD.
std::expected<std::array<uint8_t, 32>, std::string> compute_indexer_sha256_xestrata_gguf(
    const MixReader& reader, std::span<const int32_t> qsa_layers,
    uint32_t indexer_dim, uint32_t indexer_heads, uint32_t embedding_dim) {
    try {
        require(!qsa_layers.empty() && indexer_dim && indexer_heads && embedding_dim,
                "empty QSA indexer geometry");
        const size_t query_rows = product(indexer_heads, indexer_dim);
        require(indexer_dim <= SIZE_MAX - query_rows, "indexer row count overflows");
        const size_t query_bytes = product(product(query_rows, embedding_dim), sizeof(uint16_t));
        uka::detail::Sha256 hash;
        int32_t previous = -1;
        for (int32_t layer : qsa_layers) {
            require(layer > previous, "QSA layers must be nonnegative and strictly increasing");
            previous = layer;
            const std::string prefix = "model.language_model.layers." + std::to_string(layer) +
                                       ".self_attn.indexer.";
            const auto plane = [&](std::string_view suffix, unsigned rank, size_t rows, size_t cols) {
                const std::string name = prefix + std::string(suffix);
                const auto* entry = reader.find_entry(name);
                require(entry && entry->record.layer == layer && entry->record.expert == -1 &&
                        entry->record.rank == rank && entry->rows == rows && entry->cols == cols,
                        "missing indexer tensor or invalid shape: " + name);
                const auto& enc = reader.encoding(entry->index);
                require(std::string_view(enc.scheme) == "plain" && enc.planes[0].dtype == uint32_t(DType::bf16),
                        "indexer tensor must be plain BF16: " + name);
                return reader.plane_span(entry->index, "codes");
            };
            const auto norm = [&](Bytes bytes) {
                std::array<uint8_t, 4096> buffer;
                while (!bytes.empty()) {
                    const size_t count = std::min(bytes.size() / 2, buffer.size() / 4);
                    for (size_t i = 0; i < count; ++i) {
                        const float weight = uka::detail::bf16_bits_to_f32(le<uint16_t>(bytes.data() + i * 2));
                        require(std::isfinite(weight), "nonfinite indexer norm");
                        detail::store_le32(buffer.data() + i * 4, std::bit_cast<uint32_t>(weight + 1.0f));
                    }
                    hash.update(buffer.data(), count * 4);
                    bytes = bytes.subspan(count * 2);
                }
            };
            const auto projection = [&](Bytes bytes) {
                for (size_t i = 0; i < bytes.size(); i += 2)
                    require((le<uint16_t>(bytes.data() + i) & 0x7f80u) != 0x7f80u,
                            "nonfinite indexer projection");
                hash.update(bytes.data(), bytes.size());
            };
            const auto qk = plane("index_qk_proj.weight", 2, query_rows + indexer_dim, embedding_dim);
            norm(plane("k_layernorm.weight", 1, 1, indexer_dim));
            projection(qk.subspan(query_bytes));
            norm(plane("q_layernorm.weight", 1, 1, indexer_dim));
            projection(qk.first(query_bytes));
        }
        std::array<uint8_t, 32> digest;
        hash.finish(digest.data());
        return digest;
    } catch (const MixError& e) {
        return std::unexpected(e.what());
    }
}

} // namespace uka::mix
