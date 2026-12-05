#include "uka/ple_ng8.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <json-c/json.h>
#include <list>
#include <map>
#include <mutex>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

namespace uka {
namespace {
constexpr size_t row_bytes = 162;
constexpr unsigned depth = 32;
constexpr std::string_view prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
constexpr std::array<const char*, 4> modes{"resident_RAM", "mmap", "buffered_pread", "async_io_uring"};
using Packed = std::array<uint8_t, row_bytes>;
using Bias = std::array<uint16_t, PleNg8::dim>;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

bool read_exact(int fd, uint64_t offset, void* data, size_t bytes) {
    auto* dst = static_cast<char*>(data);
    while (bytes) {
        const ssize_t n = pread(fd, dst, std::min<size_t>(bytes, 1 << 26), offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += n;
        offset += n;
        bytes -= n;
    }
    return true;
}

struct File {
    int fd = -1;
    uint64_t size = 0, start = 0;
    void* mapped = MAP_FAILED;
    std::unique_ptr<uint8_t[]> resident;
    Json header{nullptr, json_object_put};

    ~File() {
        if (mapped != MAP_FAILED) munmap(mapped, size);
        if (fd >= 0) close(fd);
    }
    bool open(const std::filesystem::path& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        uint64_t len = 0;
        if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 8 ||
            !read_exact(fd, 0, &len, 8) || !len || len > 100000000 ||
            len > uint64_t(st.st_size) - 8) return false;
        size = st.st_size;
        start = 8 + len;
        std::string data(len, '\0');
        if (!read_exact(fd, 8, data.data(), len)) return false;
        auto* parser = json_tokener_new();
        if (!parser) return false;
        json_tokener_set_flags(parser, JSON_TOKENER_STRICT);
        header.reset(json_tokener_parse_ex(parser, data.data(), int(len)));
        json_tokener_free(parser);
        return json_object_is_type(header.get(), json_type_object);
    }
    bool tensor(json_object* obj, std::string_view dtype, std::initializer_list<uint64_t> shape,
                uint64_t bytes, uint64_t& offset) const {
        auto* type = json_object_object_get(obj, "dtype");
        auto* dims = json_object_object_get(obj, "shape");
        auto* offsets = json_object_object_get(obj, "data_offsets");
        if (!json_object_is_type(type, json_type_string) || dtype != json_object_get_string(type) ||
            !json_object_is_type(dims, json_type_array) ||
            json_object_array_length(dims) != shape.size() ||
            !json_object_is_type(offsets, json_type_array) || json_object_array_length(offsets) != 2)
            return false;
        auto number = [](json_object* arr, size_t i) -> uint64_t {
            auto* item = json_object_array_get_idx(arr, i);
            if (!json_object_is_type(item, json_type_int) || json_object_get_int64(item) < 0)
                return UINT64_MAX;
            return json_object_get_uint64(item);
        };
        size_t i = 0;
        for (auto dim : shape) if (number(dims, i++) != dim) return false;
        const auto first = number(offsets, 0), last = number(offsets, 1);
        if (last > size - start || first > last || last - first != bytes) return false;
        offset = start + first;
        return true;
    }
};

struct Read {
    const File* file;
    uint64_t offset;
    Packed* dst;
};

#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
// One producer and consumer, serialized by PleNg8::lookup. I/O targets live
// with the ring so a failed enter never leaves a caller buffer in flight.
class Ring {
    int fd_ = -1;
    io_uring_params params_{};
    void* sq_ = MAP_FAILED;
    void* cq_ = MAP_FAILED;
    void* entries_ = MAP_FAILED;
    size_t sq_bytes_ = 0, cq_bytes_ = 0, entry_bytes_ = 0;
    void* buffers_ = MAP_FAILED;

    static auto& index(void* base, unsigned offset) {
        return *reinterpret_cast<unsigned*>(static_cast<char*>(base) + offset);
    }
public:
    ~Ring() {
        if (entries_ != MAP_FAILED) munmap(entries_, entry_bytes_);
        if (cq_ != MAP_FAILED) munmap(cq_, cq_bytes_);
        if (sq_ != MAP_FAILED) munmap(sq_, sq_bytes_);
        if (fd_ >= 0) close(fd_);
        if (buffers_ != MAP_FAILED) munmap(buffers_, depth * row_bytes);
    }
    bool open() {
        fd_ = syscall(SYS_io_uring_setup, depth, &params_);
        if (fd_ < 0) return false;
        sq_bytes_ = params_.sq_off.array + params_.sq_entries * sizeof(unsigned);
        cq_bytes_ = params_.cq_off.cqes + params_.cq_entries * sizeof(io_uring_cqe);
        entry_bytes_ = params_.sq_entries * sizeof(io_uring_sqe);
        sq_ = mmap(nullptr, sq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQ_RING);
        cq_ = mmap(nullptr, cq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_CQ_RING);
        entries_ = mmap(nullptr, entry_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQES);
        buffers_ = mmap(nullptr, depth * row_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return sq_ != MAP_FAILED && cq_ != MAP_FAILED && entries_ != MAP_FAILED &&
               buffers_ != MAP_FAILED;
    }
    bool fetch(std::span<const Read> reads) {
        if (reads.empty()) return true;
        auto& sq_tail = index(sq_, params_.sq_off.tail);
        auto& cq_head = index(cq_, params_.cq_off.head);
        auto* cqes = reinterpret_cast<io_uring_cqe*>(static_cast<char*>(cq_) + params_.cq_off.cqes);
        auto* buffers = static_cast<uint8_t*>(buffers_);
        const unsigned tail = sq_tail;
        for (unsigned i = 0; i < reads.size(); ++i) {
            const unsigned slot = (tail + i) & index(sq_, params_.sq_off.ring_mask);
            auto& sqe = static_cast<io_uring_sqe*>(entries_)[slot];
            sqe = {};
            sqe.opcode = IORING_OP_READ;
            sqe.fd = reads[i].file->fd;
            sqe.off = reads[i].offset;
            sqe.addr = reinterpret_cast<uint64_t>(buffers + i * row_bytes);
            sqe.len = row_bytes;
            sqe.user_data = i;
            index(sq_, params_.sq_off.array + slot * sizeof(unsigned)) = slot;
        }
        std::atomic_ref(sq_tail).store(tail + reads.size(), std::memory_order_release);
        unsigned submitted = 0;
        while (submitted < reads.size()) {
            const long rc = syscall(SYS_io_uring_enter, fd_, reads.size() - submitted, 0,
                                    0, nullptr, 0);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) return false;
            submitted += rc;
        }
        unsigned done = 0;
        bool ok = true;
        while (done < submitted) {
            const unsigned tail_cq = std::atomic_ref(index(cq_, params_.cq_off.tail)).load(std::memory_order_acquire);
            unsigned head = cq_head;
            if (head == tail_cq) {
                const long rc = syscall(SYS_io_uring_enter, fd_, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
                if (rc < 0 && errno != EINTR) return false;
                continue;
            }
            while (head != tail_cq) {
                const auto& cqe = cqes[head++ & index(cq_, params_.cq_off.ring_mask)];
                if (cqe.res == int(row_bytes))
                    std::memcpy(reads[cqe.user_data].dst->data(), buffers + cqe.user_data * row_bytes, row_bytes);
                else ok = false;
                ++done;
            }
            std::atomic_ref(cq_head).store(head, std::memory_order_release);
        }
        return ok;
    }
};
#endif

float half(uint16_t bits) { return float(std::bit_cast<_Float16>(bits)); }

void decode(const Packed& data, const Bias& bias, float* out) {
    // EXL3 ngram_codec.py and ngram.cu, upstream 1a572759cac4. For K=8 the
    // state is the current symbol followed by the previous circular symbol.
    static const auto codebook = [] {
        std::array<float, 65536> values{};
        for (uint32_t state = 0; state < values.size(); ++state) {
            const uint32_t x = state * 0x83dcd12du;
            const uint32_t sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
            values[state] = float(_Float16((1024.0f + sum) * half(0x1eee) + half(0xc931)));
        }
        return values;
    }();
    const float scale = half(uint16_t(data[0] | (data[1] << 8)));
    unsigned previous = data.back();
    for (size_t i = 0; i < bias.size(); ++i) {
        const unsigned symbol = data[i + 2];
        out[i] = float(_Float16(codebook[symbol | (previous << 8)] * scale + half(bias[i])));
        previous = symbol;
    }
}

} // namespace

struct PleNg8::Impl {
    struct Shard { File* file = nullptr; uint64_t offset = 0; };
    struct Entry { uint64_t row; Packed packed; };
    std::vector<std::unique_ptr<File>> files;
    std::vector<Shard> shards;
    std::array<Bias, heads> bias{};
    std::array<int64_t, heads> offsets{}, sizes{};
    std::array<uint64_t, 3> multipliers{};
    uint64_t shard_rows = 0, rows = 0;
    PleBackend backend;
    size_t capacity = 0;
    mutable std::mutex mutex;
    std::list<Entry> lru;
    std::map<uint64_t, std::list<Entry>::iterator> cache;
    Stats stats;
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
    std::unique_ptr<Ring> ring;
#endif

    bool fetch(std::span<const Read> reads) {
        stats.rows_read += reads.size();
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
        if (backend == PleBackend::async_io_uring) {
            if (ring->fetch(reads)) return true;
            backend = PleBackend::buffered_pread;
        }
#endif
        for (const auto& r : reads) {
            if (backend == PleBackend::mmap || backend == PleBackend::resident_RAM) {
                const auto* data = backend == PleBackend::resident_RAM ? r.file->resident.get() :
                    static_cast<const uint8_t*>(r.file->mapped);
                std::memcpy(r.dst->data(), data + r.offset, row_bytes);
            } else if (!read_exact(r.file->fd, r.offset, r.dst->data(), row_bytes)) {
                return false;
            }
        }
        return true;
    }
};

bool PleNg8Options::from_env(PleNg8Options& options, std::string& error) {
    if (const char* value = std::getenv("UKA_PLE_BACKEND")) {
        auto it = std::find(modes.begin(), modes.end(), std::string_view(value));
        if (it == modes.end()) {
            error = "UKA_PLE_BACKEND must be resident_RAM, mmap, buffered_pread or async_io_uring";
            return false;
        }
        options.backend = static_cast<PleBackend>(it - modes.begin());
    }
    if (const char* value = std::getenv("UKA_PLE_CACHE_GIB")) {
        const std::string_view input(value);
        double gib = 0;
        auto parsed = std::from_chars(input.data(), input.data() + input.size(), gib);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() ||
            !(gib >= 0 && gib < double(SIZE_MAX) / (1ull << 30))) {
            error = "UKA_PLE_CACHE_GIB must be a nonnegative number of GiB";
            return false;
        }
        options.cache_bytes = size_t(gib * (1ull << 30));
    }
    return true;
}

PleNg8::PleNg8() = default;
PleNg8::~PleNg8() = default;

bool PleNg8::is_shard(const std::filesystem::path& path) {
    const auto name = path.filename().string();
    return name.starts_with("ngram_embedding-") && path.extension() == ".safetensors";
}

bool PleNg8::open(const std::filesystem::path& directory, PleNg8Options options, std::string& error) {
    auto next = std::make_unique<Impl>();
    next->backend = options.backend;
    // Budget packed rows plus list, tree and allocator overhead.
    next->capacity = options.cache_bytes / cache_bytes_per_row;
    std::error_code ec;
    bool have_bias = false, have_offsets = false, have_sizes = false, have_multipliers = false;
    for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
        if (!is_shard(it->path())) continue;
        error = "Invalid NG8 safetensors shard " + it->path().string();
        auto file = std::make_unique<File>();
        if (!file->open(it->path())) return false;
        auto* meta = json_object_object_get(file->header.get(), "__metadata__");
        auto get = [&](const char* key) -> std::string_view {
            auto* value = json_object_object_get(meta, key);
            return json_object_is_type(value, json_type_string) ? json_object_get_string(value) : "";
        };
        auto number = [&](const char* key) -> uint64_t {
            auto str = get(key);
            uint64_t value = 0;
            if (str.empty()) return 0;
            auto [ptr, status] = std::from_chars(str.data(), str.data() + str.size(), value);
            return status == std::errc{} && ptr == str.data() + str.size() ? value : 0;
        };
        const uint64_t rows = number("rows"), shard_rows = number("shard_rows");
        if (get("format") != "exl3_ngram_trellis" || get("version") != "1" ||
            get("K") != "8" || get("codebook") != "mul1" || get("row_dim") != "160" ||
            !rows || rows > INT64_MAX / row_bytes || !shard_rows || shard_rows > rows ||
            (next->rows && (rows != next->rows || shard_rows != next->shard_rows))) return false;
        const uint64_t count = (rows + shard_rows - 1) / shard_rows;
        if (count > 65536) return false;
        next->rows = rows;
        next->shard_rows = shard_rows;
        next->shards.resize(count);

        json_object_object_foreach(file->header.get(), key, tensor) {
            std::string_view name(key);
            if (!name.starts_with(prefix)) continue;
            name.remove_prefix(prefix.size());
            uint64_t offset = 0;
            auto load_aux = [&](auto& dst, bool& seen, std::string_view type,
                                std::initializer_list<uint64_t> shape) {
                if (seen || !file->tensor(tensor, type, shape, sizeof(dst), offset) ||
                    !read_exact(file->fd, offset, dst.data(), sizeof(dst))) return false;
                seen = true;
                return true;
            };
            if (name == "head_bias") {
                if (!load_aux(next->bias, have_bias, "F16", {heads, dim})) return false;
            } else if (name == "head_offsets") {
                if (!load_aux(next->offsets, have_offsets, "I64", {heads})) return false;
            } else if (name == "head_vocab_sizes") {
                if (!load_aux(next->sizes, have_sizes, "I64", {heads})) return false;
            } else if (name == "layer_multipliers") {
                if (!load_aux(next->multipliers, have_multipliers, "I64", {3})) return false;
            } else if (name.starts_with("shard_") && name.ends_with(".trellis")) {
                name.remove_prefix(6);
                name.remove_suffix(8);
                size_t idx = 0;
                auto [ptr, status] = std::from_chars(name.data(), name.data() + name.size(), idx);
                if (status != std::errc{} || ptr != name.data() + name.size() || idx >= count) return false;
                const auto n = std::min(shard_rows, rows - idx * shard_rows);
                auto& shard = next->shards[idx];
                if (shard.file || !file->tensor(tensor, "I16", {n, 81}, n * row_bytes, offset)) return false;
                shard = {file.get(), offset};
            }
        }
        file->header.reset();
        next->files.push_back(std::move(file));
    }
    if (ec || next->files.empty() || !have_bias || !have_offsets || !have_sizes ||
        !have_multipliers || std::ranges::any_of(next->shards, [](auto s) { return !s.file; })) {
        error = "Incomplete NG8 table in " + directory.string();
        return false;
    }
    uint64_t end_row = 0;
    for (size_t h = 0; h < heads; ++h) {
        const auto offset = uint64_t(next->offsets[h]), size = uint64_t(next->sizes[h]);
        if (offset < end_row || offset >= next->rows || !size || size > next->rows - offset) {
            error = "Invalid NG8 hash head range";
            return false;
        }
        end_row = offset + size;
    }

    if (next->backend == PleBackend::async_io_uring) {
        next->backend = PleBackend::buffered_pread;
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
        next->ring = std::make_unique<Ring>();
        if (next->ring->open()) next->backend = PleBackend::async_io_uring;
        else next->ring.reset();
#endif
    }
    for (auto& f : next->files) {
        if (next->backend == PleBackend::resident_RAM) {
            f->resident.reset(new (std::nothrow) uint8_t[f->size]);
            if (!f->resident || !read_exact(f->fd, 0, f->resident.get(), f->size)) {
                error = "Could not load resident NG8 data";
                return false;
            }
        } else if (next->backend == PleBackend::mmap) {
            f->mapped = mmap(nullptr, f->size, PROT_READ, MAP_PRIVATE, f->fd, 0);
            if (f->mapped == MAP_FAILED) {
                error = "Could not map NG8 data";
                return false;
            }
            madvise(f->mapped, f->size, MADV_RANDOM);
        } else {
            posix_fadvise(f->fd, 0, 0, POSIX_FADV_RANDOM);
        }
    }
    impl_ = std::move(next);
    error.clear();
    return true;
}

const char* PleNg8::backend_name() const {
    std::lock_guard lock(impl_->mutex);
    return modes[size_t(impl_->backend)];
}

PleNg8::Stats PleNg8::stats() const {
    std::lock_guard lock(impl_->mutex);
    auto stats = impl_->stats;
    stats.cached_rows = impl_->cache.size();
    return stats;
}

PleNg8::Rows PleNg8::row_ids(Context ctx) const {
    Rows rows;
    uint64_t mixed = uint64_t(ctx[0]) * impl_->multipliers[0];
    for (size_t s = 1; s < ctx.size(); ++s) {
        mixed ^= uint64_t(ctx[s]) * impl_->multipliers[s];
        for (size_t h = (s - 1) * 8; h < s * 8; ++h) {
            const auto size = impl_->sizes[h];
            const auto rem = std::bit_cast<int64_t>(mixed) % size;
            rows[h] = impl_->offsets[h] + rem + (rem < 0 ? size : 0);
        }
    }
    return rows;
}

bool PleNg8::lookup(std::span<const Context> contexts, float* output, std::string& error) {
    struct Request { uint64_t row; size_t index; };
    std::vector<Request> requests;
    requests.reserve(contexts.size() * heads);
    for (size_t i = 0; i < contexts.size(); ++i) {
        const auto rows = row_ids(contexts[i]);
        for (size_t h = 0; h < heads; ++h) requests.push_back({rows[h], i * heads + h});
    }
    std::ranges::sort(requests, {}, &Request::row);
    std::lock_guard lock(impl_->mutex);
    auto& db = *impl_;
    size_t first = 0;
    while (first < requests.size()) {
        std::array<Packed, depth> packed;
        std::array<Read, depth> reads;
        std::array<size_t, depth + 1> boundaries;
        unsigned count = 0, pending = 0;
        size_t end = first;
        while (end < requests.size() && count < depth) {
            boundaries[count] = end;
            const uint64_t row = requests[end].row;
            auto hit = db.cache.find(row);
            if (hit != db.cache.end()) {
                packed[count] = hit->second->packed;
                ++db.stats.cache_hits;
            } else {
                const auto& shard = db.shards[row / db.shard_rows];
                reads[pending++] = {shard.file, shard.offset + (row % db.shard_rows) * row_bytes, &packed[count]};
            }
            ++count;
            do { ++end; } while (end < requests.size() && requests[end].row == row);
        }
        boundaries[count] = end;
        if (!db.fetch(std::span(reads).first(pending))) {
            error = "Could not read NG8 PLE rows";
            return false;
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto& req = requests[boundaries[i]];
            auto hit = db.cache.find(req.row);
            if (hit != db.cache.end()) {
                db.lru.splice(db.lru.begin(), db.lru, hit->second);
            } else if (db.capacity) {
                if (db.lru.size() == db.capacity) {
                    db.cache.erase(db.lru.back().row);
                    db.lru.pop_back();
                    ++db.stats.evictions;
                }
                db.lru.push_front({req.row, packed[i]});
                db.cache.emplace(req.row, db.lru.begin());
            }
            float* decoded = output + req.index * dim;
            decode(packed[i], db.bias[req.index % heads], decoded);
            for (size_t j = boundaries[i] + 1; j < boundaries[i + 1]; ++j)
                std::copy_n(decoded, dim, output + requests[j].index * dim);
        }
        first = end;
    }
    return true;
}

std::string ple_checkpoint_tag(const PleNg8* ng8, bool gguf_q8) {
    if (ng8) return "/ple:exl3_ngram_trellis/v1/K8/mul1/f16/signed-mod";
    return gguf_q8 ? "/ple:gguf/Q8_0" : "/ple:gguf/IQ4_NL";
}

} // namespace uka
