// DFly2 Native Inference Loader — P5 host-side half.
// See include/uka/dfly2_loader.hpp for the checkpoint layout + tensor
// inventory and include/uka/dfly2_qsa.hpp for the sparse-attention schema.

#include "uka/dfly2_loader.hpp"
#include "uka/dfly2_qsa.hpp"
#include "uka/dfly2_export.hpp"   // dfly2_f16_to_f32 (host fp16 helper)

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <unordered_map>

namespace uka {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off_beg = 0;
    size_t off_end = 0;
};

// Minimal zero-dependency safetensors JSON header parser (same grammar as the
// one in dflash2.cpp: string keys, nested skip for __metadata__ / unknown
// fields, ints for shape + data_offsets).
bool parse_safetensors_header(const char* json, size_t len,
                              std::unordered_map<std::string, StEntry>& out,
                              std::string& err) {
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < len && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= len || json[pos] != '"') return false;
        ++pos;
        s.clear();
        while (pos < len && json[pos] != '"') {
            if (json[pos] == '\\' && pos + 1 < len) ++pos;
            s.push_back(json[pos++]);
        }
        if (pos >= len || json[pos] != '"') return false;
        ++pos;
        return true;
    };
    auto parse_int = [&](int64_t& v) -> bool {
        skip_ws();
        if (pos >= len) return false;
        bool neg = false;
        if (json[pos] == '-') { neg = true; ++pos; }
        if (pos >= len || json[pos] < '0' || json[pos] > '9') return false;
        int64_t x = 0;
        while (pos < len && json[pos] >= '0' && json[pos] <= '9') {
            x = x * 10 + (json[pos++] - '0');
        }
        v = neg ? -x : x;
        return true;
    };
    std::function<void()> skip_val = [&]() {
        skip_ws();
        if (pos >= len) return;
        if (json[pos] == '"') {
            std::string dummy;
            parse_str(dummy);
        } else if (json[pos] == '{') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == '}') { ++pos; return; }
                std::string k;
                if (!parse_str(k)) return;
                skip_ws();
                if (pos < len && json[pos] == ':') ++pos;
                skip_val();
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
        } else if (json[pos] == '[') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == ']') { ++pos; return; }
                skip_val();
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
        } else {
            while (pos < len && json[pos] != ',' && json[pos] != '}' && json[pos] != ']' &&
                   json[pos] != ' ' && json[pos] != '\n' && json[pos] != '\r' && json[pos] != '\t') ++pos;
        }
    };

    skip_ws();
    if (pos >= len || json[pos] != '{') { err = "invalid safetensors JSON header"; return false; }
    ++pos;
    while (pos < len) {
        skip_ws();
        if (pos < len && json[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) { err = "failed to parse safetensors key"; return false; }
        skip_ws();
        if (pos >= len || json[pos] != ':') { err = "expected ':' in safetensors header"; return false; }
        ++pos;
        skip_ws();
        if (key == "__metadata__") {
            skip_val();
        } else {
            if (pos >= len || json[pos] != '{') { err = "expected object for tensor " + key; return false; }
            ++pos;
            StEntry e;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == '}') { ++pos; break; }
                std::string fk;
                if (!parse_str(fk)) { err = "failed to parse tensor field"; return false; }
                skip_ws();
                if (pos < len && json[pos] == ':') ++pos;
                skip_ws();
                if (fk == "dtype") {
                    parse_str(e.dtype);
                } else if (fk == "shape") {
                    if (pos < len && json[pos] == '[') ++pos;
                    while (pos < len) {
                        skip_ws();
                        if (pos < len && json[pos] == ']') { ++pos; break; }
                        int64_t dim = 0;
                        parse_int(dim);
                        e.shape.push_back(dim);
                        skip_ws();
                        if (pos < len && json[pos] == ',') ++pos;
                    }
                } else if (fk == "data_offsets") {
                    if (pos < len && json[pos] == '[') ++pos;
                    int64_t b = 0, ed = 0;
                    parse_int(b);
                    skip_ws();
                    if (pos < len && json[pos] == ',') ++pos;
                    parse_int(ed);
                    skip_ws();
                    if (pos < len && json[pos] == ']') ++pos;
                    e.off_beg = static_cast<size_t>(b);
                    e.off_end = static_cast<size_t>(ed);
                } else {
                    skip_val();
                }
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
            out.emplace(std::move(key), std::move(e));
        }
        skip_ws();
        if (pos < len && json[pos] == ',') ++pos;
    }
    return true;
}

Dfly2DType dtype_from_str(const std::string& s) {
    if (s == "F16")  return Dfly2DType::F16;
    if (s == "BF16") return Dfly2DType::BF16;
    if (s == "F32")  return Dfly2DType::F32;
    if (s == "I32")  return Dfly2DType::I32;
    return Dfly2DType::OTHER;
}

bool is_weight_dtype(Dfly2DType t) { return t == Dfly2DType::F16 || t == Dfly2DType::BF16; }
bool is_norm_dtype(Dfly2DType t)   { return is_weight_dtype(t) || t == Dfly2DType::F32; }

const Dfly2Tensor* find_in(const Dfly2Safetensors& a, const Dfly2Safetensors& b,
                           const std::string& name) {
    if (const Dfly2Tensor* t = a.find(name)) return t;
    return b.is_open() ? b.find(name) : nullptr;
}

} // namespace

// ---------------------------------------------------------------------------
// Dfly2Tensor
// ---------------------------------------------------------------------------

int64_t Dfly2Tensor::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return shape.empty() ? 0 : n;
}

bool Dfly2Tensor::shape_is(std::initializer_list<int64_t> dims) const {
    if (shape.size() != dims.size()) return false;
    size_t i = 0;
    for (int64_t d : dims) {
        if (shape[i++] != d) return false;
    }
    return true;
}

float Dfly2Tensor::f32_at(int64_t i) const {
    if (!data || i < 0 || i >= numel()) return 0.0f;
    switch (dtype) {
        case Dfly2DType::F16:  return dfly2_f16_to_f32(reinterpret_cast<const uint16_t*>(data)[i]);
        case Dfly2DType::BF16: return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(data)[i]);
        case Dfly2DType::F32:  return reinterpret_cast<const float*>(data)[i];
        case Dfly2DType::I32:  return float(reinterpret_cast<const int32_t*>(data)[i]);
        default:               return 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Dfly2Safetensors
// ---------------------------------------------------------------------------

Dfly2Safetensors::~Dfly2Safetensors() { close(); }

void Dfly2Safetensors::close() {
    if (map_) {
        ::munmap(const_cast<uint8_t*>(map_), size_);
        map_ = nullptr;
    }
    size_ = 0;
    path_.clear();
    tensors_.clear();
}

const Dfly2Tensor* Dfly2Safetensors::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

bool Dfly2Safetensors::open(const std::string& path, std::string& err) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "failed to open safetensors: " + path; return false; }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        err = "invalid safetensors file size: " + path;
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) { err = "mmap failed for safetensors: " + path; return false; }

    const uint8_t* base = static_cast<const uint8_t*>(mapped);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, 8);
    if (hdr_len == 0 || 8 + hdr_len > file_size) {
        ::munmap(mapped, file_size);
        err = "corrupt safetensors header length: " + path;
        return false;
    }

    std::unordered_map<std::string, StEntry> entries;
    if (!parse_safetensors_header(reinterpret_cast<const char*>(base + 8), hdr_len, entries, err)) {
        ::munmap(mapped, file_size);
        return false;
    }

    const size_t data_size = file_size - 8 - size_t(hdr_len);
    const uint8_t* data_base = base + 8 + hdr_len;
    tensors_.clear();
    for (auto& [name, e] : entries) {
        if (e.off_beg > e.off_end || e.off_end > data_size) {
            ::munmap(mapped, file_size);
            err = "data_offsets out of range for tensor " + name;
            return false;
        }
        Dfly2Tensor t;
        t.name = name;
        t.dtype = dtype_from_str(e.dtype);
        t.shape = e.shape;
        t.nbytes = e.off_end - e.off_beg;
        t.data = data_base + e.off_beg;
        const size_t esz = dfly2_dtype_size(t.dtype);
        if (esz && t.nbytes != size_t(t.numel()) * esz) {
            ::munmap(mapped, file_size);
            err = "shape/dtype size mismatch for tensor " + name;
            return false;
        }
        tensors_.emplace(t.name, t);
    }
    map_ = base;
    size_ = file_size;
    path_ = path;
    return true;
}

// ---------------------------------------------------------------------------
// Dfly2Checkpoint
// ---------------------------------------------------------------------------

void Dfly2Checkpoint::reset() {
    model.close();
    shared_head.close();
    layers.clear();
    final_norm = fc = hidden_norm = nullptr;
    eh_proj = eh_e_norm = eh_h_norm = nullptr;
    corr_gate = corr_up = corr_down = corr_h_norm = corr_e_norm = nullptr;
    sel_proj = sel_pred_cb = sel_succ_cb = conf_head = nullptr;
    token_embd = lm_head = nullptr;
    cfg = Dfly2Config{};
    loaded = false;
}

// ---------------------------------------------------------------------------
// Dfly2Loader
// ---------------------------------------------------------------------------

const char* dfly2_dtype_name(Dfly2DType t) {
    switch (t) {
        case Dfly2DType::F16:  return "F16";
        case Dfly2DType::BF16: return "BF16";
        case Dfly2DType::F32:  return "F32";
        case Dfly2DType::I32:  return "I32";
        default:               return "OTHER";
    }
}

size_t dfly2_dtype_size(Dfly2DType t) {
    switch (t) {
        case Dfly2DType::F16:
        case Dfly2DType::BF16: return 2;
        case Dfly2DType::F32:
        case Dfly2DType::I32:  return 4;
        default:               return 0;
    }
}

bool Dfly2Loader::load(const std::string& path, Dfly2Checkpoint& out,
                       std::string& err, const Dfly2Config& expected) {
    out.reset();
    out.cfg = expected;

    std::string st_path = path;
    std::string sh_path;
    const bool direct = (path.size() >= 12 &&
                         path.substr(path.size() - 12) == ".safetensors");
    if (!direct) {
        if (!st_path.empty() && st_path.back() != '/') st_path += '/';
        sh_path = st_path + "shared_head.safetensors";
        st_path += "model.safetensors";
    }
    if (!out.model.open(st_path, err)) { err = "DFly2: " + err; return false; }
    if (!sh_path.empty()) {
        if (FILE* probe = std::fopen(sh_path.c_str(), "rb")) {
            std::fclose(probe);
            if (!out.shared_head.open(sh_path, err)) { err = "DFly2: " + err; return false; }
        }
    }

    // Derive dims the caller left open (field <= 0).
    Dfly2Config& c = out.cfg;
    if (c.n_layers <= 0) {
        int n = 0;
        while (n < 256 && out.model.find("layers." + std::to_string(n) +
                                         ".input_layernorm.weight")) ++n;
        if (n == 0) { err = "DFly2: no layers.N.* tensors found"; return false; }
        c.n_layers = n;
    }
    if (c.hidden_size <= 0) {
        const Dfly2Tensor* t = find_in(out.model, out.shared_head, "norm.weight");
        if (!t || t->numel() <= 0) { err = "DFly2: cannot derive hidden_size"; return false; }
        c.hidden_size = int(t->numel());
    }
    if (c.inter_size <= 0) {
        const Dfly2Tensor* t = out.model.find("layers.0.mlp.gate_proj.weight");
        if (!t || t->shape.size() != 2) { err = "DFly2: cannot derive inter_size"; return false; }
        c.inter_size = int(t->shape[0]);
    }
    if (!validate(out, err)) return false;
    out.loaded = true;
    return true;
}

bool Dfly2Loader::validate(Dfly2Checkpoint& ckpt, std::string& err) {
    const Dfly2Config& c = ckpt.cfg;
    if (!ckpt.model.is_open()) { err = "DFly2: model file not open"; return false; }
    if (c.n_layers <= 0 || c.hidden_size <= 0 || c.inter_size <= 0 ||
        c.n_q_heads <= 0 || c.n_kv_heads <= 0 || c.head_dim <= 0) {
        err = "DFly2: invalid config dims";
        return false;
    }
    if (c.n_q_heads % c.n_kv_heads != 0) {
        err = "DFly2: n_q_heads must be a multiple of n_kv_heads";
        return false;
    }
    const int64_t H  = c.hidden_size;
    const int64_t I  = c.inter_size;
    const int64_t hd = c.head_dim;
    const int64_t qo = c.q_out_dim();
    const int64_t ko = c.kv_out_dim();
    const int64_t qi = c.attn_in_dim();

    ckpt.layers.assign(size_t(c.n_layers), Dfly2LayerRef{});
    auto req = [&](const std::string& name, std::initializer_list<int64_t> dims,
                   bool norm, const Dfly2Tensor*& dst) -> bool {
        const Dfly2Tensor* t = ckpt.model.find(name);
        if (!t) { err = "DFly2: missing tensor " + name; return false; }
        if (!t->shape_is(dims)) { err = "DFly2: bad shape for " + name; return false; }
        if (!(norm ? is_norm_dtype(t->dtype) : is_weight_dtype(t->dtype))) {
            err = "DFly2: bad dtype " + std::string(dfly2_dtype_name(t->dtype)) +
                  " for " + name;
            return false;
        }
        dst = t;
        return true;
    };

    for (int i = 0; i < c.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Dfly2LayerRef& lw = ckpt.layers[size_t(i)];
        if (!req(p + "input_layernorm.weight", {H}, true, lw.input_norm) ||
            !req(p + "post_attention_layernorm.weight", {H}, true, lw.post_attn_norm) ||
            !req(p + "self_attn.q_proj.weight", {qo, H}, false, lw.q_proj) ||
            !req(p + "self_attn.k_proj.weight", {ko, H}, false, lw.k_proj) ||
            !req(p + "self_attn.v_proj.weight", {ko, H}, false, lw.v_proj) ||
            !req(p + "self_attn.o_proj.weight", {H, qi}, false, lw.o_proj) ||
            !req(p + "self_attn.q_norm.weight", {hd}, true, lw.q_norm) ||
            !req(p + "self_attn.k_norm.weight", {hd}, true, lw.k_norm) ||
            !req(p + "mlp.gate_proj.weight", {I, H}, false, lw.gate_proj) ||
            !req(p + "mlp.up_proj.weight", {I, H}, false, lw.up_proj) ||
            !req(p + "mlp.down_proj.weight", {H, I}, false, lw.down_proj)) {
            return false;
        }
    }
    // A stray extra layer means the checkpoint was trained for a deeper student.
    if (ckpt.model.find("layers." + std::to_string(c.n_layers) +
                        ".input_layernorm.weight")) {
        err = "DFly2: checkpoint has more layers than configured n_layers";
        return false;
    }
    if (!req("norm.weight", {H}, true, ckpt.final_norm)) return false;

    // ---- Optional groups (all-or-nothing) ----
    const Dfly2Tensor* fcw = ckpt.model.find("fc.weight");
    const Dfly2Tensor* hn  = ckpt.model.find("hidden_norm.weight");
    if (fcw || hn) {
        if (!req("fc.weight", {H, 5 * H}, false, ckpt.fc) ||
            !req("hidden_norm.weight", {H}, true, ckpt.hidden_norm)) return false;
        ckpt.cfg.has_tap_fusion = true;
    }
    const Dfly2Tensor* eh = ckpt.model.find("mtp_fusion.eh_proj.weight");
    if (eh) {
        if (!req("mtp_fusion.eh_proj.weight", {H, 2 * H}, false, ckpt.eh_proj) ||
            !req("mtp_fusion.e_norm.weight", {H}, true, ckpt.eh_e_norm) ||
            !req("mtp_fusion.h_norm.weight", {H}, true, ckpt.eh_h_norm)) return false;
        ckpt.cfg.has_mtp_fusion = true;
    }
    const Dfly2Tensor* cg = ckpt.model.find("hidden_correction.gate_proj.weight");
    if (cg) {
        if (!req("hidden_correction.gate_proj.weight", {H, 2 * H}, false, ckpt.corr_gate) ||
            !req("hidden_correction.up_proj.weight", {H, 2 * H}, false, ckpt.corr_up) ||
            !req("hidden_correction.down_proj.weight", {H, H}, false, ckpt.corr_down) ||
            !req("hidden_correction.h_norm.weight", {H}, true, ckpt.corr_h_norm) ||
            !req("hidden_correction.e_norm.weight", {H}, true, ckpt.corr_e_norm)) return false;
        ckpt.cfg.has_hidden_correction = true;
    }
    const Dfly2Tensor* sp = ckpt.model.find("candidate_selector.hidden_projection.weight");
    if (sp) {
        const int64_t sr = c.selector_rank > 0 ? c.selector_rank : 256;
        if (!req("candidate_selector.hidden_projection.weight", {sr, H}, false, ckpt.sel_proj)) return false;
        ckpt.sel_pred_cb = ckpt.model.find("candidate_selector.predecessor_codebook");
        ckpt.sel_succ_cb = ckpt.model.find("candidate_selector.successor_codebook");
        if (!ckpt.sel_pred_cb || !ckpt.sel_succ_cb) {
            err = "DFly2: candidate_selector codebooks incomplete";
            return false;
        }
        ckpt.cfg.has_candidate_selector = true;
    }
    const Dfly2Tensor* ch = ckpt.model.find("confidence_head.weight");
    if (ch) {
        if (ch->shape.size() != 2 || ch->shape[1] != H ||
            !is_weight_dtype(ch->dtype)) {
            err = "DFly2: bad shape/dtype for confidence_head.weight";
            return false;
        }
        ckpt.conf_head = ch;
        ckpt.cfg.has_confidence_head = true;
    }

    // ---- Shared head: token_embd / lm_head (tie + untied) ----
    ckpt.token_embd = find_in(ckpt.model, ckpt.shared_head, "token_embd.weight");
    if (!ckpt.token_embd) { err = "DFly2: missing token_embd.weight"; return false; }
    if (ckpt.token_embd->shape.size() != 2 || ckpt.token_embd->shape[1] != H ||
        !is_weight_dtype(ckpt.token_embd->dtype)) {
        err = "DFly2: bad shape/dtype for token_embd.weight";
        return false;
    }
    if (c.vocab_size > 0 && ckpt.token_embd->shape[0] != c.vocab_size) {
        err = "DFly2: token_embd vocab mismatch";
        return false;
    }
    ckpt.cfg.vocab_size = int(ckpt.token_embd->shape[0]);
    const int64_t V = ckpt.cfg.vocab_size;

    const Dfly2Tensor* lm = find_in(ckpt.model, ckpt.shared_head, "lm_head.weight");
    if (!lm) lm = find_in(ckpt.model, ckpt.shared_head, "output.weight");
    if (lm) {
        if (lm->shape.size() != 2 || lm->shape[0] != V || lm->shape[1] != H ||
            !is_weight_dtype(lm->dtype)) {
            err = "DFly2: bad shape/dtype for lm_head.weight";
            return false;
        }
        ckpt.lm_head = lm;
        ckpt.cfg.tie_embeddings = false;
    } else {
        ckpt.lm_head = ckpt.token_embd;
        ckpt.cfg.tie_embeddings = true;
    }
    // Codebooks (when present) must cover the resolved vocab.
    if (ckpt.cfg.has_candidate_selector) {
        const int64_t sr = c.selector_rank > 0 ? c.selector_rank : 256;
        for (const Dfly2Tensor* cb : {ckpt.sel_pred_cb, ckpt.sel_succ_cb}) {
            if (cb->shape.size() != 2 || cb->shape[0] != V || cb->shape[1] != sr ||
                !is_weight_dtype(cb->dtype)) {
                err = "DFly2: candidate_selector codebook shape/dtype mismatch";
                return false;
            }
        }
    }

    // ---- Paired QSA12 layer mapping sanity ----
    if (c.n_paired_layers <= 0 || c.n_paired_layers > Dfly2Config::kMaxPairedLayers) {
        err = "DFly2: invalid n_paired_layers";
        return false;
    }
    for (int i = 0; i < c.n_paired_layers; ++i) {
        if (c.paired_layers[i] < 0) { err = "DFly2: negative paired layer id"; return false; }
        for (int j = i + 1; j < c.n_paired_layers; ++j) {
            if (c.paired_layers[i] == c.paired_layers[j]) {
                err = "DFly2: duplicate paired layer id";
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// QSA12 sparse attention — host reference (see dfly2_qsa.hpp)
// ---------------------------------------------------------------------------

int dfly2_expand_sparse_positions(const Dfly2SparseIndex& sel, int kv_len,
                                  int32_t* out_positions, int out_cap) {
    if (!out_positions || out_cap < 0 || kv_len <= 0 || sel.tile_size <= 0) return 0;
    if (sel.n_tiles > 0 && !sel.tile_ids) return 0;
    const int hi = std::min(sel.anchor_pos, kv_len - 1);
    if (hi < 0) return 0;
    const int max_tile = hi / sel.tile_size;
    std::vector<int32_t> pos;
    if (sel.n_tiles > 0) {
        std::vector<int32_t> tiles(sel.tile_ids, sel.tile_ids + sel.n_tiles);
        std::sort(tiles.begin(), tiles.end());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
        for (int32_t t : tiles) {
            if (t < 0 || t > max_tile) continue;
            const int base = int(t) * sel.tile_size;
            const int lim = std::min(base + sel.tile_size, hi + 1);
            for (int p = base; p < lim; ++p) pos.push_back(p);
        }
    }
    // Forced local window (design doc §5 / trainer ctx_local): the last
    // local_tiles*tile_size *token* positions <= anchor_pos, unioned +
    // deduplicated — a no-op when the tiles already cover the window.
    if (sel.local_tiles > 0) {
        const int lo = std::max(0, hi - sel.local_tiles * sel.tile_size + 1);
        for (int p = lo; p <= hi; ++p) pos.push_back(p);
    }
    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    if (int(pos.size()) > out_cap) return -1;
    std::memcpy(out_positions, pos.data(), pos.size() * sizeof(int32_t));
    return int(pos.size());
}

bool dfly2_qsa_attention_ref(const float* q_gated, const float* blk_k,
                             const float* blk_v, int B, int n_q, int n_kv,
                             int hd, const Dfly2QsaKvView& ctx,
                             const Dfly2SparseIndex& sel, bool causal_block,
                             float* out) {
    if (!q_gated || !blk_k || !blk_v || !out ||
        B <= 0 || n_q <= 0 || n_kv <= 0 || hd <= 0) return false;
    if (n_q % n_kv != 0) return false;
    if (ctx.len > 0 &&
        (!ctx.k || !ctx.v || ctx.hd != hd || ctx.n_kv != n_kv)) return false;
    const float scale = 1.0f / std::sqrt(float(hd));
    const int group = n_q / n_kv;

    std::vector<int32_t> pos;
    int n_ctx = 0;
    if ((sel.n_tiles > 0 || sel.local_tiles > 0) && ctx.len > 0) {
        // Upper bound on the union: selected tiles + local window span.
        const int cap = sel.n_tiles * sel.tile_size + sel.local_tiles * sel.tile_size;
        pos.resize(size_t(cap));
        n_ctx = dfly2_expand_sparse_positions(sel, ctx.len, pos.data(), int(pos.size()));
        if (n_ctx < 0) return false;
    }
    const int64_t hs = ctx.head_stride ? ctx.head_stride : int64_t(ctx.len) * hd;
    const int64_t ss = ctx.seq_stride  ? ctx.seq_stride  : hd;

    std::vector<float> scores(size_t(n_ctx) + size_t(B));
    std::vector<float> acc(size_t(hd), 0.0f);
    for (int r = 0; r < B; ++r) {
        const int blk_hi = causal_block ? r : B - 1;
        for (int h = 0; h < n_q; ++h) {
            const int kvh = h / group;
            const float* q = q_gated + (size_t(r) * n_q + h) * 2 * hd;
            const float* g = q + hd;
            int ns = 0;
            for (int i = 0; i < n_ctx; ++i) {
                const uint16_t* kp = ctx.k + int64_t(kvh) * hs + int64_t(pos[size_t(i)]) * ss;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += q[d] * dfly2_f16_to_f32(kp[d]);
                scores[size_t(ns++)] = s * scale;
            }
            for (int j = 0; j <= blk_hi; ++j) {
                const float* kp = blk_k + (size_t(j) * n_kv + kvh) * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += q[d] * kp[d];
                scores[size_t(ns++)] = s * scale;
            }
            float m = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < ns; ++i) m = std::max(m, scores[size_t(i)]);
            float denom = 0.0f;
            for (int i = 0; i < ns; ++i) {
                scores[size_t(i)] = std::exp(scores[size_t(i)] - m);
                denom += scores[size_t(i)];
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            int i = 0;
            for (; i < n_ctx; ++i) {
                const float w = scores[size_t(i)] / denom;
                const uint16_t* vp = ctx.v + int64_t(kvh) * hs + int64_t(pos[size_t(i)]) * ss;
                for (int d = 0; d < hd; ++d) acc[size_t(d)] += w * dfly2_f16_to_f32(vp[d]);
            }
            for (int j = 0; j <= blk_hi; ++j, ++i) {
                const float w = scores[size_t(i)] / denom;
                const float* vp = blk_v + (size_t(j) * n_kv + kvh) * hd;
                for (int d = 0; d < hd; ++d) acc[size_t(d)] += w * vp[d];
            }
            float* orow = out + (size_t(r) * n_q + h) * hd;
            for (int d = 0; d < hd; ++d) {
                orow[d] = acc[size_t(d)] / (1.0f + std::exp(-g[d]));
            }
        }
    }
    return true;
}

} // namespace uka
