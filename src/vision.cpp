#include "uka/vision.hpp"
#include "uka/prefill_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <stdexcept>
#include <unistd.h>

namespace uka {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_host(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Quantize row-major BF16 [N, K_src] -> UKA_Q8 [N, K_pad] (16B aligned qs_plane + fp16 scale_plane)
void quantize_bf16_to_uka_q8_pad(const uint16_t* src_bf16, int N, int K_src, int K_pad, std::vector<uint8_t>& dst) {
    const int nb_pad = K_pad >> 5;
    const size_t qs_bytes = static_cast<size_t>(N) * K_pad;
    const size_t sc_bytes = static_cast<size_t>(N) * nb_pad * sizeof(uint16_t);
    dst.resize(qs_bytes + sc_bytes);
    int8_t*   qs_plane = reinterpret_cast<int8_t*>(dst.data());
    uint16_t* sc_plane = reinterpret_cast<uint16_t*>(dst.data() + qs_bytes);

    const int n_threads = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int tid = 0; tid < n_threads; ++tid) {
        const int r0 = (N * tid) / n_threads;
        const int r1 = (N * (tid + 1)) / n_threads;
        threads.emplace_back([=]() {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * K_src;
                int8_t*         qrow = qs_plane + static_cast<size_t>(r) * K_pad;
                uint16_t*       sblk = sc_plane + static_cast<size_t>(r) * nb_pad;
                for (int b = 0; b < nb_pad; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    const int base = b * 32;
                    for (int j = 0; j < 32; ++j) {
                        const float v = (base + j < K_src) ? bf16_to_f32_host(srow[base + j]) : 0.0f;
                        vals[j] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    const float d = amax / 127.0f;
                    const uint16_t dh = f32_to_f16_host(d);
                    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    sblk[b] = dh;
                    for (int j = 0; j < 32; ++j) {
                        int q = static_cast<int>(std::lrintf(vals[j] * inv_d));
                        qrow[base + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

bool parse_ppm_p6(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 2 || data[0] != 'P' || data[1] != '6') return false;
    try {
        auto image = mm::decode({data, len});
        rgb = std::move(image.rgb);
        w = image.width;
        h = image.height;
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

bool decode_image_via_ffmpeg(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
    // Quote path safely for shell
    std::string safe;
    safe.reserve(path.size() + 8);
    safe.push_back('\'');
    for (char c : path) {
        if (c == '\'') safe += "'\\''";
        else safe.push_back(c);
    }
    safe.push_back('\'');
    std::string cmd = "ffmpeg -v error -i " + safe + " -frames:v 1 -f image2pipe -vcodec ppm -";
    FILE* fp = ::popen(cmd.c_str(), "r");
    if (!fp) {
        err = "Failed to invoke ffmpeg for image decoding";
        return false;
    }
    std::vector<uint8_t> ppm;
    uint8_t buf[16384];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        ppm.insert(ppm.end(), buf, buf + n);
    }
    int rc = ::pclose(fp);
    if (rc != 0 || ppm.empty()) {
        err = "ffmpeg failed to decode image: " + path;
        return false;
    }
    if (!parse_ppm_p6(ppm.data(), ppm.size(), rgb, w, h)) {
        err = "Failed to parse decoded PPM stream from ffmpeg";
        return false;
    }
    return true;
}

} // namespace

VisionEncoder::~VisionEncoder() {
    unload();
}

void VisionEncoder::release_gpu() {
    if (!vram_allocs_.empty()) {
        hipSetDevice(primary_dev_id_);
        for (void* p : vram_allocs_) hipFree(p);
        vram_allocs_.clear();
    }
    for (auto& bw : blocks_) bw = BlockWeights{};
    post_ln_w_ = post_ln_b_ = nullptr;
    mm0_w_ = mm2_w_ = nullptr;
    mm0_b_ = mm2_b_ = nullptr;
    patch_w_.clear();
    temporal_w_.clear();
    patch_b_.clear();
    pos_emb_.clear();
    resident_ = false;
}

void VisionEncoder::unload() {
    release_gpu();
    configured_ = false;
    ondemand_ = false;
    mmproj_path_.clear();
}

bool VisionEncoder::load(const std::string& mmproj_gguf_path, int primary_dev_id, std::string& err) {
    unload();
    primary_dev_id_ = primary_dev_id;
    mmproj_path_    = mmproj_gguf_path;

    const char* od = std::getenv("UKA_VISION_ONDEMAND");
    ondemand_ = ondemand_request_ || (od && od[0] != '\0' && !(od[0] == '0' && od[1] == '\0'));

    if (ondemand_) {
        // Defer all GPU work: just make sure the file exists and looks like a
        // GGUF so a bad --mmproj fails fast at startup instead of per request.
        std::ifstream f(mmproj_gguf_path, std::ios::binary);
        char magic[4] = {};
        if (!f || !f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "Cannot open mmproj GGUF: " + mmproj_gguf_path;
            unload();
            return false;
        }
        configured_ = true;
        std::fprintf(stderr, "[uka-vision] On-demand mode: %s deferred (0 B VRAM until first image)\n",
                     mmproj_gguf_path.c_str());
        return true;
    }

    configured_ = true;
    if (!ensure_gpu_loaded(err)) {
        unload();
        return false;
    }
    return true;
}

bool VisionEncoder::ensure_gpu_loaded(std::string& err) {
    if (!configured_) { err = "Vision encoder not loaded"; return false; }
    if (resident_) return true;
    if (mmproj_path_.empty()) { err = "Vision mmproj path not set"; return false; }
    return load_weights_(err);
}

bool VisionEncoder::load_weights_(std::string& err) {
    GgufModel gm;
    if (!gm.open(mmproj_path_, err)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    hipSetDevice(primary_dev_id_);

    auto upload_f32 = [&](const std::string& name, float*& dst, size_t expected_elems) -> bool {
        const GgufTensor* t = gm.find(name);
        if (!t || t->type != TensorType::F32) {
            err = "Missing or non-F32 mmproj tensor: " + name;
            return false;
        }
        if (t->nbytes != expected_elems * sizeof(float)) {
            err = "Unexpected size for mmproj tensor: " + name;
            return false;
        }
        void* p = nullptr;
        if (hipMalloc(&p, t->nbytes) != hipSuccess) { err = "hipMalloc failed for " + name; return false; }
        if (hipMemcpy(p, t->ptr, t->nbytes, hipMemcpyHostToDevice) != hipSuccess) {
            hipFree(p);
            err = "Failed to upload " + name;
            return false;
        }
        dst = static_cast<float*>(p);
        vram_allocs_.push_back(p);
        return true;
    };

    size_t total_vram = 0;
    auto upload_bf16_q8 = [&](const std::string& name, void*& dst, int N, int K_src, int K_pad) -> bool {
        const GgufTensor* t = gm.find(name);
        if (!t) { err = "Missing mmproj tensor: " + name; return false; }
        std::vector<uint8_t> qbuf;
        if (t->type == TensorType::BF16) {
            quantize_bf16_to_uka_q8_pad(reinterpret_cast<const uint16_t*>(t->ptr), N, K_src, K_pad, qbuf);
        } else if (t->type == TensorType::F32) {
            // Convert F32 -> BF16 -> UKA_Q8 fallback
            std::vector<uint16_t> tmp(static_cast<size_t>(N) * K_src);
            const float* fp = reinterpret_cast<const float*>(t->ptr);
            for (size_t i = 0; i < tmp.size(); ++i) {
                uint32_t u; std::memcpy(&u, fp + i, 4);
                tmp[i] = static_cast<uint16_t>(u >> 16);
            }
            quantize_bf16_to_uka_q8_pad(tmp.data(), N, K_src, K_pad, qbuf);
        } else {
            err = "Unsupported mmproj weight type for " + name;
            return false;
        }
        void* p = nullptr;
        if (hipMalloc(&p, qbuf.size()) != hipSuccess) { err = "hipMalloc failed for " + name; return false; }
        if (hipMemcpy(p, qbuf.data(), qbuf.size(), hipMemcpyHostToDevice) != hipSuccess) {
            hipFree(p);
            err = "Failed to upload " + name;
            return false;
        }
        dst = p;
        vram_allocs_.push_back(p);
        total_vram += qbuf.size();
        return true;
    };

    // Host patch embeddings (sum temporal frame 0 + frame 1 for still images!) and 2D position embeddings
    const GgufTensor* tw0 = gm.find("v.patch_embd.weight");
    const GgufTensor* tw1 = gm.find("v.patch_embd.weight.1");
    const GgufTensor* tb  = gm.find("v.patch_embd.bias");
    const GgufTensor* tp  = gm.find("v.position_embd.weight");
    if (!tw0 || !tb || !tp) {
        err = "Missing patch_embd or position_embd in mmproj";
        return false;
    }
    const size_t pw_elems = static_cast<size_t>(kEmbedDim) * 3 * kPatchSize * kPatchSize;
    auto valid = [](const GgufTensor* t, size_t count) {
        return t->type == TensorType::F32 && t->nbytes == count * sizeof(float);
    };
    if (!valid(tw0, pw_elems) || (tw1 && !valid(tw1, pw_elems)) ||
        !valid(tb, kEmbedDim) || !valid(tp, size_t(kPosGridSize) * kPosGridSize * kEmbedDim)) {
        err = "Invalid mmproj patch or position tensor shape or type";
        return false;
    }
    patch_w_.assign(pw_elems, 0.0f);
    const float* w0f = reinterpret_cast<const float*>(tw0->ptr);
    const float* w1f = tw1 ? reinterpret_cast<const float*>(tw1->ptr) : nullptr;
    if (w1f) {
        temporal_w_.assign(w0f, w0f + pw_elems);
        temporal_w_.insert(temporal_w_.end(), w1f, w1f + pw_elems);
    }
    for (size_t i = 0; i < pw_elems; ++i) {
        patch_w_[i] = w0f[i] + (w1f ? w1f[i] : 0.0f);
    }
    patch_b_.assign(reinterpret_cast<const float*>(tb->ptr), reinterpret_cast<const float*>(tb->ptr) + kEmbedDim);
    pos_emb_.assign(reinterpret_cast<const float*>(tp->ptr),
                    reinterpret_cast<const float*>(tp->ptr) + static_cast<size_t>(kPosGridSize * kPosGridSize) * kEmbedDim);

    // 27 ViT Transformer blocks
    for (int l = 0; l < kNumLayers; ++l) {
        auto& bw = blocks_[l];
        std::string pfx = "v.blk." + std::to_string(l) + ".";
        if (!upload_f32(pfx + "ln1.weight",      bw.ln1_w, kEmbedDim) ||
            !upload_f32(pfx + "ln1.bias",        bw.ln1_b, kEmbedDim) ||
            !upload_bf16_q8(pfx + "attn_qkv.weight", bw.qkv_w, 3 * kEmbedDim, kEmbedDim, kEmbedDim) ||
            !upload_f32(pfx + "attn_qkv.bias",   bw.qkv_b, 3 * kEmbedDim) ||
            !upload_bf16_q8(pfx + "attn_out.weight", bw.attn_out_w, kEmbedDim, kEmbedDim, kEmbedDim) ||
            !upload_f32(pfx + "attn_out.bias",   bw.attn_out_b, kEmbedDim) ||
            !upload_f32(pfx + "ln2.weight",      bw.ln2_w, kEmbedDim) ||
            !upload_f32(pfx + "ln2.bias",        bw.ln2_b, kEmbedDim) ||
            !upload_bf16_q8(pfx + "ffn_up.weight",   bw.ffn_up_w, kFfnDim, kEmbedDim, kEmbedDim) ||
            !upload_f32(pfx + "ffn_up.bias",     bw.ffn_up_b, kFfnDim) ||
            !upload_bf16_q8(pfx + "ffn_down.weight", bw.ffn_down_w, kEmbedDim, kFfnDim, kFfnDimPad) ||
            !upload_f32(pfx + "ffn_down.bias",   bw.ffn_down_b, kEmbedDim)) {
            release_gpu();
            return false;
        }
    }

    // Post-LN + 2x2 Spatial Patch Merger (mm.0, mm.2)
    if (!upload_f32("v.post_ln.weight", post_ln_w_, kEmbedDim) ||
        !upload_f32("v.post_ln.bias",   post_ln_b_, kEmbedDim) ||
        !upload_bf16_q8("mm.0.weight",  mm0_w_, kMergeDim, kMergeDim, kMergeDim) ||
        !upload_f32("mm.0.bias",        mm0_b_, kMergeDim) ||
        !upload_bf16_q8("mm.2.weight",  mm2_w_, kProjDim, kMergeDim, kMergeDim) ||
        !upload_f32("mm.2.bias",        mm2_b_, kProjDim)) {
        release_gpu();
        return false;
    }

    resident_ = true;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[uka-vision] Loaded %s (%.1f MiB UKA_Q8 on R9700 VRAM, 27 ViT layers, %.2fs)\n",
                 mmproj_path_.c_str(), double(total_vram) / (1024.0 * 1024.0), dt);
    return true;
}

bool VisionEncoder::encode_image_file(const std::string& path, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err) {
    if (!configured_) { err = "Vision encoder not loaded"; return false; }
    bool ok = false;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Cannot open image file: " + path;
    } else {
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<uint8_t> rgb;
        int w = 0, h = 0;
        if (parse_ppm_p6(raw.data(), raw.size(), rgb, w, h) ||
            decode_image_via_ffmpeg(path, rgb, w, h, err)) {
            ok = encode_rgb(std::move(rgb), w, h, out_embeds, out_n_tokens, ps, err);
        }
    }
    return ok;
}

bool VisionEncoder::encode_image_bytes(const uint8_t* data, size_t len, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err) {
    if (!configured_) { err = "Vision encoder not loaded"; return false; }
    if (!data || !len) { err = "Empty image"; return false; }
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    bool ok = false;
    if (parse_ppm_p6(data, len, rgb, w, h)) {
        ok = encode_rgb(std::move(rgb), w, h, out_embeds, out_n_tokens, ps, err);
    } else {
        if (len >= 2 && data[0] == 'P' && data[1] == '6') {
            err = "Invalid PPM image";
            return false;
        }
        // Write to temporary file and decode via ffmpeg
        char tmp_path[] = "/tmp/uka_img_XXXXXX";
        const int tmp_fd = ::mkstemp(tmp_path);
        if (tmp_fd < 0) {
            err = "Failed to create temp image file";
        } else {
            bool wrote = true;
            size_t off = 0;
            while (off < len) {
                const ssize_t n = ::write(tmp_fd, data + off, len - off);
                if (n <= 0) {
                    wrote = false;
                    err = "Failed to write temp image file";
                    break;
                }
                off += static_cast<size_t>(n);
            }
            if (::close(tmp_fd) != 0 && wrote) {
                wrote = false;
                err = "Failed to close temp image file";
            }
            if (wrote) {
                ok = decode_image_via_ffmpeg(tmp_path, rgb, w, h, err) &&
                     encode_rgb(std::move(rgb), w, h, out_embeds, out_n_tokens, ps, err);
            }
            ::unlink(tmp_path);
        }
    }
    return ok;
}

void QwenEncoder::load() {
    std::string err;
    if (!vision_.ensure_gpu_loaded(err)) throw std::runtime_error(err);
}

void QwenEncoder::release() noexcept {
    vision_.release_gpu();
}

std::vector<float> QwenEncoder::encode(const mm::Patches& p) {
    if (!vision_.gpu_resident() || p.model != mm::Model::Qwen || p.patch != VisionEncoder::kPatchSize ||
        p.merge != VisionEncoder::kSpatialMerge || p.temporal != 2 || p.groups <= 0 ||
        p.height <= 0 || p.width <= 0 || p.height % p.merge || p.width % p.merge ||
        int64_t(p.height) * p.width > INT_MAX / VisionEncoder::kFfnDimPad ||
        p.pixels.size() != size_t(p.groups) * p.height * p.width * 1536 ||
        (p.kind == mm::Kind::Video && vision_.temporal_w_.empty()))
        throw std::invalid_argument("patches incompatible with Qwen mmproj");
    const size_t stride = size_t(p.height / p.merge) * (p.width / p.merge) * VisionEncoder::kProjDim;
    std::vector<float> result(stride * p.groups);
    std::string err;
    // ViT attention is local to one temporal tubelet group.
    for (int t = 0; t < p.groups; ++t)
        if (!vision_.encode_group(p, t, result.data() + t * stride, stream_, err))
            throw std::runtime_error(err);
    return result;
}

bool VisionEncoder::encode_rgb(std::vector<uint8_t> rgb, int img_w, int img_h, std::vector<float>& out_embeds,
                               int& out_n_tokens, hipStream_t ps, std::string& err) {
    try {
        auto patches = mm::preprocess({mm::Kind::Image, img_w, img_h, 0, std::move(rgb)},
                                      mm::qwen(), image_options_);
        struct Release {
            VisionEncoder& v;
            ~Release() { if (v.ondemand()) v.release_gpu(); }
        } release{*this};
        if (!ensure_gpu_loaded(err)) return false;
        out_embeds = QwenEncoder(*this, ps).encode(patches);
        out_n_tokens = patches.tokens();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool VisionEncoder::encode_group(const mm::Patches& patches, int group, float* output,
                                 hipStream_t ps, std::string& err) {
    const int grid_h = patches.height, grid_w = patches.width;
    const int N_patches = grid_h * grid_w;
    const int N_merged  = N_patches / 4;

    std::vector<int32_t> pos_yx(static_cast<size_t>(N_patches) * 2);
    std::vector<float> h_hidden(static_cast<size_t>(N_patches) * kEmbedDim);

    // Build patch index list in 2x2 block order
    struct PatchCoord { int py, px; };
    std::vector<PatchCoord> coords;
    coords.reserve(N_patches);
    for (int by = 0; by < grid_h / 2; ++by) {
        for (int bx = 0; bx < grid_w / 2; ++bx) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    coords.push_back({by * 2 + dy, bx * 2 + dx});
                }
            }
        }
    }
    for (int i = 0; i < N_patches; ++i) {
        pos_yx[i * 2 + 0] = coords[i].py;
        pos_yx[i * 2 + 1] = coords[i].px;
    }

    // Parallel CPU patch projection + 2D bilinear position embedding (~5 ms on 16 threads)
    const int nt = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int tid = 0; tid < nt; ++tid) {
        const int p0 = (N_patches * tid) / nt;
        const int p1 = (N_patches * (tid + 1)) / nt;
        workers.emplace_back([&, p0, p1]() {
            float patch_vec[3 * kPatchSize * kPatchSize];
            for (int pidx = p0; pidx < p1; ++pidx) {
                const int py = coords[pidx].py;
                const int px = coords[pidx].px;
                const float* pair = patches.pixels.data() + (size_t(group) * N_patches + pidx) * 1536;
                for (int c = 0; c < 3; ++c)
                    std::copy_n(pair + c * 512, 256, patch_vec + c * 256);
                // Bilinear 2D position embedding from 48x48 grid
                const float gy = (grid_h > 1) ? (float(py) * float(kPosGridSize - 1) / float(grid_h - 1)) : 0.0f;
                const float gx = (grid_w > 1) ? (float(px) * float(kPosGridSize - 1) / float(grid_w - 1)) : 0.0f;
                const int gy0 = std::min(kPosGridSize - 1, static_cast<int>(gy));
                const int gy1 = std::min(kPosGridSize - 1, gy0 + 1);
                const int gx0 = std::min(kPosGridSize - 1, static_cast<int>(gx));
                const int gx1 = std::min(kPosGridSize - 1, gx0 + 1);
                const float wy = gy - gy0;
                const float wx = gx - gx0;
                const float* pe00 = pos_emb_.data() + static_cast<size_t>(gy0 * kPosGridSize + gx0) * kEmbedDim;
                const float* pe01 = pos_emb_.data() + static_cast<size_t>(gy0 * kPosGridSize + gx1) * kEmbedDim;
                const float* pe10 = pos_emb_.data() + static_cast<size_t>(gy1 * kPosGridSize + gx0) * kEmbedDim;
                const float* pe11 = pos_emb_.data() + static_cast<size_t>(gy1 * kPosGridSize + gx1) * kEmbedDim;

                float* dst = h_hidden.data() + static_cast<size_t>(pidx) * kEmbedDim;
                for (int d = 0; d < kEmbedDim; ++d) {
                    const float* wrow = patch_w_.data() + static_cast<size_t>(d) * 768;
                    float sum = patch_b_[d];
                    if (patches.kind == mm::Kind::Image) {
                        for (int j = 0; j < 768; ++j) sum += wrow[j] * patch_vec[j];
                    } else {
                        const float* w0 = temporal_w_.data() + size_t(d) * 768;
                        const float* w1 = w0 + kEmbedDim * 768;
                        for (int j = 0; j < 768; ++j)
                            sum += w0[j] * patch_vec[j] + w1[j] * pair[(j / 256) * 512 + 256 + j % 256];
                    }
                    const float pe = (pe00[d] * (1.0f - wx) + pe01[d] * wx) * (1.0f - wy) +
                                     (pe10[d] * (1.0f - wx) + pe11[d] * wx) * wy;
                    dst[d] = sum + pe;
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    // 4. Allocate temporary GPU buffers for ViT forward pass (~60 MiB)
    hipSetDevice(primary_dev_id_);
    std::vector<void*> tmp;
    auto alloc_tmp = [&](auto*& ptr, size_t cnt) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, cnt * sizeof(*ptr)) != hipSuccess) {
            err = "hipMalloc failed in VisionEncoder";
            return false;
        }
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
        tmp.push_back(p);
        return true;
    };
    auto free_tmp = [&]() {
        for (void* p : tmp) hipFree(p);
    };

    float *d_x = nullptr, *d_norm = nullptr, *d_qkv = nullptr, *d_attn = nullptr, *d_proj = nullptr;
    float *d_ffn = nullptr, *d_ffn_pad = nullptr, *d_mm = nullptr, *d_out = nullptr;
    int32_t* d_pos = nullptr;
    if (!alloc_tmp(d_x,       static_cast<size_t>(N_patches) * kEmbedDim) ||
        !alloc_tmp(d_norm,    static_cast<size_t>(N_patches) * kEmbedDim) ||
        !alloc_tmp(d_qkv,     static_cast<size_t>(N_patches) * 3 * kEmbedDim) ||
        !alloc_tmp(d_attn,    static_cast<size_t>(N_patches) * kEmbedDim) ||
        !alloc_tmp(d_proj,    static_cast<size_t>(N_patches) * kEmbedDim) ||
        !alloc_tmp(d_ffn,     static_cast<size_t>(N_patches) * kFfnDim) ||
        !alloc_tmp(d_ffn_pad, static_cast<size_t>(N_patches) * kFfnDimPad) ||
        !alloc_tmp(d_mm,      static_cast<size_t>(N_merged)  * kMergeDim) ||
        !alloc_tmp(d_out,     static_cast<size_t>(N_merged)  * kProjDim) ||
        !alloc_tmp(d_pos,     static_cast<size_t>(N_patches) * 2)) {
        free_tmp();
        return false;
    }

    if (hipMemcpyAsync(d_x, h_hidden.data(), h_hidden.size() * sizeof(float), hipMemcpyHostToDevice, ps) != hipSuccess ||
        hipMemcpyAsync(d_pos, pos_yx.data(), pos_yx.size() * sizeof(int32_t), hipMemcpyHostToDevice, ps) != hipSuccess) {
        free_tmp();
        err = "Failed to upload vision features or positions";
        return false;
    }

    // Reuse the idle FFN buffer for attention, no global VRAM cache.
    static_assert(kFfnDim >= 3 * kEmbedDim);
    // 5. Run 27 ViT Transformer layers on R9700!
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& bw = blocks_[l];
        // Self-attention
        kernels::launch_vision_layernorm(d_x, bw.ln1_w, bw.ln1_b, d_norm, N_patches, kEmbedDim, ln_eps_, ps);
        kernels::launch_gemm(TensorType::UKA_Q8, bw.qkv_w, d_norm, d_qkv, N_patches, 3 * kEmbedDim, kEmbedDim, ps);
        kernels::launch_vision_qkv_rope_attn(d_qkv, bw.qkv_b, d_pos, d_attn, d_ffn, N_patches, kNumHeads, kHeadDim, rope_theta_, ps);
        kernels::launch_gemm(TensorType::UKA_Q8, bw.attn_out_w, d_attn, d_proj, N_patches, kEmbedDim, kEmbedDim, ps);
        kernels::launch_vision_bias_add(d_proj, bw.attn_out_b, d_x, N_patches, kEmbedDim, ps);
        std::swap(d_x, d_proj);

        // MLP (GELU + padded FFN_down)
        kernels::launch_vision_layernorm(d_x, bw.ln2_w, bw.ln2_b, d_norm, N_patches, kEmbedDim, ln_eps_, ps);
        kernels::launch_gemm(TensorType::UKA_Q8, bw.ffn_up_w, d_norm, d_ffn, N_patches, kFfnDim, kEmbedDim, ps);
        kernels::launch_vision_gelu_bias(d_ffn, bw.ffn_up_b, d_ffn_pad, N_patches, kFfnDim, kFfnDimPad, ps);
        kernels::launch_gemm(TensorType::UKA_Q8, bw.ffn_down_w, d_ffn_pad, d_proj, N_patches, kEmbedDim, kFfnDimPad, ps);
        kernels::launch_vision_bias_add(d_proj, bw.ffn_down_b, d_x, N_patches, kEmbedDim, ps);
        std::swap(d_x, d_proj);
    }

    // 6. Post-LN + 2x2 Spatial Patch Merger (already ordered in 2x2 blocks, so d_norm [N_patches, 1152] == [N_merged, 4608]!)
    kernels::launch_vision_layernorm(d_x, post_ln_w_, post_ln_b_, d_norm, N_patches, kEmbedDim, ln_eps_, ps);
    kernels::launch_gemm(TensorType::UKA_Q8, mm0_w_, d_norm, d_mm, N_merged, kMergeDim, kMergeDim, ps);
    kernels::launch_vision_gelu_bias(d_mm, mm0_b_, d_mm, N_merged, kMergeDim, kMergeDim, ps);
    kernels::launch_gemm(TensorType::UKA_Q8, mm2_w_, d_mm, d_out, N_merged, kProjDim, kMergeDim, ps);
    kernels::launch_vision_bias_add(d_out, mm2_b_, nullptr, N_merged, kProjDim, ps);

    auto copy = hipMemcpyAsync(output, d_out, size_t(N_merged) * kProjDim * sizeof(float),
                               hipMemcpyDeviceToHost, ps);
    auto sync = hipStreamSynchronize(ps);
    free_tmp();
    if (copy != hipSuccess || sync != hipSuccess) {
        err = hipGetErrorString(copy != hipSuccess ? copy : sync);
        return false;
    }
    return true;
}

} // namespace uka
