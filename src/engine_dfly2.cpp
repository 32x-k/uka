#include "engine_backend.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_draft.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"

#include <sys/mman.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

bool UkaEngine::speculative_step_dfly2(int32_t cur_tok, std::vector<int32_t>& out_tokens,
                                       int& out_n_draft, int& out_n_acc, std::string& err) {
    const Dfly2Config& dc = dfly2_ckpt_.cfg;
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int pos0  = cur_pos_;
    const int H     = geometry.hidden();
    const int n_kv  = int(cfg.head_count_kv);
    const int hd    = geometry.attention_head_dim();
    const int avail = max_seq_ - cur_pos_;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();

    const bool prof = prof_enabled();
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now_ms() : 0.0;

    // ---- 1. Stage paired-layer context on host -----------------------------
    // Committed positions are 0..pos0-1 (cur_tok at pos0 is still pending, so
    // its cache row is excluded by both the anchor cap and kv_len).
    const int kv_len = pos0;
    const int64_t slab = int64_t(kv_len) * hd;
    Dfly2QsaKvView kv[kDfly2Pairs];
    Dfly2SparseIndex idx[kDfly2Pairs];
    std::vector<int32_t> dense_tiles[kDfly2Pairs];
    // Host staging is only for the CPU reference path — the GPU path reads the
    // FP16 caches zero-copy; INT8 caches use the export dequantization path.
    if (kv_len > 0 && (!dfly2_gpu_ready_ || kv_int8_)) {
        dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * size_t(slab));
        if (kv_int8_) {
            dfly2_h_kv_q8_.resize(size_t(slab));
            dfly2_h_kv_sc_.resize(size_t(slab) / 32);
        }
        if (!dfly2_fetch_kv(0, kv_len, dfly2_h_kv_.data(), err)) return false;
        if (dfly2_gpu_ready_ && !dfly2_gpu_stage_kv(dfly2_gpu_, dfly2_h_kv_.data(), dfly2_h_kv_.size(), err)) return false;
        for (int i = 0; i < kDfly2Pairs; ++i) {
            kv[i].k = dfly2_h_kv_.data() + (size_t(i) * 2 + 0) * n_kv * size_t(slab);
            kv[i].v = dfly2_h_kv_.data() + (size_t(i) * 2 + 1) * n_kv * size_t(slab);
            kv[i].n_kv = n_kv;
            kv[i].hd = hd;
            kv[i].head_stride = slab;
            kv[i].seq_stride = hd;
            kv[i].len = kv_len;
        }
    }
    for (int i = 0; i < kDfly2Pairs; ++i) {
        idx[i].tile_size = dc.tile_size;
        idx[i].anchor_pos = pos0;
        idx[i].local_tiles = dc.local_tiles;   // forced local window union
        if (dfly2_dec_tile_cnt_[i] > 0) {
            // Index Share: the selection the target indexer made for the
            // anchor (captured during the decode that produced it and
            // retained across the verify pass — batched verify runs dense
            // QSA and computes no selection; design doc §2.4).
            idx[i].tile_ids = dfly2_dec_tiles_[i];
            idx[i].n_tiles = dfly2_dec_tile_cnt_[i];
        } else if (kv_len > 0) {
            // No indexer capture (short context / first step): dense context,
            // matching the target's own dense attention below indexer_top_k.
            const int nt = (kv_len + dc.tile_size - 1) / dc.tile_size;
            dense_tiles[i].resize(size_t(nt));
            for (int t = 0; t < nt; ++t) dense_tiles[i][size_t(t)] = t;
            idx[i].tile_ids = dense_tiles[i].data();
            idx[i].n_tiles = nt;
        }
    }

    // anchor_hidden = the target's final hidden (lm_head input) of the last
    // committed token — retained from vb_mixed_[n_acc] after each verify
    // accept, or d_mixed_ after a plain decode (same tensor the teacher
    // export serializes as rec.final_hidden). pos0 == 0: no previous token.
    // taps = the 5-tap stream-mean capture of the same token (retained from
    // v_dflash_cap_ after verify accepts, or the decode-time d_dflash_cap_).
    const float* anchor_hid_dev =
        (dc.has_mtp_fusion && pos0 > 0)
            ? (dfly2_anchor_valid_ ? dfly2_d_anchor_hid_ : d_mixed_) : nullptr;
    const float* taps_dev =
        (dc.has_tap_fusion && pos0 > 0)
            ? (dfly2_anchor_valid_ ? dfly2_d_anchor_taps_ : d_dflash_cap_) : nullptr;
    // The host path needs CPU copies; the GPU path consumes the device
    // pointers directly.
    const float* anchor_hidden = nullptr;
    const float* taps_host = nullptr;
    if (!dfly2_gpu_ready_) {
        if (anchor_hid_dev) {
            dfly2_h_mixed_.resize(size_t(H));
            if (hipMemcpy(dfly2_h_mixed_.data(), anchor_hid_dev,
                          size_t(H) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                err = "DFly2 anchor-hidden D2H failed";
                return false;
            }
            anchor_hidden = dfly2_h_mixed_.data();
        }
        if (taps_dev) {
            dfly2_h_anchor_taps_.resize(size_t(5) * H);
            if (hipMemcpy(dfly2_h_anchor_taps_.data(), taps_dev,
                          size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                err = "DFly2 anchor-taps D2H failed";
                return false;
            }
            taps_host = dfly2_h_anchor_taps_.data();
        }
    }

    // ---- 2. Draft forward (GPU path when staged, else host reference) ------
    Dfly2DraftOutput dout;
    if (dfly2_gpu_ready_) {
        // Expand the sparse+local ctx position list per paired layer on host
        // (cheap: <= ~4K ints) and upload; KV views are zero-copy.
        Dfly2GpuPairCtx gctx[kDfly2Pairs];
        std::vector<int32_t> hpos[kDfly2Pairs];
        for (int i = 0; i < kDfly2Pairs; ++i) {
            const int l = kDfly2PairedLayers[i];
            Dfly2SparseIndex sel = idx[i];
            sel.anchor_pos = std::min(sel.anchor_pos, pos0);
            hpos[i].resize(size_t(dfly2_gpu_.pos_cap_));
            int np = 0;
            if (kv_len > 0)
                np = dfly2_expand_sparse_positions(sel, kv_len, hpos[i].data(), dfly2_gpu_.pos_cap_);
            if (np < 0) {
                // Dense fallback on a huge ctx can overflow pos_cap_ — degrade
                // to the forced local window (the indexer-captured path, which
                // is the norm, always fits).
                sel.tile_ids = nullptr;
                sel.n_tiles = 0;
                np = dfly2_expand_sparse_positions(sel, kv_len, hpos[i].data(), dfly2_gpu_.pos_cap_);
                if (np < 0) { err = "DFly2 ctx position overflow"; return false; }
            }
            if (np > 0 &&
                hipMemcpy(dfly2_gpu_.d_pos_[i], hpos[i].data(), size_t(np) * sizeof(int32_t),
                          hipMemcpyHostToDevice) != hipSuccess) {
                err = "DFly2 ctx-pos H2D failed";
                return false;
            }
            gctx[i].k = kv_int8_ ? (kv_len ? dfly2_gpu_.staged_kv + (size_t(i) * 2) * n_kv * slab : nullptr) : k_cache_[l];
            gctx[i].v = kv_int8_ ? (kv_len ? dfly2_gpu_.staged_kv + (size_t(i) * 2 + 1) * n_kv * slab : nullptr) : v_cache_[l];
            gctx[i].head_stride = int64_t(kv_int8_ ? kv_len : max_seq_) * hd;
            gctx[i].seq_stride  = hd;
            gctx[i].len = kv_len;
            gctx[i].pos = dfly2_gpu_.d_pos_[i];
            gctx[i].n_pos = np;
        }
        dout.n_slots = dc.block_size - 1;
        dout.top1_prob.resize(size_t(dout.n_slots));
        if (!dfly2_gpu_forward(dfly2_gpu_, dc, gctx, kDfly2Pairs,
                               cur_tok, pos0, anchor_hid_dev, taps_dev,
                               dout.tokens, dout.top1_prob, err, ps)) return false;
    } else {
        Dfly2DraftContext dctx{};
        dctx.kv = kv;
        dctx.index = idx;
        dctx.n_pairs = kDfly2Pairs;
        Dfly2DraftInput din{};
        din.anchor_token = cur_tok;
        din.anchor_pos = pos0;
        din.anchor_hidden = anchor_hidden;
        din.taps = taps_host;
        if (!dfly2_draft_forward(dfly2_ckpt_, dctx, din, dout, err)) return false;
    }

    const int K = std::min(dout.n_slots, avail - 1);
    if (K <= 0) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    }
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(size_t(K) + 1);
    verify_toks.push_back(cur_tok);
    for (int d = 0; d < K; ++d) verify_toks.push_back(dout.tokens[size_t(d)]);
    double t1 = prof ? now_ms() : 0.0;

    // ---- 3. Verify K + 1 rows on the target (unchanged pipeline) ------------
    const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
    std::vector<int32_t> preds;
    if (!verify_tokens_batch(verify_toks, preds, err)) return false;
    double t2 = prof ? now_ms() : 0.0;

    int n_acc = 0;
    const int vrows = static_cast<int>(preds.size());
    if (use_host_sampling() && !last_verify_fused_) {
        const int V = static_cast<int>(tok_.vocab_size());
        int32_t bonus_tok = 0;
        bool rejected = false;
        for (int p = 0; p < K && p + 1 < vrows; ++p) {
            bool acc_p = false;
            int32_t tok_p = 0;
            // Deterministic proposal (host argmax): q = point mass.
            sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[size_t(p) + 1],
                               nullptr, nullptr, 0, acc_p, tok_p, ps);
            if (acc_p) {
                out_tokens.push_back(verify_toks[size_t(p) + 1]);
                ++n_acc;
            } else {
                bonus_tok = tok_p;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
        }
        out_tokens.push_back(bonus_tok);
    } else {
        while (n_acc < K && n_acc + 1 < vrows && preds[size_t(n_acc)] == verify_toks[size_t(n_acc) + 1]) {
            out_tokens.push_back(verify_toks[size_t(n_acc) + 1]);
            ++n_acc;
        }
        out_tokens.push_back(preds[size_t(n_acc)]);
    }
    if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
    const int n_keep = n_acc + 1;
    const size_t hist_base = cached_tokens_.size();
    cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
    hist_note_appended(hist_base, n_keep);
    if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);
    note_ngram_tokens(verify_toks.data(), n_keep);

    // ---- 4. Rollback / parity commit -----------------------------------------
    if (n_keep < static_cast<int>(verify_toks.size())) {
        if (!rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps, err)) return false;
    } else if (parity_pool_) {
        gdn_parity_ ^= 1;
    }
    if (prof) {
        hipStreamSynchronize(ps);
        double t3 = now_ms();
        static int dfly2_step_cnt = 0;
        if (++dfly2_step_cnt <= 8) {
            std::fprintf(stderr, "\n[uka-dfly2-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f\n",
                         dfly2_step_cnt, n_acc, K, t3 - t0, t1 - t0, t2 - t1, t3 - t2);
            std::fflush(stderr);
        }
    }
    // Retain the accepted anchor row's final hidden + tap capture on device —
    // they are the NEXT draft block's anchor_hidden/taps inputs (design doc
    // §2.1 slot0). vb_mixed_[n_acc] is the lm_head input of the last accepted
    // token; v_dflash_cap_[n_acc] its 5-tap stream-mean (captured by the
    // broadened gate above when the checkpoint has tap fusion).
    if (vb_mixed_ && dfly2_d_anchor_hid_) {
        hipMemcpyAsync(dfly2_d_anchor_hid_, vb_mixed_ + size_t(n_acc) * H,
                       size_t(H) * sizeof(float), hipMemcpyDeviceToDevice, ps);
        if (dc.has_tap_fusion && dfly2_d_anchor_taps_ && v_dflash_cap_) {
            hipMemcpyAsync(dfly2_d_anchor_taps_, v_dflash_cap_ + size_t(n_acc) * size_t(spec_tap_width(H)),
                           size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }
        dfly2_anchor_valid_ = true;
    }
    out_n_draft = K;
    out_n_acc = n_acc;
    return true;
}

// ============================================================================
// DFly2 Teacher Export (--export-dfly2)
// ============================================================================

// shared_head.safetensors provenance tag for a GGUF weight type (values are
// identical between a Q8_0 source and its UKA_Q8 device repack, so both map
// to "gguf_q8").
static std::string dfly2_gguf_head_source(TensorType t) {
    switch (t) {
        case TensorType::Q8_0:
        case TensorType::UKA_Q8: return "gguf_q8";
        case TensorType::F32:    return "gguf_f32";
        case TensorType::F16:    return "gguf_f16";
        case TensorType::BF16:   return "gguf_bf16";
        case TensorType::Q4_K:   return "gguf_q4_k";
        case TensorType::Q5_1:   return "gguf_q5_1";
        case TensorType::Q5_K:   return "gguf_q5_k";
        default: {
            std::string s = "gguf_";
            for (const char* p = quant_spec(t).name; *p; ++p)
                s += char(std::tolower(*p));
            return s;
        }
    }
}

bool UkaEngine::dfly2_export_shared_head(const std::string& dir, Dfly2ExportConfig& wc,
                                         std::string& err) {
    auto& sh = wc.shared_head;
    sh.vocab_size = wc.vocab_size;
    sh.hidden_size = wc.hidden_size;
    const size_t elems = size_t(sh.vocab_size) * size_t(sh.hidden_size);
    std::vector<uint16_t> embed(elems), head;
    if (exl3_) {
        // EXL3: embed_tokens is a dense BF16 checkpoint tensor (uploaded
        // bit-exact); lm_head is the quantized "lm_head" matrix whose host
        // dequantize is the engine's own exl3_dequantize reference.
        sh.embed_source = sh.head_source = "exl3";
        const void* data = nullptr;
        bool bf16 = false;
        if (!exl3_->dense("model.language_model.embed_tokens.weight",
                          {size_t(sh.vocab_size), size_t(sh.hidden_size)}, data, bf16, err)) {
            return false;
        }
        std::memcpy(embed.data(), data, elems * 2);
        sh.embed_dtype = bf16 ? "BF16" : "F16";
        Exl3Matrix m{};
        std::string head_err;
        if (exl3_->matrix("lm_head", m, head_err)) {
            const auto dense = exl3_dequantize(m);
            if (dense.size() != elems) {
                err = "DFly2 head export: EXL3 lm_head dequantize size mismatch";
                return false;
            }
            head.resize(elems);
            for (size_t i = 0; i < elems; ++i) head[i] = dfly2_f32_to_f16(dense[i]);
            sh.head_dtype = "F16";
        } else {
            sh.lm_head_tied = true;
            sh.head_dtype = sh.embed_dtype;
        }
    } else {
        // GGUF: the mmap'd tensors are the exact payload uploaded to the GPU
        // (output.weight's UKA_Q8 repack preserves the Q8_0 int8/scale values).
        const GgufTensor* emb = model_.find("token_embd.weight");
        if (!emb || emb->ndims != 2 || int64_t(emb->dims[0]) != sh.hidden_size ||
            int64_t(emb->dims[1]) != sh.vocab_size) {
            err = "DFly2 head export: token_embd.weight missing or misshaped";
            return false;
        }
        sh.embed_source = dfly2_gguf_head_source(emb->type);
        const bool emb_bf16 = emb->type == TensorType::BF16;
        if (!dfly2_dequantize_to_u16(emb->type, emb->ptr, emb->dims[1], emb->dims[0],
                                     emb_bf16, embed.data(), err)) {
            return false;
        }
        sh.embed_dtype = emb_bf16 ? "BF16" : "F16";
        const GgufTensor* out = model_.find("output.weight");
        if (out) {
            if (out->ndims != 2 || int64_t(out->dims[0]) != sh.hidden_size ||
                int64_t(out->dims[1]) != sh.vocab_size) {
                err = "DFly2 head export: output.weight misshaped";
                return false;
            }
            sh.head_source = dfly2_gguf_head_source(out->type);
            const bool head_bf16 = out->type == TensorType::BF16;
            head.resize(elems);
            if (!dfly2_dequantize_to_u16(out->type, out->ptr, out->dims[1], out->dims[0],
                                         head_bf16, head.data(), err)) {
                return false;
            }
            sh.head_dtype = head_bf16 ? "BF16" : "F16";
        } else {
            sh.lm_head_tied = true;
            sh.head_dtype = sh.embed_dtype;
            sh.head_source = sh.embed_source;
        }
    }
    const Dfly2HeadTensor tensors[2] = {
        {"embed_tokens.weight", embed.data(), sh.embed_dtype.c_str()},
        {"lm_head.weight", sh.lm_head_tied ? embed.data() : head.data(), sh.head_dtype.c_str()},
    };
    if (!dfly2_write_shared_head(dir, tensors, 2, sh, err)) return false;
    std::fprintf(stderr, "[uka] DFly2 shared head -> %s/shared_head.safetensors (%s, lm_head %s)\n",
                 dir.c_str(), sh.head_source.c_str(), sh.lm_head_tied ? "tied" : "untied");
    return true;
}

bool UkaEngine::load_dfly2(const std::string& dir, std::string& err) {
    if (dfly2_ckpt_.loaded) { err = "DFly2 drafter already loaded"; return false; }
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    Dfly2Config want{};
    want.n_layers       = 3;                           // 3-layer student
    want.hidden_size    = geometry.hidden();
    want.n_q_heads      = int(cfg.head_count);
    want.n_kv_heads     = int(cfg.head_count_kv);
    want.head_dim       = geometry.attention_head_dim();
    want.rope_dim       = int(cfg.rope_dim);
    want.rope_theta     = cfg.rope_freq_base;
    want.rms_eps        = cfg.rms_eps;
    want.vocab_size     = int(tok_.vocab_size());
    want.n_paired_layers = kDfly2Pairs;
    for (int i = 0; i < kDfly2Pairs; ++i) want.paired_layers[i] = kDfly2PairedLayers[i];
    want.topk_tiles     = int(cfg.indexer_top_k) / 32;
    if (!Dfly2Loader::load(dir, dfly2_ckpt_, err, want)) return false;
    dfly2_ckpt_.cfg.target_rope = cfg.rope_params();
    // The pairing contract: every paired layer must be a QSA layer of this
    // target (the student's context KV + sparse index live in their caches).
    const int n_layers = int(layers_.size());
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        if (l >= n_layers || !layers_[l].is_qsa) {
            dfly2_ckpt_.reset();
            err = "DFly2: paired layer " + std::to_string(l) + " is not a QSA layer";
            return false;
        }
    }
    const Dfly2Config& dc = dfly2_ckpt_.cfg;
    // The draft block proposes block_size - 1 tokens; verify runs B rows.
    if (!init_verify_scratch(std::min(dc.block_size, kMaxVerifyT), err)) return false;
    // Draft-input retention: device buffers holding the last committed
    // token's final hidden + tap capture (filled by each verify accept).
    if (!dfly2_d_anchor_hid_ &&
        !alloc_vram(dfly2_d_anchor_hid_, size_t(dc.hidden_size), vram_allocs_, err)) return false;
    if (dc.has_tap_fusion) {
        if (!dfly2_d_anchor_taps_ &&
            !alloc_vram(dfly2_d_anchor_taps_, size_t(5) * dc.hidden_size, vram_allocs_, err)) return false;
        if (!d_dflash_cap_ &&
            !alloc_vram(d_dflash_cap_, size_t(5) * dc.hidden_size, vram_allocs_, err)) return false;
    }
    // Optional GPU student forward (UKA_DFLY2_GPU=1). INT8 KV is staged as FP16.
    if (std::getenv("UKA_DFLY2_GPU") != nullptr) {
        if (!dfly2_gpu_stage(dfly2_ckpt_, dfly2_gpu_, err)) return false;
        dfly2_gpu_ready_ = true;
    }
    std::fprintf(stderr,
                 "[uka] DFly2 drafter: %d layers H=%d Q=%d/KV=%d hd=%d %s head"
                 " (paired QSA {%d,%d,%d}, sparse %d+%d+%d tiles)\n",
                 dc.n_layers, dc.hidden_size, dc.n_q_heads, dc.n_kv_heads,
                 dc.head_dim, dc.tie_embeddings ? "tied" : "untied",
                 kDfly2PairedLayers[0], kDfly2PairedLayers[1], kDfly2PairedLayers[2],
                 dc.sink_tiles, dc.topk_tiles, dc.local_tiles);
    return true;
}

bool UkaEngine::enable_dfly2_export(const std::string& dir, std::string& err) {
    if (dfly2_exporter_) { err = "DFly2 export already enabled"; return false; }
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int n_layers = int(layers_.size());
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        if (l >= n_layers || !layers_[l].is_qsa) {
            err = "DFly2 export requires paired QSA layer " + std::to_string(l);
            return false;
        }
    }
    Dfly2ExportConfig wc{};
    wc.hidden_size = geometry.hidden();
    wc.n_paired_layers = kDfly2Pairs;
    for (int i = 0; i < 8; ++i) wc.paired_layers[i] = (i < kDfly2Pairs) ? kDfly2PairedLayers[i] : -1;
    wc.kv_heads = int(cfg.head_count_kv);
    wc.head_dim = geometry.attention_head_dim();
    wc.topk = 64;
    wc.tile_size = 32;
    wc.sink_tiles = 8;
    wc.topk_tiles = int(cfg.indexer_top_k) / 32;
    wc.local_tiles = 32;
    wc.vocab_size = int(tok_.vocab_size());
    wc.kv_int8_source = kv_int8_;
    if (!dfly2_export_shared_head(dir, wc, err)) return false;
    auto w = std::make_unique<Dfly2ShardWriter>();
    if (!w->open(dir, wc, err)) return false;
    dfly2_exporter_ = std::move(w);
    std::fprintf(stderr, "[uka] DFly2 teacher export -> %s (paired QSA {15,31,47})\n", dir.c_str());
    return true;
}

bool UkaEngine::dfly2_stage_prefill_tiles(int slot, int row0, const int32_t* dev_ids,
                                          const int32_t* dev_cnt, int ngroups,
                                          hipStream_t ps, std::string& err) {
    Dfly2TileSeg seg;
    seg.row0 = row0;
    seg.cnt.resize(size_t(ngroups));
    seg.ids.resize(size_t(ngroups) * kernels::kMaxSparseTiles);
    hipMemcpyAsync(seg.cnt.data(), dev_cnt, seg.cnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, ps);
    hipMemcpyAsync(seg.ids.data(), dev_ids, seg.ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, ps);
    // The device buffers are reused by the next QSA layer / micro-batch, so
    // the D2H must complete before those launches run.
    if (hipStreamSynchronize(ps) != hipSuccess) {
        err = "DFly2 tile staging sync failed";
        return false;
    }
    dfly2_tile_segs_[slot].push_back(std::move(seg));
    return true;
}

bool UkaEngine::dfly2_fetch_kv(int p0, int rows, uint16_t* dst, std::string& err) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int n_kv = int(cfg.head_count_kv);
    const int hd   = geometry.attention_head_dim();
    const int nsc  = hd / 32;
    const size_t slab = size_t(rows) * hd;
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        for (int kv = 0; kv < 2; ++kv) {
            for (int h = 0; h < n_kv; ++h) {
                uint16_t* out = dst + ((size_t(i) * 2 + kv) * n_kv + h) * slab;
                if (!kv_int8_) {
                    const auto& cache = kv ? v_cache_ : k_cache_;
                    const __half* src = cache[size_t(l)] + (size_t(h) * max_seq_ + p0) * hd;
                    if (hipMemcpy(out, src, slab * sizeof(__half), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 KV D2H failed";
                        return false;
                    }
                } else {
                    const int8_t* q8 = (kv ? v_cache_q8_ : k_cache_q8_)[size_t(l)] + (size_t(h) * max_seq_ + p0) * hd;
                    const __half* sc = (kv ? v_scale_q8_ : k_scale_q8_)[size_t(l)] + (size_t(h) * max_seq_ + p0) * nsc;
                    if (hipMemcpy(dfly2_h_kv_q8_.data(), q8, slab, hipMemcpyDeviceToHost) != hipSuccess ||
                        hipMemcpy(dfly2_h_kv_sc_.data(), sc, slab / 32 * sizeof(__half), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 KV-int8 D2H failed";
                        return false;
                    }
                    for (size_t e = 0; e < slab; ++e) {
                        out[e] = dfly2_f32_to_f16(float(dfly2_h_kv_q8_[e]) *
                                                  dfly2_f16_to_f32(uint16_t(dfly2_h_kv_sc_[e / 32])));
                    }
                }
            }
        }
    }
    return true;
}

bool UkaEngine::dfly2_export_range(int pos0, const int32_t* toks, int T, float* b_R,
                                   hipStream_t ps, std::string& err) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H      = geometry.hidden();
    const int hc     = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr  = geometry.hc_rank();
    const int n_kv   = int(cfg.head_count_kv);
    const int hd     = geometry.attention_head_dim();
    const int V      = int(tok_.vocab_size());
    const float eps  = cfg.rms_eps;
    const int topk   = dfly2_exporter_->config().topk;
    PfScratch& S = pf_scr_;

    if (!dfly2_logit_slab_ &&
        !alloc_vram(dfly2_logit_slab_, size_t(kDfly2SlabT) * V, vram_allocs_, err)) {
        return false;
    }
    dfly2_h_mixed_.resize(size_t(kDfly2SlabT) * H);
    dfly2_h_logits_.resize(size_t(kDfly2SlabT) * V);
    dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * kDfly2SlabT * hd);
    if (kv_int8_) {
        dfly2_h_kv_q8_.resize(size_t(kDfly2SlabT) * hd);
        dfly2_h_kv_sc_.resize(size_t(kDfly2SlabT) * hd / 32);
    }
    dfly2_rec_hidden_.resize(size_t(H));
    dfly2_rec_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    dfly2_rec_sparse_.resize(size_t(kDfly2Pairs) * (kernels::kMaxSparseTiles + 1));
    dfly2_rec_topk_.resize(size_t(topk));
    dfly2_rec_tlg_.resize(size_t(topk));
    std::vector<float> topk_vals((size_t(topk)));

    // Batched projection: EXL3 matrices go per-row through the fp16 GEMV
    // (K is bounded by the hc_dim scratch slab); everything else uses the
    // tile8 WMMA GEMM which internally degrades to per-row GEMV for other
    // weight types.
    auto mm = [&](const DeviceTensor& w, const float* X, float* Y, int Tm, int N, int K) -> bool {
        if (exl3_ && w.matrix.valid()) {
            if (!dfly2_f16_a_) {
                if (!alloc_vram(dfly2_f16_a_, size_t(hc_dim), vram_allocs_, err) ||
                    !alloc_vram(dfly2_f16_b_, size_t(hc_dim), vram_allocs_, err)) return false;
            }
            if (K > hc_dim) { err = "DFly2 EXL3 export: K exceeds scratch"; return false; }
            for (int r = 0; r < Tm; ++r) {
                kernels::launch_f32_to_fp16(X + size_t(r) * K, dfly2_f16_a_, K, ps);
                if (launch_exl3_gemv_f16(w.matrix, reinterpret_cast<const _Float16*>(dfly2_f16_a_),
                                         Y + size_t(r) * N,
                                         reinterpret_cast<_Float16*>(dfly2_f16_b_), 1, ps) != hipSuccess) {
                    err = "DFly2 EXL3 GEMV failed";
                    return false;
                }
            }
        } else {
            project_dense_rows(w, X, Y, Tm, N, K, ps);
        }
        return true;
    };

    for (int t0 = 0; t0 < T; t0 += kDfly2SlabT) {
        const int ts = std::min(kDfly2SlabT, T - t0);
        float* x_R = b_R + size_t(t0) * hc_dim;
        // Output HC collapse over the final-layer streams -> mixed [ts, H].
        kernels::launch_rms_norm_grouped(x_R, static_cast<const float*>(w_out_hc_norm_.ptr), S.xn, H, ts * hc, hc, eps, ps);
        if (!mm(w_out_hc_down_, S.xn, S.lo, ts, hc_lr, hc_dim)) return false;
        kernels::launch_gr_down_silu_batch(S.lo, ts, hc_lr, hc, ps);
        if (!mm(w_out_hc_up_, S.lo, S.gate_hc, ts, hc_dim, hc_lr)) return false;
        kernels::launch_gr_pre_gated_batch(S.xn, S.gate_hc, S.mixed, ts, H, hc, ps);
        // Teacher logits [ts, V] on the lazy slab.
        if (!mm(w_output_, S.mixed, dfly2_logit_slab_, ts, V, H)) return false;
        if (hipMemcpy(dfly2_h_mixed_.data(), S.mixed, size_t(ts) * H * 4, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(dfly2_h_logits_.data(), dfly2_logit_slab_, size_t(ts) * V * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            err = "DFly2 D2H failed"; return false;
        }
        if (!dfly2_fetch_kv(pos0 + t0, ts, dfly2_h_kv_.data(), err)) return false;

        for (int r = 0; r < ts; ++r) {
            const int t = t0 + r;
            const float* hid = dfly2_h_mixed_.data() + size_t(r) * H;
            for (int j = 0; j < H; ++j) dfly2_rec_hidden_[j] = dfly2_f32_to_f16(hid[j]);
            const float* lg = dfly2_h_logits_.data() + size_t(r) * V;
            float residual = 0.0f;
            dfly2_topk_residual(lg, V, topk, dfly2_rec_topk_.data(), topk_vals.data(), &residual);
            for (int j = 0; j < topk; ++j) dfly2_rec_tlg_[j] = dfly2_f32_to_f16(topk_vals[j]);
            // KV gather: staging is [pair][kv][head][row][hd] -> record [pair][kv][head][hd]
            for (int i = 0; i < kDfly2Pairs; ++i)
                for (int kv = 0; kv < 2; ++kv)
                    for (int h = 0; h < n_kv; ++h)
                        std::memcpy(dfly2_rec_kv_.data() + ((size_t(i) * 2 + kv) * n_kv + h) * hd,
                                    dfly2_h_kv_.data() + (((size_t(i) * 2 + kv) * n_kv + h) * ts + r) * hd,
                                    size_t(hd) * 2);
            // Sparse tiles: locate the query group covering row t in each paired layer.
            const int32_t* lists[kDfly2Pairs] = {};
            int cnts[kDfly2Pairs] = {};
            for (int i = 0; i < kDfly2Pairs; ++i) {
                for (const auto& seg : dfly2_tile_segs_[i]) {
                    const int ng = int(seg.cnt.size());
                    if (t < seg.row0 || t >= seg.row0 + ng * 16) continue;
                    const int gi = (t - seg.row0) / 16;
                    cnts[i] = seg.cnt[size_t(gi)];
                    lists[i] = seg.ids.data() + size_t(gi) * kernels::kMaxSparseTiles;
                    break;
                }
            }
            const int sp_n = dfly2_encode_sparse(dfly2_rec_sparse_.data(), kDfly2Pairs, lists, cnts);

            Dfly2Record rec{};
            rec.token_id = toks[t];
            rec.position_id = pos0 + t;
            rec.anchor_flag = 1;
            rec.final_hidden = dfly2_rec_hidden_.data();
            rec.kv_pairs = dfly2_rec_kv_.data();
            rec.sparse_i32 = dfly2_rec_sparse_.data();
            rec.sparse_n = sp_n;
            rec.topk_ids = dfly2_rec_topk_.data();
            rec.topk_logits = dfly2_rec_tlg_.data();
            rec.residual_mass = residual;
            if (!dfly2_exporter_->append_record(rec, err)) return false;
        }
    }
    return true;
}

bool UkaEngine::dfly2_export_decoded_token(int32_t token_id, int pos, hipStream_t ps, std::string& err) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H    = geometry.hidden();
    const int n_kv = int(cfg.head_count_kv);
    const int hd   = geometry.attention_head_dim();
    const int V    = int(tok_.vocab_size());
    const int topk = dfly2_exporter_->config().topk;

    dfly2_h_mixed_.resize(size_t(H));
    dfly2_h_logits_.resize(size_t(V));
    dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    if (kv_int8_) {
        dfly2_h_kv_q8_.resize(size_t(hd));
        dfly2_h_kv_sc_.resize(size_t(hd) / 32);
    }
    dfly2_rec_hidden_.resize(size_t(H));
    dfly2_rec_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    dfly2_rec_sparse_.resize(size_t(kDfly2Pairs) * (kernels::kMaxSparseTiles + 1));
    dfly2_rec_topk_.resize(size_t(topk));
    dfly2_rec_tlg_.resize(size_t(topk));

    if (hipMemcpy(dfly2_h_mixed_.data(), d_mixed_, size_t(H) * 4, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(dfly2_h_logits_.data(), d_logits_, size_t(V) * 4, hipMemcpyDeviceToHost) != hipSuccess) {
        err = "DFly2 decode D2H failed";
        return false;
    }
    if (!dfly2_fetch_kv(pos, 1, dfly2_h_kv_.data(), err)) return false;
    for (int j = 0; j < H; ++j) dfly2_rec_hidden_[j] = dfly2_f32_to_f16(dfly2_h_mixed_[j]);
    std::vector<float> topk_vals((size_t(topk)));
    float residual = 0.0f;
    dfly2_topk_residual(dfly2_h_logits_.data(), V, topk, dfly2_rec_topk_.data(), topk_vals.data(), &residual);
    for (int j = 0; j < topk; ++j) dfly2_rec_tlg_[j] = dfly2_f32_to_f16(topk_vals[j]);
    // rows == 1: staging layout [pair][kv][head][hd] already matches the record.
    std::memcpy(dfly2_rec_kv_.data(), dfly2_h_kv_.data(), dfly2_rec_kv_.size() * sizeof(uint16_t));
    const int32_t* lists[kDfly2Pairs] = {};
    int cnts[kDfly2Pairs] = {};
    for (int i = 0; i < kDfly2Pairs; ++i) {
        cnts[i] = dfly2_dec_tile_cnt_[i];
        lists[i] = dfly2_dec_tiles_[i];
    }
    const int sp_n = dfly2_encode_sparse(dfly2_rec_sparse_.data(), kDfly2Pairs, lists, cnts);

    Dfly2Record rec{};
    rec.token_id = token_id;
    rec.position_id = pos;
    rec.anchor_flag = 1;
    rec.final_hidden = dfly2_rec_hidden_.data();
    rec.kv_pairs = dfly2_rec_kv_.data();
    rec.sparse_i32 = dfly2_rec_sparse_.data();
    rec.sparse_n = sp_n;
    rec.topk_ids = dfly2_rec_topk_.data();
    rec.topk_logits = dfly2_rec_tlg_.data();
    rec.residual_mass = residual;
    return dfly2_exporter_->append_record(rec, err);
}

} // namespace uka
