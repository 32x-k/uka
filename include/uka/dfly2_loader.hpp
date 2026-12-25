#pragma once
// DFly2 Native Inference Loader — P5 host-side half.
//
// Loads a *trained* DFly2 student drafter checkpoint (the model produced by the
// distillation pipeline specified in docs/DFLY2_DISTILL_DESIGN.md) and exposes
// it as an mmap'd fp16/bf16 tensor map plus a validated Dfly2Config. Pure host
// C++ — deliberately free of HIP types so the loader and its unit test compile
// without a GPU toolchain.
//
// Checkpoint directory layout:
//   <dir>/model.safetensors        # 3 student layers + final norm + optional
//                                  #   tap-fusion / MTP-fusion / hidden-correction
//                                  #   / candidate-selector / confidence-head weights
//   <dir>/shared_head.safetensors  # optional: token_embd.weight / lm_head.weight
//                                  #   shared with (and frozen from) the target.
//                                  #   When the main file lacks them they are
//                                  #   resolved here; a missing lm_head means the
//                                  #   embedding and head are tied.
//
// Dfly2Config mirrors the design doc's block-parallel draft + QSA12 Index/KV
// Share parameters ({15,31,47} paired QSA layers, 24Q/2KV hd256 gated
// attention, 32-token sparse tiles, anchor + 5 mask block rows). The GPU
// inference path (dfly2_qsa_ops.hip) lands in a later phase; for now the
// engine only binds the validated checkpoint via UkaEngine::load_dfly2().
//
// Tensor inventory (per docs/DFLY2_DISTILL_DESIGN.md §2.3, DFlash2 naming):
//   layers.{i}.input_layernorm.weight            [H]
//   layers.{i}.post_attention_layernorm.weight   [H]
//   layers.{i}.self_attn.q_proj.weight           [n_q*2*hd, H]  (gated: Q∥gate)
//   layers.{i}.self_attn.{k,v}_proj.weight       [n_kv*hd, H]
//   layers.{i}.self_attn.o_proj.weight           [H, n_q*hd]
//   layers.{i}.self_attn.{q,k}_norm.weight       [hd]
//   layers.{i}.mlp.{gate,up}_proj.weight         [inter, H]
//   layers.{i}.mlp.down_proj.weight              [H, inter]
//   norm.weight                                  [H]
//   token_embd.weight                            [vocab, H]   (model or shared_head)
//   lm_head.weight | output.weight               [vocab, H]   (absent => tied)
// Optional groups (all-or-nothing):
//   fc.weight [H, 5H] + hidden_norm.weight [H]                       tap fusion
//   mtp_fusion.{eh_proj.weight [H,2H], e_norm/h_norm.weight [H]}     MTP slot0
//   hidden_correction.{gate,up}_proj.weight [H,2H],
//     hidden_correction.down_proj.weight [H,H],
//     hidden_correction.{h,e}_norm.weight [H]                        h-correction
//   candidate_selector.hidden_projection.weight [sel_rank, H],
//     candidate_selector.{predecessor,successor}_codebook [vocab, sel_rank]
//   confidence_head.weight                       [1, H]

#include "uka/rope.hpp"
#include <cstdint>
#include <optional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace uka {

enum class Dfly2DType : uint8_t { F16 = 0, BF16, F32, I32, OTHER };

const char* dfly2_dtype_name(Dfly2DType t);
size_t      dfly2_dtype_size(Dfly2DType t);   // bytes/element, 0 for OTHER

// One tensor entry: metadata + a pointer into the owning file's mmap.
struct Dfly2Tensor {
    std::string          name;
    Dfly2DType           dtype = Dfly2DType::OTHER;
    std::vector<int64_t> shape;
    const uint8_t*       data   = nullptr;
    size_t               nbytes = 0;

    int64_t numel() const;
    bool    shape_is(std::initializer_list<int64_t> dims) const;
    // Element `i` (row-major) as f32 for F16/BF16/F32; 0 otherwise.
    float   f32_at(int64_t i) const;
};

// A single memory-mapped safetensors file (8B header length + JSON + data).
class Dfly2Safetensors {
public:
    Dfly2Safetensors() = default;
    ~Dfly2Safetensors();
    Dfly2Safetensors(const Dfly2Safetensors&) = delete;
    Dfly2Safetensors& operator=(const Dfly2Safetensors&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();
    bool is_open() const { return map_ != nullptr; }

    const Dfly2Tensor* find(const std::string& name) const;
    const std::unordered_map<std::string, Dfly2Tensor>& tensors() const { return tensors_; }
    const std::string& path() const { return path_; }
    size_t file_size() const { return size_; }

private:
    const uint8_t* map_ = nullptr;
    size_t         size_ = 0;
    std::string    path_;
    std::unordered_map<std::string, Dfly2Tensor> tensors_;
};

// Validated drafter geometry + runtime parameters (docs/DFLY2_DISTILL_DESIGN.md
// §1-§2). Defaults match the Qwen3.8-Flash-Next QSA12 pairing. Fields <= 0 in
// an `expected` config mean "derive from the file" during validation.
struct Dfly2Config {
    int   n_layers       = 3;
    int   hidden_size    = 2560;
    int   inter_size     = 7680;
    int   n_q_heads      = 24;
    int   n_kv_heads     = 2;
    int   head_dim       = 256;
    bool  gated_attention = true;   // q_proj emits [n_q, 2*hd]: Q ∥ sigmoid gate
    int   rope_dim       = 64;      // NeoX partial rotary width (per design §1.2)
    float rope_theta     = 10000000.0f;
    // Set only when paired with a running target whose committed K is shared.
    std::optional<RopeParams> target_rope{};
    RopeParams rope_params() const { return target_rope.value_or(RopeParams{rope_theta}); }
    float rms_eps        = 1e-6f;

    // QSA12 pairing: student layer i reads the committed KV + indexer tile
    // selection of target QSA layer paired_layers[i] (KV Share / Index Share).
    static constexpr int kMaxPairedLayers = 8;
    int     n_paired_layers = 3;
    int32_t paired_layers[kMaxPairedLayers] = {15, 31, 47, -1, -1, -1, -1, -1};

    // Sparse-indexer tiling (target indexer parameters, Index Share).
    int tile_size        = 32;      // 1 tile = 32 tokens = 8 pooled keys
    int sink_tiles       = 8;
    int topk_tiles       = 64;      // indexer_top_k / tile_size
    int local_tiles      = 32;
    int max_sparse_tiles = 128;     // kMaxSparseTiles in prefill_kernels.hpp

    // Block-parallel draft block (§2.1: anchor + 5 mask rows, up to 16).
    int      block_size        = 6;
    int      max_block_rows    = 16;
    bool     causal_block_mask = true;  // P0 proto default; false = DFlash-style bidir
    uint32_t mask_token_id     = 248077;
    int      vocab_size        = 248320;
    int      selector_rank     = 256;

    // Resolved during load (feature presence in the checkpoint).
    bool tie_embeddings         = true;
    bool has_tap_fusion         = false;
    bool has_mtp_fusion         = false;
    bool has_hidden_correction  = false;
    bool has_candidate_selector = false;
    bool has_confidence_head    = false;

    int q_out_dim()   const { return n_q_heads * head_dim * (gated_attention ? 2 : 1); }
    int attn_in_dim() const { return n_q_heads * head_dim; }
    int kv_out_dim()  const { return n_kv_heads * head_dim; }
    int gqa_ratio()   const { return (n_kv_heads > 0) ? n_q_heads / n_kv_heads : 0; }
};

// Weight-tensor references for one student layer (all required).
struct Dfly2LayerRef {
    const Dfly2Tensor* input_norm     = nullptr;
    const Dfly2Tensor* post_attn_norm = nullptr;
    const Dfly2Tensor* q_proj         = nullptr;
    const Dfly2Tensor* k_proj         = nullptr;
    const Dfly2Tensor* v_proj         = nullptr;
    const Dfly2Tensor* o_proj         = nullptr;
    const Dfly2Tensor* q_norm         = nullptr;
    const Dfly2Tensor* k_norm         = nullptr;
    const Dfly2Tensor* gate_proj      = nullptr;
    const Dfly2Tensor* up_proj        = nullptr;
    const Dfly2Tensor* down_proj      = nullptr;
};

// A validated, resident-on-host checkpoint. `model` holds the student layers;
// `shared_head` is only open when the dir ships a separate shared-head file.
// token_embd/lm_head point into whichever file provided them; lm_head ==
// token_embd marks tied weights.
struct Dfly2Checkpoint {
    Dfly2Config      cfg;
    Dfly2Safetensors model;
    Dfly2Safetensors shared_head;

    std::vector<Dfly2LayerRef> layers;
    const Dfly2Tensor* final_norm   = nullptr;
    const Dfly2Tensor* fc           = nullptr;
    const Dfly2Tensor* hidden_norm  = nullptr;
    const Dfly2Tensor* eh_proj      = nullptr;
    const Dfly2Tensor* eh_e_norm    = nullptr;
    const Dfly2Tensor* eh_h_norm    = nullptr;
    const Dfly2Tensor* corr_gate    = nullptr;
    const Dfly2Tensor* corr_up      = nullptr;
    const Dfly2Tensor* corr_down    = nullptr;
    const Dfly2Tensor* corr_h_norm  = nullptr;
    const Dfly2Tensor* corr_e_norm  = nullptr;
    const Dfly2Tensor* sel_proj     = nullptr;
    const Dfly2Tensor* sel_pred_cb  = nullptr;
    const Dfly2Tensor* sel_succ_cb  = nullptr;
    const Dfly2Tensor* conf_head    = nullptr;
    const Dfly2Tensor* token_embd   = nullptr;  // [vocab, H]
    const Dfly2Tensor* lm_head      = nullptr;  // == token_embd when tied
    bool loaded = false;

    void reset();
};

class Dfly2Loader {
public:
    // `path`: checkpoint directory (uses <dir>/model.safetensors +
    // optional <dir>/shared_head.safetensors) or a direct .safetensors file.
    // `expected`: dims that must hold; a field <= 0 derives from the file
    // (n_layers <= 0 counts the layers.N.* prefixes present).
    static bool load(const std::string& path, Dfly2Checkpoint& out,
                     std::string& err,
                     const Dfly2Config& expected = Dfly2Config{});

    // Tensor inventory + shape/dtype validation against ckpt.cfg. Resolves all
    // the Dfly2Checkpoint refs and the tie/untied embedding-head binding.
    static bool validate(Dfly2Checkpoint& ckpt, std::string& err);
};

} // namespace uka
