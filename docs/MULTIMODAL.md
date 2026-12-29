# Native multimodal input

Link `uka_multimodal` for the C++23 CPU API. The example accepts a caller-owned
encoder, tokenizer output and an in-memory video. Supply the checkpoint's
special IDs, patch geometry, normalization and time scale in the adapter.

```cpp
#include "uka/multimodal.hpp"

uka::mm::Prompt make_prompt(uka::mm::Encoder& encoder, int hidden, int context,
                            std::span<const uint8_t> y4m,
                            uka::mm::Tokens before, uka::mm::Tokens after) {
    using namespace uka::mm;
    Part parts[] = {std::move(before), decode(y4m), std::move(after)};
    return prepare(parts, qwen(), encoder, hidden, {.fps = 2, .max_tokens = context});
}
```

`decode` accepts RGB8 P6 PPM and progressive 8-bit YUV4MPEG2 C420/C444
(limited-range BT.601). A separate decoder can supply packed RGB frames as
`Media`. The existing image entry points also use ffmpeg for compressed images.
The common resizer uses bilinear interpolation. It has no bitwise equivalence
guarantee with Python processors using Lanczos or bicubic filtering.

Sampling selects the first source frame at or after each requested time.
Zero fps retains source cadence. The last frame fills an incomplete temporal
patch. `max_frame_tokens` scales the grid before patch extraction. `max_frames`
and `max_tokens` reject overflow, including separators and timestamp tokens.
The caller must budget source bytes separately because decoding precedes sampling.

## Adapters and weights

* [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json)
  uses Pixtral image rows with break and end tokens. Video is rejected.
  The [Nano EXL3-INT8 CLI and server](../src/nano/README.md#image-input-with-exl3-int8)
  load the original BF16 vision tensors on CPU for each image-bearing prompt.
* [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)
  uses temporal-first raster patches. For video, pass a timestamp tokenizer
  without automatic BOS/EOS. The caller can select the published
  [processor budgets](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/processor_config.json).
* Qwen uses merge-block order, channel-first temporal patches and
  [three-axis positions](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py).
  The preset uses uka Flash image IDs and a continuous video span. Check
  token IDs and timestamp formatting for each tokenizer revision.

`CpuEncoder` in `uka/vision_cpu.hpp` accepts a loader for a dequantized
Pixtral or Glimmer tower. Its matrices use output-major FP32 rows. Configure
the attention window per layer, in patch units. It does not parse model
shards. `QwenEncoder` in `uka/vision.hpp` wraps the existing HIP mmproj
backend. Video requires both temporal slices. A mixed prompt acquires
weights once and releases them on success or failure. A text-only prompt
never calls the loader. The server uses on-demand image loading by default.

## Backend boundary

Physical offsets in `Prompt::ids` address the KV cache. `Prompt::positions`
includes text and markers. `inject_cpu` overlays a chunk of language embeddings
and returns its positions. Use `rotate_cpu` on Q and K with the model's frequency
and axis tables. `decode_position(0)` is the first generated token's position.

GGUF, EXL3 and MIX1 share the FP32 injection visitor. Their current HIP
language attention kernels still use scalar positions. The CPU position
reference does not enable three-axis attention in those kernels. The HTTP
server accepts supported inline images and rejects video with HTTP 400,
including streaming requests. Video is exposed through the C++ API.
