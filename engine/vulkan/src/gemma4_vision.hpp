// gemma4_vision.hpp - the Gemma 4 vision (mmproj) tower's loader and image preparation.
//
// This is milestone 1 of W8: the mmproj GGUF is validated (metadata, the 13 tensors of each of the 27 blocks, the
// globals, and every tensor's type and shape) and a picture is prepared exactly as llama.cpp's Gemma 4v path does
// (PAD_NONE, bicubic, planar CHW floats in [-1, 1]).  The encoder graph, its attention kernels and the text-side
// image embedding path are later milestones and are not implemented here.
//
// The reference version is fixed: llama.cpp, i.e. tanh-GELU (the activation geglu_mul.comp computes) and PAD_NONE
// (resize straight to the smart_resize target, with no aspect-preserving canvas).  Do not mix it with the
// quick-GELU/PAD_CEIL convention of terminal/tools/vision/own.
#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::vk {

struct VisionSpec {
    uint32_t n_embd = 1152;
    uint32_t n_ff = 4304;
    uint32_t n_layers = 27;
    uint32_t n_head = 16;
    uint32_t head_dim = 72;          // n_embd / n_head; the file may name it, and it must agree
    uint32_t patch = 16;
    uint32_t n_merge = 3;            // the non-overlapping 3x3 pool
    uint32_t projection_dim = 2816;  // the text model's embedding width
    float eps = 1e-6f;               // clip.vision.attention.layer_norm_epsilon
    float rope_theta = 100.0f;       // Gemma 4v's vision RoPE (llama.cpp's projector default)
    int min_rows = 70;               // llama.cpp's set_limit_image_tokens(70, 1120)
    int max_rows = 1120;
    float image_mean[3] = {0.0f, 0.0f, 0.0f};
    float image_std[3] = {1.0f, 1.0f, 1.0f};
};

// One v.blk.N: the norms and the six projections, as pointers into the gguf::File that load() was given.
struct VisionBlock {
    const gguf::Tensor* ln1 = nullptr;
    const gguf::Tensor* ln2 = nullptr;
    const gguf::Tensor* attn_post_norm = nullptr;
    const gguf::Tensor* ffn_post_norm = nullptr;
    const gguf::Tensor* attn_q_norm = nullptr;
    const gguf::Tensor* attn_k_norm = nullptr;
    const gguf::Tensor* attn_q = nullptr;
    const gguf::Tensor* attn_k = nullptr;
    const gguf::Tensor* attn_v = nullptr;
    const gguf::Tensor* attn_out = nullptr;
    const gguf::Tensor* ffn_gate = nullptr;
    const gguf::Tensor* ffn_up = nullptr;
    const gguf::Tensor* ffn_down = nullptr;
};

class Gemma4Vision {
public:
    // Throws std::runtime_error with the key or tensor that is missing, has the wrong type or has the wrong shape.
    // The returned object borrows the tensors of `file`; the File must outlive it.
    static Gemma4Vision load(const gguf::File& file);

    const VisionSpec& spec() const { return spec_; }
    const std::vector<VisionBlock>& blocks() const { return blocks_; }
    const gguf::Tensor& patch_embd() const { return *patch_embd_; }
    const gguf::Tensor& position_embd() const { return *position_embd_; }
    const gguf::Tensor& std_bias() const { return *std_bias_; }
    const gguf::Tensor& std_scale() const { return *std_scale_; }
    const gguf::Tensor& input_projection() const { return *input_projection_; }

    // The tensor data of the 356 tensors, as the file declares it.  The encoder's weights (1.1127 GiB for this file)
    // must be allocated before the text model's expert-cache budget is computed; this loader allocates nothing.
    uint64_t weight_bytes() const { return weight_bytes_; }

private:
    VisionSpec spec_;
    std::vector<VisionBlock> blocks_;
    const gguf::Tensor* patch_embd_ = nullptr;
    const gguf::Tensor* position_embd_ = nullptr;
    const gguf::Tensor* std_bias_ = nullptr;
    const gguf::Tensor* std_scale_ = nullptr;
    const gguf::Tensor* input_projection_ = nullptr;
    uint64_t weight_bytes_ = 0;
};

struct VisionSize {
    int width = 0;
    int height = 0;
};

struct VisionImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;   // height rows of width * 3 bytes
};

struct VisionPrepared {
    int width = 0;
    int height = 0;
    int rows = 0;               // (width / (patch*n_merge)) * (height / (patch*n_merge))
    int nx = 0;                 // the SVE row convention: nx = rows
    int ny = 1;                 //                      ny = 1
    std::vector<float> chw;     // 3 * width * height, channel planes, in [-1, 1]
};

// stb_image to RGB8.  False with `err` when the bytes are not a picture stb_image reads.
bool decode_vision_image(const uint8_t* data, size_t n, VisionImage& out, std::string& err);
bool load_vision_image(const std::string& path, VisionImage& out, std::string& err);

// llama.cpp's calc_size_preserved_ratio with align = patch*n_merge, min_pixels = min_rows*align^2 and
// max_pixels = max_rows*align^2 (the Gemma 4v defaults of 70 and 1120 rows).  Both sides are multiples of align.
VisionSize vision_target_size(int width, int height, const VisionSpec& spec);

// (target.width / align) * (target.height / align); 0 when the size is not on the grid.
int vision_rows(int width, int height, const VisionSpec& spec);

// PAD_NONE: resize straight to vision_target_size, bicubic (Pillow-compatible), then planar CHW:
//   2 * ((byte / 255) - image_mean[c]) / image_std[c] - 1
// which is llama.cpp's normalize (mean/std) followed by the Gemma 4 graph's scale_bias(2, -1).  With the file's
// 0/1 mean/std this is the 2*(byte/255)-1 mapping.  Rows outside [min_rows, max_rows] are refused.
bool preprocess_vision_image(const VisionImage& image, const VisionSpec& spec, VisionPrepared& out, std::string& err);

}  // namespace strata::vk
