// gemma4_vision.cpp - see gemma4_vision.hpp.
//
// The picture preparation is a port of llama.cpp's tools/mtmd/mtmd-image.cpp (resize_pillow,
// calc_size_preserved_ratio) and the Gemma 4v preprocessor: PAD_NONE, bicubic, and the graph's scale_bias(2, -1).
// llama.cpp: MIT, Copyright (c) 2023-2026 The ggml authors.  Pillow: HPND.
#include "gemma4_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace strata::vk {
namespace {

using gguf::Tensor;
using gguf::Type;

std::string dims_text(const Tensor& tensor) {
    std::string text = "[";
    for (size_t i = 0; i < tensor.dims.size(); ++i) {
        if (i != 0) text += ", ";
        text += std::to_string(tensor.dims[i]);
    }
    return text + "]";
}

const Tensor& need(const gguf::File& file, const std::string& name, Type type,
                   std::initializer_list<uint64_t> dims) {
    const Tensor* tensor = file.find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("the mmproj has no " + name);
    }
    if (tensor->type != type) {
        throw std::runtime_error("the mmproj's " + name + " is " + gguf::type_name(tensor->type) + ", expected " +
                                 gguf::type_name(type));
    }
    if (tensor->dims.size() != dims.size() || !std::equal(tensor->dims.begin(), tensor->dims.end(), dims.begin())) {
        std::string want = "[";
        bool first = true;
        for (const uint64_t d : dims) {
            if (!first) want += ", ";
            want += std::to_string(d);
            first = false;
        }
        want += "]";
        throw std::runtime_error("the mmproj's " + name + " has shape " + dims_text(*tensor) + ", expected " + want);
    }
    if (tensor->bytes == 0) {
        throw std::runtime_error("the mmproj's " + name + " has a type this build cannot size");
    }
    return *tensor;
}

uint64_t require_u64(const gguf::File& file, const std::string& key, uint64_t expected) {
    const uint64_t value = file.meta_u64(key, 0);
    if (value != expected) {
        throw std::runtime_error("the mmproj's " + key + " is " +
                                 (value == 0 ? std::string("missing") : std::to_string(value)) +
                                 "; this build implements " + std::to_string(expected));
    }
    return value;
}

float require_positive_f32(const gguf::File& file, const std::string& key, float max_value) {
    const float value = file.meta_f32(key, -1.0f);
    if (!(value > 0.0f) || value > max_value) {
        throw std::runtime_error("the mmproj's " + key + " is missing or out of range; this build needs a positive "
                                 "value at most " + std::to_string(max_value));
    }
    return value;
}

std::string projector_type(const gguf::File& file) {
    const std::string vision = file.meta_string("clip.vision.projector_type");
    const std::string shared = file.meta_string("clip.projector_type");
    if (!vision.empty() && !shared.empty() && vision != shared) {
        throw std::runtime_error("the mmproj names two projector types: clip.vision.projector_type = " + vision +
                                 ", clip.projector_type = " + shared);
    }
    return vision.empty() ? shared : vision;
}

constexpr int kPrecisionBits = 32 - 8 - 2;   // 22 fractional bits, as mtmd's Pillow port

double bicubic(double x) {                   // Pillow's a = -0.5
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : static_cast<uint8_t>(v); }

int precompute_weights(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
    double filterscale = static_cast<double>(in_size) / out_size;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 2.0 * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    std::vector<double> pre(static_cast<size_t>(out_size) * ksize);
    bounds.resize(static_cast<size_t>(out_size) * 2);
    const double scale = static_cast<double>(in_size) / out_size;
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double sum = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x = 0;
        for (; x < xmax; ++x) {
            const double w = bicubic((x + xmin - center + 0.5) * ss);
            pre[static_cast<size_t>(xx) * ksize + x] = w;
            sum += w;
        }
        for (x = 0; x < xmax; ++x) {
            if (sum != 0.0) pre[static_cast<size_t>(xx) * ksize + x] /= sum;
        }
        for (; x < ksize; ++x) pre[static_cast<size_t>(xx) * ksize + x] = 0;
        bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
        bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }
    weights.resize(static_cast<size_t>(out_size) * ksize);
    const double fxp_scale = std::ldexp(1.0, kPrecisionBits);
    for (size_t i = 0; i < weights.size(); ++i) {
        const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = static_cast<int32_t>(rounded);
    }
    return ksize;
}

std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx, int ksize,
                                         const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    std::vector<uint8_t> out(static_cast<size_t>(out_nx) * in_ny * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t* src_row = src + static_cast<size_t>(yy) * in_nx * 3;
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = bounds[static_cast<size_t>(xx) * 2 + 0];
            const int xcnt = bounds[static_cast<size_t>(xx) * 2 + 1];
            const int32_t* k = &weights[static_cast<size_t>(xx) * ksize];
            const uint8_t* p = src_row + static_cast<size_t>(xmin) * 3;
            int32_t ss0 = 1 << (kPrecisionBits - 1), ss1 = ss0, ss2 = ss0;
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[xx * 3 + 0] = clip8(ss0 >> kPrecisionBits);
            dst_row[xx * 3 + 1] = clip8(ss1 >> kPrecisionBits);
            dst_row[xx * 3 + 2] = clip8(ss2 >> kPrecisionBits);
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, int ksize,
                                       const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    const size_t row_elems = static_cast<size_t>(in_nx) * 3;
    std::vector<uint8_t> out(row_elems * out_ny);
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = bounds[static_cast<size_t>(yy) * 2 + 0];
        const int ycnt = bounds[static_cast<size_t>(yy) * 2 + 1];
        const int32_t* k = &weights[static_cast<size_t>(yy) * ksize];
        std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* src_row = src + static_cast<size_t>(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; ++i) acc[i] += src_row[i] * w;
        }
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * row_elems;
        for (size_t i = 0; i < row_elems; ++i) dst_row[i] = clip8(acc[i] >> kPrecisionBits);
    }
    return out;
}

void resize_bicubic(const VisionImage& src, VisionImage& dst, int target_w, int target_h) {
    const bool need_h = target_w != src.width;
    const bool need_v = target_h != src.height;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = 0, kv = 0;
    if (need_h) kh = precompute_weights(src.width, target_w, bh, wh);
    if (need_v) kv = precompute_weights(src.height, target_h, bv, wv);
    std::vector<uint8_t> result;
    if (need_h && need_v) {
        const auto tmp = resample_horizontal(src.rgb.data(), src.width, src.height, target_w, kh, bh, wh);
        result = resample_vertical(tmp.data(), target_w, target_h, kv, bv, wv);
    } else if (need_h) {
        result = resample_horizontal(src.rgb.data(), src.width, src.height, target_w, kh, bh, wh);
    } else if (need_v) {
        result = resample_vertical(src.rgb.data(), src.width, target_h, kv, bv, wv);
    } else {
        result = src.rgb;
    }
    dst.width = target_w;
    dst.height = target_h;
    dst.rgb = std::move(result);
}

int align_of(const VisionSpec& spec) {
    return static_cast<int>(spec.patch * spec.n_merge);
}

}  // namespace

Gemma4Vision Gemma4Vision::load(const gguf::File& file) {
    Gemma4Vision vision;
    if (file.architecture() != "clip") {
        throw std::runtime_error("the mmproj's general.architecture is \"" + file.architecture() +
                                 "\", not \"clip\"");
    }
    const std::string projector = projector_type(file);
    if (projector != "gemma4v") {
        throw std::runtime_error("the mmproj's projector_type is \"" + projector + "\", not \"gemma4v\"");
    }
    if (file.meta_u64("clip.has_vision_encoder", 1) != 1) {
        throw std::runtime_error("the mmproj's clip.has_vision_encoder is not 1");
    }

    VisionSpec& spec = vision.spec_;
    spec.n_embd = static_cast<uint32_t>(require_u64(file, "clip.vision.embedding_length", spec.n_embd));
    spec.n_ff = static_cast<uint32_t>(require_u64(file, "clip.vision.feed_forward_length", spec.n_ff));
    spec.n_layers = static_cast<uint32_t>(require_u64(file, "clip.vision.block_count", spec.n_layers));
    spec.n_head = static_cast<uint32_t>(require_u64(file, "clip.vision.attention.head_count", spec.n_head));
    spec.patch = static_cast<uint32_t>(require_u64(file, "clip.vision.patch_size", spec.patch));
    spec.projection_dim = static_cast<uint32_t>(require_u64(file, "clip.vision.projection_dim",
                                                           spec.projection_dim));
    if (spec.n_head == 0 || spec.n_embd % spec.n_head != 0) {
        throw std::runtime_error("the mmproj's embedding length " + std::to_string(spec.n_embd) +
                                 " is not divisible by its head count " + std::to_string(spec.n_head));
    }
    const uint32_t named_head_dim = static_cast<uint32_t>(file.meta_u64("clip.vision.attention.head_dim", 0));
    if (named_head_dim != 0 && named_head_dim != spec.head_dim) {
        throw std::runtime_error("the mmproj's clip.vision.attention.head_dim is " + std::to_string(named_head_dim) +
                                 ", this build implements " + std::to_string(spec.head_dim));
    }
    const uint32_t kv_heads = static_cast<uint32_t>(file.meta_u64("clip.vision.attention.head_count_kv",
                                                                  spec.n_head));
    if (kv_heads != spec.n_head) {
        throw std::runtime_error("the mmproj's clip.vision.attention.head_count_kv is " + std::to_string(kv_heads) +
                                 "; this tower is multi-head attention with " + std::to_string(spec.n_head) + " heads");
    }
    const uint32_t merge = static_cast<uint32_t>(file.meta_u64("clip.vision.projector.scale_factor", spec.n_merge));
    if (merge != spec.n_merge) {
        throw std::runtime_error("the mmproj's clip.vision.projector.scale_factor is " + std::to_string(merge) +
                                 ", this build implements the 3x3 pool");
    }
    spec.eps = require_positive_f32(file, "clip.vision.attention.layer_norm_epsilon", 1e-3f);

    const auto mean = file.meta_f32_array("clip.vision.image_mean");
    const auto std = file.meta_f32_array("clip.vision.image_std");
    if (mean.size() < 3 || std.size() < 3) {
        throw std::runtime_error("the mmproj's clip.vision.image_mean/image_std must have three values, got " +
                                 std::to_string(mean.size()) + " and " + std::to_string(std.size()));
    }
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(std[c]) || std[c] == 0.0f) {
            throw std::runtime_error("the mmproj's image mean/std is not finite or has a zero standard deviation");
        }
        spec.image_mean[c] = mean[c];
        spec.image_std[c] = std[c];
    }

    if (file.tensor_count() != 356) {
        throw std::runtime_error("the mmproj has " + std::to_string(file.tensor_count()) +
                                 " tensors; the Gemma 4 vision tower needs 356");
    }

    const uint64_t n_embd = spec.n_embd;
    const uint64_t n_ff = spec.n_ff;
    const uint64_t head_dim = spec.head_dim;
    vision.patch_embd_ = &need(file, "v.patch_embd.weight", Type::F32,
                               {spec.patch, spec.patch, 3, n_embd});
    vision.position_embd_ = &need(file, "v.position_embd.weight", Type::F32, {n_embd, 10240, 2});
    vision.std_bias_ = &need(file, "v.std_bias", Type::F32, {n_embd});
    vision.std_scale_ = &need(file, "v.std_scale", Type::F32, {n_embd});
    vision.input_projection_ = &need(file, "mm.input_projection.weight", Type::BF16,
                                     {n_embd, spec.projection_dim});

    vision.blocks_.resize(spec.n_layers);
    for (uint32_t il = 0; il < spec.n_layers; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        VisionBlock& blk = vision.blocks_[il];
        blk.ln1 = &need(file, b + "ln1.weight", Type::F32, {n_embd});
        blk.ln2 = &need(file, b + "ln2.weight", Type::F32, {n_embd});
        blk.attn_post_norm = &need(file, b + "attn_post_norm.weight", Type::F32, {n_embd});
        blk.ffn_post_norm = &need(file, b + "ffn_post_norm.weight", Type::F32, {n_embd});
        blk.attn_q_norm = &need(file, b + "attn_q_norm.weight", Type::F32, {head_dim});
        blk.attn_k_norm = &need(file, b + "attn_k_norm.weight", Type::F32, {head_dim});
        blk.attn_q = &need(file, b + "attn_q.weight", Type::BF16, {n_embd, n_embd});
        blk.attn_k = &need(file, b + "attn_k.weight", Type::BF16, {n_embd, n_embd});
        blk.attn_v = &need(file, b + "attn_v.weight", Type::BF16, {n_embd, n_embd});
        blk.attn_out = &need(file, b + "attn_out.weight", Type::BF16, {n_embd, n_embd});
        blk.ffn_gate = &need(file, b + "ffn_gate.weight", Type::BF16, {n_embd, n_ff});
        blk.ffn_up = &need(file, b + "ffn_up.weight", Type::BF16, {n_embd, n_ff});
        blk.ffn_down = &need(file, b + "ffn_down.weight", Type::BF16, {n_ff, n_embd});
    }

    vision.weight_bytes_ = 0;
    for (const Tensor& tensor : file.tensors()) {
        vision.weight_bytes_ += tensor.bytes;
    }
    return vision;
}

VisionSize vision_target_size(int width, int height, const VisionSpec& spec) {
    if (width <= 0 || height <= 0) return {};
    const int align = align_of(spec);
    const int64_t min_pixels = static_cast<int64_t>(spec.min_rows) * align * align;
    const int64_t max_pixels = static_cast<int64_t>(spec.max_rows) * align * align;
    const auto round_by = [align](float x) {
        return static_cast<int>(std::round(x / static_cast<float>(align))) * align;
    };
    const auto ceil_by = [align](float x) {
        return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align;
    };
    const auto floor_by = [align](float x) {
        return static_cast<int>(std::floor(x / static_cast<float>(align))) * align;
    };

    int w_bar = std::max(align, round_by(static_cast<float>(width)));
    int h_bar = std::max(align, round_by(static_cast<float>(height)));
    if (max_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * width / static_cast<float>(max_pixels));
        h_bar = std::max(align, floor_by(height / beta));
        w_bar = std::max(align, floor_by(width / beta));
    } else if (min_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) /
                                     (static_cast<float>(height) * width));
        h_bar = ceil_by(height * beta);
        w_bar = ceil_by(width * beta);
    }
    return {w_bar, h_bar};
}

int vision_rows(int width, int height, const VisionSpec& spec) {
    if (width <= 0 || height <= 0) return 0;
    const int align = align_of(spec);
    if (width % align != 0 || height % align != 0) return 0;
    return (width / align) * (height / align);
}

bool decode_vision_image(const uint8_t* data, size_t n, VisionImage& out, std::string& err) {
    if (data == nullptr || n == 0 || n > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "the picture is empty or too large";
        return false;
    }
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(n), &width, &height, &channels, 3);
    if (pixels == nullptr) {
        err = std::string("cannot decode the picture: ") + stbi_failure_reason();
        return false;
    }
    if (width <= 0 || height <= 0) {
        stbi_image_free(pixels);
        err = "the picture has no usable size";
        return false;
    }
    out.width = width;
    out.height = height;
    out.rgb.assign(pixels, pixels + static_cast<size_t>(width) * height * 3);
    stbi_image_free(pixels);
    return true;
}

bool load_vision_image(const std::string& path, VisionImage& out, std::string& err) {
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 3);
    if (pixels == nullptr) {
        err = "cannot decode " + path + ": " + stbi_failure_reason();
        return false;
    }
    if (width <= 0 || height <= 0) {
        stbi_image_free(pixels);
        err = path + " has no usable size";
        return false;
    }
    out.width = width;
    out.height = height;
    out.rgb.assign(pixels, pixels + static_cast<size_t>(width) * height * 3);
    stbi_image_free(pixels);
    return true;
}

bool preprocess_vision_image(const VisionImage& image, const VisionSpec& spec, VisionPrepared& out,
                             std::string& err) {
    if (image.width <= 0 || image.height <= 0 ||
        image.rgb.size() != static_cast<size_t>(image.width) * image.height * 3) {
        err = "the picture is empty or its RGB buffer has the wrong size";
        return false;
    }
    const VisionSize target = vision_target_size(image.width, image.height, spec);
    if (target.width <= 0 || target.height <= 0) {
        err = "the picture has no usable target size";
        return false;
    }
    const int rows = vision_rows(target.width, target.height, spec);
    if (rows <= 0) {
        err = "the prepared picture is " + std::to_string(target.width) + "x" + std::to_string(target.height) +
              ", which is not on the " + std::to_string(align_of(spec)) + "-pixel grid";
        return false;
    }
    if (rows < spec.min_rows || rows > spec.max_rows) {
        err = "the prepared picture is " + std::to_string(target.width) + "x" + std::to_string(target.height) +
              " = " + std::to_string(rows) + " rows, outside the " + std::to_string(spec.min_rows) + ".." +
              std::to_string(spec.max_rows) + " row limit";
        return false;
    }

    VisionImage resized;
    resize_bicubic(image, resized, target.width, target.height);
    const size_t pixels = static_cast<size_t>(target.width) * target.height;
    out.width = target.width;
    out.height = target.height;
    out.rows = rows;
    out.nx = rows;
    out.ny = 1;
    out.chw.resize(3 * pixels);
    for (size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float x = (static_cast<float>(resized.rgb[i * 3 + c]) / 255.0f - spec.image_mean[c]) /
                            spec.image_std[c];
            out.chw[static_cast<size_t>(c) * pixels + i] = 2.0f * x - 1.0f;
        }
    }
    return true;
}

}  // namespace strata::vk
