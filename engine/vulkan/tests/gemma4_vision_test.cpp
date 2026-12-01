// gemma4_vision_test.cpp - W8 milestone 1: the mmproj loader and PAD_NONE image preparation, against a reference.
//
//   STRATA_VK_MMPROJ=/path/mmproj.gguf ./strata_vulkan_gemma4_vision_test
//
// The loader is checked against the real 356-tensor file: metadata, every block's 13 tensors, types, shapes and the
// 1.1127 GiB weight accounting.  The picture preparation is compared, value for value, with an independent reference
// port of llama.cpp's mtmd-image resize (Pillow-compatible fixed point) and the PAD_NONE pipeline chosen for W8
// (tanh-GELU later, PAD_NONE now).  The three checked-in fixtures are required; without STRATA_VK_MMPROJ or them the
// test prints SKIPPED and returns 77.  No GPU is used.
#include "gemma4_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace strata::vk;

namespace {

int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

// ---- the independent reference: mtmd's calc_size_preserved_ratio and Pillow-compatible resize, PAD_NONE ------------

constexpr int kRefPrecision = 32 - 8 - 2;

int ref_round_by(int align, float x) { return static_cast<int>(std::round(x / static_cast<float>(align))) * align; }
int ref_ceil_by(int align, float x) { return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align; }
int ref_floor_by(int align, float x) { return static_cast<int>(std::floor(x / static_cast<float>(align))) * align; }

VisionSize ref_target_size(int width, int height, const VisionSpec& spec) {
    if (width <= 0 || height <= 0) return {};
    const int align = static_cast<int>(spec.patch * spec.n_merge);
    const int64_t min_pixels = static_cast<int64_t>(spec.min_rows) * align * align;
    const int64_t max_pixels = static_cast<int64_t>(spec.max_rows) * align * align;
    int w_bar = std::max(align, ref_round_by(align, static_cast<float>(width)));
    int h_bar = std::max(align, ref_round_by(align, static_cast<float>(height)));
    if (max_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * width / static_cast<float>(max_pixels));
        h_bar = std::max(align, ref_floor_by(align, height / beta));
        w_bar = std::max(align, ref_floor_by(align, width / beta));
    } else if (min_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) /
                                     (static_cast<float>(height) * width));
        h_bar = ref_ceil_by(align, height * beta);
        w_bar = ref_ceil_by(align, width * beta);
    }
    return {w_bar, h_bar};
}

double ref_bicubic(double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

uint8_t ref_clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : static_cast<uint8_t>(v); }

int ref_weights(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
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
            const double w = ref_bicubic((x + xmin - center + 0.5) * ss);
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
    const double fxp_scale = std::ldexp(1.0, kRefPrecision);
    for (size_t i = 0; i < weights.size(); ++i) {
        const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = static_cast<int32_t>(rounded);
    }
    return ksize;
}

std::vector<uint8_t> ref_horizontal(const uint8_t* src, int in_w, int in_h, int out_w, int ksize,
                                    const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    std::vector<uint8_t> out(static_cast<size_t>(out_w) * in_h * 3);
    for (int y = 0; y < in_h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * in_w * 3;
        uint8_t* drow = out.data() + static_cast<size_t>(y) * out_w * 3;
        for (int x = 0; x < out_w; ++x) {
            const int first = bounds[static_cast<size_t>(x) * 2 + 0];
            const int count = bounds[static_cast<size_t>(x) * 2 + 1];
            const int32_t* k = &weights[static_cast<size_t>(x) * ksize];
            const uint8_t* p = srow + static_cast<size_t>(first) * 3;
            int32_t s0 = 1 << (kRefPrecision - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < count; ++i) {
                s0 += p[0] * k[i];
                s1 += p[1] * k[i];
                s2 += p[2] * k[i];
                p += 3;
            }
            drow[x * 3 + 0] = ref_clip8(s0 >> kRefPrecision);
            drow[x * 3 + 1] = ref_clip8(s1 >> kRefPrecision);
            drow[x * 3 + 2] = ref_clip8(s2 >> kRefPrecision);
        }
    }
    return out;
}

std::vector<uint8_t> ref_vertical(const uint8_t* src, int in_w, int out_h, int ksize,
                                  const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    const size_t row = static_cast<size_t>(in_w) * 3;
    std::vector<uint8_t> out(row * out_h);
    std::vector<int32_t> acc(row);
    for (int y = 0; y < out_h; ++y) {
        const int first = bounds[static_cast<size_t>(y) * 2 + 0];
        const int count = bounds[static_cast<size_t>(y) * 2 + 1];
        const int32_t* k = &weights[static_cast<size_t>(y) * ksize];
        std::fill(acc.begin(), acc.end(), 1 << (kRefPrecision - 1));
        for (int i = 0; i < count; ++i) {
            const uint8_t* srow = src + static_cast<size_t>(first + i) * row;
            const int32_t w = k[i];
            for (size_t j = 0; j < row; ++j) acc[j] += srow[j] * w;
        }
        uint8_t* drow = out.data() + static_cast<size_t>(y) * row;
        for (size_t j = 0; j < row; ++j) drow[j] = ref_clip8(acc[j] >> kRefPrecision);
    }
    return out;
}

VisionImage ref_resize(const VisionImage& src, int target_w, int target_h) {
    VisionImage dst;
    dst.width = target_w;
    dst.height = target_h;
    const bool need_h = target_w != src.width, need_v = target_h != src.height;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = 0, kv = 0;
    if (need_h) kh = ref_weights(src.width, target_w, bh, wh);
    if (need_v) kv = ref_weights(src.height, target_h, bv, wv);
    if (need_h && need_v) {
        const auto tmp = ref_horizontal(src.rgb.data(), src.width, src.height, target_w, kh, bh, wh);
        dst.rgb = ref_vertical(tmp.data(), target_w, target_h, kv, bv, wv);
    } else if (need_h) {
        dst.rgb = ref_horizontal(src.rgb.data(), src.width, src.height, target_w, kh, bh, wh);
    } else if (need_v) {
        dst.rgb = ref_vertical(src.rgb.data(), src.width, target_h, kv, bv, wv);
    } else {
        dst.rgb = src.rgb;
    }
    return dst;
}

VisionPrepared ref_prepare(const VisionImage& image, const VisionSpec& spec) {
    const VisionSize target = ref_target_size(image.width, image.height, spec);
    const VisionImage resized = ref_resize(image, target.width, target.height);
    const int align = static_cast<int>(spec.patch * spec.n_merge);
    VisionPrepared out;
    out.width = target.width;
    out.height = target.height;
    out.rows = (target.width / align) * (target.height / align);
    out.nx = out.rows;
    out.ny = 1;
    const size_t n = static_cast<size_t>(target.width) * target.height;
    out.chw.resize(3 * n);
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float x = (static_cast<float>(resized.rgb[i * 3 + c]) / 255.0f - spec.image_mean[c]) /
                            spec.image_std[c];
            out.chw[static_cast<size_t>(c) * n + i] = 2.0f * x - 1.0f;
        }
    }
    return out;
}

// ---- test helpers -------------------------------------------------------------------------------------------------

VisionImage solid(int width, int height, uint8_t r, uint8_t g, uint8_t b) {
    VisionImage image;
    image.width = width;
    image.height = height;
    image.rgb.resize(static_cast<size_t>(width) * height * 3);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        image.rgb[i * 3 + 0] = r;
        image.rgb[i * 3 + 1] = g;
        image.rgb[i * 3 + 2] = b;
    }
    return image;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_case(const std::string& name, const VisionImage& image, const VisionSpec& spec,
              int expected_w = 0, int expected_h = 0, int expected_rows = 0) {
    VisionPrepared got;
    std::string err;
    if (!preprocess_vision_image(image, spec, got, err)) {
        std::printf("FAIL %s: %s\n", name.c_str(), err.c_str());
        ++g_fail;
        return;
    }
    const VisionPrepared want = ref_prepare(image, spec);
    const int align = static_cast<int>(spec.patch * spec.n_merge);
    const bool shape_ok = got.width == want.width && got.height == want.height && got.rows == want.rows &&
                          got.nx == got.rows && got.ny == 1;
    const bool chw_ok = same(got.chw, want.chw);
    const bool grid_ok = got.width % align == 0 && got.height % align == 0;
    const bool rows_ok = got.rows >= spec.min_rows && got.rows <= spec.max_rows;
    bool range_ok = true;
    for (const float v : got.chw) {
        if (!std::isfinite(v) || v < -1.0001f || v > 1.0001f) range_ok = false;
    }
    const bool expected_ok = (expected_w == 0 || (got.width == expected_w && got.height == expected_h &&
                                                  got.rows == expected_rows));
    CHECK(shape_ok);
    CHECK(chw_ok);
    CHECK(grid_ok);
    CHECK(rows_ok);
    CHECK(range_ok);
    CHECK(expected_ok);
    std::printf("%-18s %4dx%-4d -> %4dx%-4d rows=%-4d nx=%-4d ny=%d  CHW %s\n", name.c_str(), image.width,
                image.height, got.width, got.height, got.rows, got.nx, got.ny, chw_ok ? "identical" : "DIFFERS");
    if (const char* dump = std::getenv("STRATA_VK_VISION_DUMP")) {
        std::error_code ignored;
        std::filesystem::create_directories(dump, ignored);
        std::ofstream out(std::filesystem::path(dump) / (name + ".bin"), std::ios::binary);
        int32_t header[3] = {got.width, got.height, got.rows};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(got.chw.data()),
                  static_cast<std::streamsize>(got.chw.size() * sizeof(float)));
    }
}

}  // namespace

int main() {
    const char* mmproj_env = std::getenv("STRATA_VK_MMPROJ");
    if (mmproj_env == nullptr || *mmproj_env == '\0') {
        std::printf("SKIPPED: STRATA_VK_MMPROJ is not set\n");
        return 77;
    }
    std::filesystem::path fixtures;
    if (const char* env = std::getenv("STRATA_VK_VISION_FIXTURES")) {
        fixtures = env;
    } else {
#ifdef STRATA_VK_SOURCE_DIR
        fixtures = std::filesystem::path(STRATA_VK_SOURCE_DIR).parent_path().parent_path() /
                   "terminal/tools/qwen35/pictures";
#else
        fixtures = "terminal/tools/qwen35/pictures";
#endif
    }
    for (const char* name : {"shapes.png", "code4217.png", "big1024.png"}) {
        if (!std::filesystem::is_regular_file(fixtures / name)) {
            std::printf("SKIPPED: fixture %s is missing (set STRATA_VK_VISION_FIXTURES)\n",
                        (fixtures / name).string().c_str());
            return 77;
        }
    }

    std::unique_ptr<gguf::File> file;
    try {
        file = gguf::File::open(mmproj_env);
    } catch (const std::exception& e) {
        std::printf("FAIL: cannot open the mmproj: %s\n", e.what());
        return 1;
    }
    Gemma4Vision vision;
    try {
        vision = Gemma4Vision::load(*file);
    } catch (const std::exception& e) {
        std::printf("FAIL: the mmproj loader refused the real file: %s\n", e.what());
        return 1;
    }

    size_t bf16 = 0, f32 = 0;
    uint64_t bytes = 0;
    for (const auto& t : file->tensors()) {
        if (t.type == gguf::Type::BF16) ++bf16;
        if (t.type == gguf::Type::F32) ++f32;
        bytes += t.bytes;
    }
    std::printf("mmproj: %llu tensors (%zu BF16, %zu F32), %llu bytes (%.4f GiB), %llu blocks, 13 tensors/block\n",
                static_cast<unsigned long long>(file->tensor_count()), bf16, f32,
                static_cast<unsigned long long>(vision.weight_bytes()),
                static_cast<double>(vision.weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(vision.blocks().size()));
    std::printf("spec: embd %u, ffn %u, layers %u, heads %u, head_dim %u, patch %u, merge %u, projection %u, "
                "eps %.9g, rope_theta %.1f, rows %d..%d, mean %.1f/%.1f/%.1f, std %.1f/%.1f/%.1f\n",
                vision.spec().n_embd, vision.spec().n_ff, vision.spec().n_layers, vision.spec().n_head,
                vision.spec().head_dim, vision.spec().patch, vision.spec().n_merge, vision.spec().projection_dim,
                vision.spec().eps, vision.spec().rope_theta, vision.spec().min_rows, vision.spec().max_rows,
                vision.spec().image_mean[0], vision.spec().image_mean[1], vision.spec().image_mean[2],
                vision.spec().image_std[0], vision.spec().image_std[1], vision.spec().image_std[2]);
    CHECK(file->tensor_count() == 356);
    CHECK(bf16 == 190 && f32 == 166);
    CHECK(bytes == vision.weight_bytes());
    CHECK(vision.blocks().size() == 27);
    CHECK(vision.spec().n_embd == 1152 && vision.spec().n_ff == 4304 && vision.spec().n_layers == 27);
    CHECK(vision.spec().n_head == 16 && vision.spec().head_dim == 72 && vision.spec().patch == 16);
    CHECK(vision.spec().n_merge == 3 && vision.spec().projection_dim == 2816);
    CHECK(vision.spec().min_rows == 70 && vision.spec().max_rows == 1120);
    CHECK(vision.position_embd().dims.size() == 3 && vision.position_embd().dims[1] == 10240 &&
          vision.position_embd().dims[2] == 2);
    CHECK(vision.patch_embd().dims.size() == 4 && vision.patch_embd().dims[0] == 16 &&
          vision.patch_embd().dims[3] == 1152);
    for (const auto& block : vision.blocks()) {
        CHECK(block.ln1 != nullptr && block.ln2 != nullptr && block.attn_post_norm != nullptr &&
              block.ffn_post_norm != nullptr && block.attn_q_norm != nullptr && block.attn_k_norm != nullptr &&
              block.attn_q != nullptr && block.attn_k != nullptr && block.attn_v != nullptr &&
              block.attn_out != nullptr && block.ffn_gate != nullptr && block.ffn_up != nullptr &&
              block.ffn_down != nullptr);
        CHECK(block.attn_q->type == gguf::Type::BF16 && block.ln1->type == gguf::Type::F32);
    }

    const VisionSpec& spec = vision.spec();
    for (const auto& [name, want_w, want_h, want_rows] :
         std::vector<std::tuple<std::string, int, int, int>>{{"shapes.png", 624, 384, 104},
                                                              {"code4217.png", 816, 432, 153},
                                                              {"big1024.png", 1008, 1008, 441}}) {
        VisionImage image;
        std::string err;
        if (!load_vision_image((fixtures / name).string(), image, err)) {
            std::printf("FAIL %s: %s\n", name.c_str(), err.c_str());
            ++g_fail;
            continue;
        }
        run_case(name, image, spec, want_w, want_h, want_rows);
    }

    run_case("flat-red-4x4", solid(4, 4, 255, 0, 0), spec);
    run_case("flat-green-4x4", solid(4, 4, 0, 255, 0), spec);
    run_case("flat-blue-4x4", solid(4, 4, 0, 0, 255), spec);
    run_case("flat-gray-100", solid(100, 100, 128, 128, 128), spec);
    run_case("tiny-1x1", solid(1, 1, 255, 255, 255), spec);
    run_case("tiny-7x5", solid(7, 5, 40, 80, 120), spec);
    run_case("tiny-48x48", solid(48, 48, 10, 20, 30), spec);
    run_case("odd-1000x1", solid(1000, 1, 1, 2, 3), spec);
    run_case("odd-1x1000", solid(1, 1000, 3, 2, 1), spec);
    run_case("odd-333x777", solid(333, 777, 90, 100, 110), spec);
    run_case("odd-2000x300", solid(2000, 300, 200, 100, 50), spec);
    run_case("beyond-4000x4000", solid(4000, 4000, 11, 22, 33), spec);

    {
        // An aspect ratio so extreme that even the 48-pixel floor cannot keep the row count under 1120: refused.
        VisionPrepared refused;
        std::string err;
        const bool ok = preprocess_vision_image(solid(100000, 1, 1, 2, 3), spec, refused, err);
        CHECK(!ok);
        CHECK(err.find("row limit") != std::string::npos);
        if (!ok) std::printf("refused-row-cap: %s\n", err.c_str());
    }

    {
        VisionPrepared red;
        std::string err;
        if (preprocess_vision_image(solid(4, 4, 255, 0, 0), spec, red, err)) {
            const size_t n = static_cast<size_t>(red.width) * red.height;
            bool exact = true;
            for (size_t i = 0; i < n; ++i) {
                exact = exact && red.chw[i] == 1.0f && red.chw[n + i] == -1.0f && red.chw[2 * n + i] == -1.0f;
            }
            CHECK(exact);
        } else {
            CHECK(false);
        }
    }

    std::printf("%s\n", g_fail == 0 ? "PASSED" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
