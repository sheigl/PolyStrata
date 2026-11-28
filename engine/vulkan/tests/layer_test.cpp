// layer_test.cpp - a stack of real Inkling 2 Mini layers end to end, on the card, against the same chain on the CPU.
//
//   strata_vulkan_layer_test --model MODEL.gguf [--layers 6] [--tokens 4] [--ids a,b,c] [--device N]
//
// One token walks the layers in order, the way the model does it.  A layer is:
//
//   attention input  the mix of the block's streams (attn_res_query), or the stream itself at layer 0; the RMS
//                    norm (a window layer's one input, or a full layer's three: q, k and v)
//   projections      Q, K, V, the relative values and the gate (GGUF blocks read in place), the sink, and a full
//                    layer's convolution taps
//   ink_qkv          Q's clip, K's and V's short convolution with the slot's state, K's clip, V's head RMS, the
//                    cache rows, the relative clip
//   attention        the relative score, softmax and value sum, times the output gate's sigmoid
//   attention tail   the output projection, its short convolution, and the stream: a block's first layer starts a
//                    new stream and keeps the old one, a later layer adds to the stream
//   FFN input        the mix of the streams (ffn_res_query) and the RMS norm
//   experts          the router (top 8), then each picked expert's gate, up, SiTU and down, then their weighted sum
//   FFN tail         the convolution of that sum and the stream's update
//
// With --ids the tokens are a sequence of the file's ids, one a position, and every position's stages are compared:
// that is the multi-token path a decode uses, where the second position reads the first's KV rows and convolution
// state.  Without it every token starts from the same random vector (or the same id), so the run only checks one
// position at a time.
//
// The model file is Inkling 2 Mini's: 24 layers, the loop over layers 6 to 18 three times, 128 experts (top 8) of
// 1,152 values, window layers and full ones.  The same chain runs on the CPU in double, in the same order, and
// every stage is compared: the attention's output, the stream after the attention tail, the FFN's input, the
// experts' sum and the stream after the layer.  The weights, the metadata and the shapes are the file's; the token
// is a deterministic random vector (this test has no tokenizer).  A run of 7 or more layers crosses a block
// boundary (layer 6), where a new stream starts; a run of 12 crosses two.
//
// The file this was written for is nokeepai's Inkling-2-Mini-Prime-Q4_K_M.gguf: Q8_0 projections, Q4_K relative
// values and sink, a fused Q4_K ffn_gate_up_exps and Q8_0 ffn_down_exps.  Other Inkling 2 Mini quantizations work
// as long as their tensors decode to F32, BF16, Q8_0 or Q4_K.
//
// A model file is needed, so this is run by hand.  Exit 0 every stage matches, 1 a mismatch, 77 no device.
#include "gguf.hpp"
#include "runtime.hpp"

#include "attention_rel.h"
#include "cat_norm.h"
#include "conv_add.h"
#include "embed_q4k.h"
#include "matvec_bf16.h"
#include "matvec_f32.h"
#include "matvec_q4_k.h"
#include "matvec_q6_k.h"
#include "matvec_q5_0.h"
#include "matvec_q8_0.h"
#include "mix.h"
#include "gate.h"
#include "moe_sum.h"
#include "qkv_prep.h"
#include "rms_norm.h"
#include "router_topk.h"
#include "softcap.h"
#include "situ_mul.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::Kernel;
using strata::vk::gguf::File;
using strata::vk::gguf::Tensor;
using strata::vk::gguf::Type;
using strata::vk::gguf::type_name;

float h2f(uint16_t half) {
    uint32_t exp = (half >> 10) & 0x1Fu;
    uint32_t mant = half & 0x3FFu;
    uint32_t bits = 0;
    const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float bf16f(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

enum Kind { kF32, kBF16, kQ8_0, kQ5_0, kQ4_K, kQ6_K };

Kind kind_of(Type type) {
    switch (type) {
        case Type::F32: return kF32;
        case Type::BF16: return kBF16;
        case Type::Q8_0: return kQ8_0;
        case Type::Q5_0: return kQ5_0;
        case Type::Q4_K: return kQ4_K;
        case Type::Q6_K: return kQ6_K;
        default: throw std::runtime_error(std::string("this test has no decode for ") + type_name(type));
    }
}

// The shared-memory words a matvec pipeline needs for its row (specialization constant 0).
uint32_t spec_words(Kind kind, uint32_t k) {
    switch (kind) {
        case kQ8_0: return (k / 32 * 34 + 3) / 4;
        case kQ5_0: return (k / 32 * 22 + 3) / 4;
        case kQ4_K: return k / 256 * 36;
        case kQ6_K: return (k / 256 * 210 + 3) / 4;
        default: return 0;
    }
}

// One weight matrix: the file's blocks, the row's length, and the CPU's dot product of one row.
struct Mat {
    Kind kind = kF32;
    uint32_t rows = 0;          // rows one expert has, for a stack
    uint32_t k = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> bytes;   // empty for an expert stack, which is read a slice at a time
    Buffer device;
    const File* file = nullptr;
    const Tensor* tensor = nullptr;

    // One row of `b` (the file's blocks) against x[x_base ...]
    static double dot_row(Kind kind, uint32_t k, const uint8_t* r, const float* x, uint32_t x_base) {
        const float* xv = x + x_base;
        double sum = 0.0;
        if (kind == kQ8_0) {
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = r + static_cast<size_t>(b) * 34;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                for (uint32_t i = 0; i < 32; ++i) {
                    sum += d * static_cast<double>(static_cast<int8_t>(block[2 + i])) * xv[b * 32 + i];
                }
            }
        } else if (kind == kQ5_0) {
            for (uint32_t b = 0; b < k / 32; ++b) {
                const uint8_t* block = r + static_cast<size_t>(b) * 22;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                uint32_t qh = 0;
                std::memcpy(&qh, block + 2, sizeof(qh));
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>((block[6 + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                    const int x1 = static_cast<int>((block[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                    sum += d * x0 * xv[b * 32 + j];
                    sum += d * x1 * xv[b * 32 + 16 + j];
                }
            }
        } else if (kind == kQ6_K) {
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* blk = r + static_cast<size_t>(b) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const double d = h2f(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
                for (int hf = 0; hf < 2; ++hf) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        const uint32_t base = b * 256 + hf * 128;
                        sum += d * sc[is + 0] * q1 * xv[base + l];
                        sum += d * sc[is + 2] * q2 * xv[base + 32 + l];
                        sum += d * sc[is + 4] * q3 * xv[base + 64 + l];
                        sum += d * sc[is + 6] * q4 * xv[base + 96 + l];
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
        } else if (kind == kQ4_K) {
            for (uint32_t b = 0; b < k / 256; ++b) {
                const uint8_t* block = r + static_cast<size_t>(b) * 144;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const double dmin = h2f(static_cast<uint16_t>(block[2] | (block[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mn = 0;
                    get_scale_min_k4(j, block + 4, &sc, &mn);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t byte = block[16 + (j / 2) * 32 + l];
                        const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
                        sum += (d * sc * q - dmin * mn) * static_cast<double>(xv[b * 256 + j * 32 + l]);
                    }
                }
            }
        } else if (kind == kBF16) {
            for (uint32_t i = 0; i < k; ++i) {
                const uint16_t bits = static_cast<uint16_t>(r[2 * i] | (r[2 * i + 1] << 8));
                sum += static_cast<double>(bf16f(bits)) * xv[i];
            }
        } else {
            const float* fp = reinterpret_cast<const float*>(r);
            for (uint32_t i = 0; i < k; ++i) {
                sum += static_cast<double>(fp[i]) * xv[i];
            }
        }
        return sum;
    }

    double dot(uint32_t row, const float* x, uint32_t x_base = 0) const {
        return dot_row(kind, k, bytes.data() + static_cast<size_t>(row) * row_bytes, x, x_base);
    }
    double dot_in(const std::vector<uint8_t>& b, uint32_t row, const float* x, uint32_t x_base = 0) const {
        return dot_row(kind, k, b.data() + static_cast<size_t>(row) * row_bytes, x, x_base);
    }
    // `count` rows of the file from `first`, the expert stacks' slices
    std::vector<uint8_t> rows_at(uint32_t first, uint32_t count) const {
        return file->read(*tensor, static_cast<uint64_t>(first) * row_bytes, static_cast<uint64_t>(count) * row_bytes);
    }
};

struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0 = 0;
    uint32_t x_base = 0;
    uint32_t y_base = 0;
};
struct PushRms {
    uint32_t n;
    float eps;
    float scale;
};
struct PushPrep {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rel;
    uint32_t taps;
    uint32_t pos;
    uint32_t ring;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t has_dyn;
    float eps;
    float qk_thr;
    float rel_thr;
    float alpha;
    float log_floor;
    float k_norm;
    float v_norm;
};
struct PushAttn {
    uint32_t n_kv;
    uint32_t dim;
    uint32_t n_rel;
    uint32_t pos;
    uint32_t window;
    uint32_t cap;
    uint32_t rel_extent;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t per;
    uint32_t use_gate;
    float scale;
};
struct PushMix {
    uint32_t n_states;
    uint32_t n_query;
    uint32_t n_embd;
    uint32_t flags;
    float eps;
};
struct PushConvAdd {
    uint32_t channels;
    uint32_t taps;
    uint32_t mode;
    float norm;
};
struct PushSitu {
    uint32_t n;
    float beta;
    float lb;
};
struct PushMoeSum {
    uint32_t n;
    uint32_t n_used;
};
struct PushRouter {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    uint32_t has_bias;
};
struct PushSoftcap {
    uint32_t n;
    float cap;
};
static_assert(sizeof(PushPrep) == 68, "the push constants match qkv_prep.comp");
static_assert(sizeof(PushAttn) == 48, "the push constants match attention_rel.comp");
static_assert(sizeof(PushMix) == 20, "the push constants match mix.comp");
static_assert(sizeof(PushConvAdd) == 16, "the push constants match conv_add.comp");

// One loop controller: the reference's Ctrl.  down is [2 * n_embd, rank], the gain and forget [rank, n_embd].
struct Ctl {
    Mat gain, forget, down;
    Buffer b_gain, b_forget, b_down;
    uint32_t rank = 0;
};

// A visit's state: its own KV rows and the four convolution states.  A loop pass visits a layer again, and the
// second pass must not write over the first pass's rows, so these belong to the visit, not to the layer.
struct Slot {
    Buffer keys, vals, kstate, vstate, astate, fstate;
    std::vector<float> c_keys, c_vals, c_kstate, c_vstate, c_astate, c_fstate;
};

struct Layer {
    uint32_t il = 0;
    bool swa = true;
    uint32_t n_head = 0, n_kv = 0;
    std::vector<float> norm[3];       // attn_norm, or q/k/v input norms
    std::vector<float> attn_query[3]; // one query a window layer, three a full one
    std::vector<float> ffn_query, ffn_norm;
    std::vector<float> q_clip, rel_clip, rel_bias, k_conv, v_conv, a_conv, f_conv;
    std::vector<float> gate_inp, probs_b;
    Mat q, k, v, rel, gate, wo, sink, gu, down, kdyn, vdyn, router;

    Buffer b_norm[3], b_attn_query[3], b_ffn_query, b_ffn_norm, b_q_clip, b_rel_clip, b_rel_bias, b_k_conv, b_v_conv,
        b_a_conv, b_f_conv, b_gate_inp, b_probs_b;

    Ctl ctl[4];               // q, k, v, ffn: the loop's controllers, core layers only
    Mat msg_query;            // [n_embd, 4] the pass's four messages
    Buffer b_msg_query;
};

// Worst relative difference, with 1 as the floor of the denominator.
double worst_relative(const std::vector<float>& got, const std::vector<float>& want) {
    double worst = 0.0;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        worst = std::max(worst, std::fabs(got[i] - want[i]) / std::max(1.0, static_cast<double>(std::fabs(want[i]))));
    }
    return worst;
}

const char* kind_name(Kind k) {
    switch (k) {
        case kQ8_0: return "Q8_0";
        case kQ5_0: return "Q5_0";
        case kQ4_K: return "Q4_K";
        case kQ6_K: return "Q6_K";
        case kBF16: return "BF16";
        default: return "F32";
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not hide what ran
    std::string model_path;
    int device_index = -1;
    uint32_t layers = 6;
    uint32_t tokens = 4;
    uint32_t token_id = 0;
    std::vector<uint32_t> id_list;   // --ids a,b,c: one id a position, so the run is a sequence
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            layers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--token") == 0 && i + 1 < argc) {
            token_id = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--ids") == 0 && i + 1 < argc) {
            const char* s2 = argv[++i];
            char* end = nullptr;
            for (;;) {
                id_list.push_back(static_cast<uint32_t>(std::strtoul(s2, &end, 10)));
                if (*end != ',') break;
                s2 = end + 1;
            }
            tokens = static_cast<uint32_t>(id_list.size());
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s --model MODEL.gguf [--layers N] [--tokens N] [--device N]\n", argv[0]);
            return 2;
        }
    }
    if (model_path.empty() || layers == 0 || tokens == 0 || layers > 24) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf [--layers 1..24] [--tokens N] [--ids a,b,c] [--device N]\n", argv[0]);
        return 2;
    }

    std::unique_ptr<File> file;
    try {
        file = File::open(model_path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    const File& f = *file;
    const std::string arch = f.architecture() + ".";
    const uint32_t n_embd = static_cast<uint32_t>(f.meta_u64(arch + "embedding_length"));
    const uint32_t dim = static_cast<uint32_t>(f.meta_u64(arch + "attention.key_length"));
    const uint32_t n_rel = static_cast<uint32_t>(f.meta_u64(arch + "attention.relative_length"));
    const uint32_t taps = static_cast<uint32_t>(f.meta_u64(arch + "shortconv.l_cache"));
    const uint32_t window = static_cast<uint32_t>(f.meta_u64(arch + "attention.sliding_window"));
    const float qk_thr = f.meta_f32(arch + "attention.qk_clip");
    const float rel_thr = f.meta_f32(arch + "attention.relative_clip");
    const float log_floor = static_cast<float>(f.meta_u64(arch + "attention.log_scale_floor"));
    const float log_alpha = f.meta_f32(arch + "attention.log_scale_alpha");
    const float eps = f.meta_f32(arch + "attention.layer_norm_rms_epsilon");
    const float situ_beta = f.meta_f32(arch + "activation.situ_beta");
    const float situ_lb = f.meta_f32(arch + "activation.situ_linear_beta");
    const uint32_t n_expert = static_cast<uint32_t>(f.meta_u64(arch + "expert_count"));
    const uint32_t n_used = static_cast<uint32_t>(f.meta_u64(arch + "expert_used_count"));
    const uint32_t blk = static_cast<uint32_t>(f.meta_u64(arch + "attn_res.block_size"));
    const float w_scale = f.meta_f32(arch + "expert_weights_scale");
    const auto heads = f.meta_array(arch + "attention.head_count");
    const auto kv_heads = f.meta_array(arch + "attention.head_count_kv");
    const auto pattern = f.meta_array(arch + "attention.sliding_window_pattern");
    const Tensor* down0 = f.find("blk.0.ffn_down_exps.weight");
    const Tensor* gu0 = f.find("blk.0.ffn_gate_up_exps.weight");
    const Tensor* relb0 = f.find("blk.0.attn_rel_bias.weight");
    if (down0 == nullptr || gu0 == nullptr || relb0 == nullptr) {
        std::fprintf(stderr, "the file is not an Inkling 2 file this test knows\n");
        return 1;
    }
    const uint32_t n_ff = static_cast<uint32_t>(down0->dims[0]);
    const uint32_t rel_extent = static_cast<uint32_t>(relb0->dims[1]);
    if (layers > f.block_count() || heads.size() < layers || kv_heads.size() < layers || pattern.size() < layers) {
        std::fprintf(stderr, "the file does not have %u layers with head counts\n", layers);
        return 1;
    }
    std::printf("model: %s, %u layers, %u experts top %u, embedding %u, %u values an expert, block %u, window %u\n",
                arch.c_str(), static_cast<uint32_t>(f.block_count()), n_expert, n_used, n_embd, n_ff, blk, window);

    std::unique_ptr<Device> dev;
    try {
        dev = Device::create(device_index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    if ((dev->subgroup_operations() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
        std::fprintf(stderr, "SKIPPED: %s has no subgroup arithmetic\n", dev->name().c_str());
        return 77;
    }
    std::printf("device: %s\n", dev->name().c_str());

    const VkBufferUsageFlags kAny = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto make = [&](size_t bytes) -> Buffer { return dev->create_buffer(bytes, kAny, false); };
    auto upload = [&](const void* data, size_t bytes) -> Buffer {
        Buffer b = dev->create_buffer(bytes, kAny, false);
        b.upload(data, bytes);
        return b;
    };
    auto zero = [](Buffer& b) {
        std::vector<uint8_t> z(b.size(), 0);
        b.upload(z.data(), z.size());
    };

    auto f32_tensor = [&](const std::string& name, std::vector<float>& out) {
        const Tensor* t = f.find(name);
        if (t == nullptr) {
            throw std::runtime_error(name + " is missing");
        }
        if (t->type != Type::F32) {
            throw std::runtime_error(name + " is not F32");
        }
        const auto bytes = f.read(*t);
        out.assign(bytes.size() / sizeof(float), 0.0f);
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    };
    auto mat = [&](const std::string& name, uint32_t rows, uint32_t k) {
        const Tensor* t = f.find(name);
        if (t == nullptr) {
            throw std::runtime_error(name + " is missing");
        }
        Mat out;
        out.kind = kind_of(t->type);
        out.k = k;
        out.rows = rows;
        const uint32_t values =
            (out.kind == kQ4_K || out.kind == kQ6_K) ? 256u : (out.kind == kQ8_0 || out.kind == kQ5_0) ? 32u : 1u;
        const uint32_t bytes = out.kind == kQ4_K ? 144u
                              : out.kind == kQ6_K ? 210u
                              : out.kind == kQ8_0 ? 34u
                              : out.kind == kQ5_0 ? 22u
                              : out.kind == kBF16 ? 2u
                                                  : 4u;
        out.row_bytes = (k / values) * bytes;
        if (t->dims.size() >= 3) {   // an expert stack: its slices are read one expert at a time
            out.file = &f;
            out.tensor = t;
            return out;
        }
        out.bytes = f.read(*t);
        if (out.bytes.size() < static_cast<size_t>(rows) * out.row_bytes) {
            throw std::runtime_error(name + " is smaller than its shape says");
        }
        out.bytes.resize(static_cast<size_t>(rows) * out.row_bytes);
        return out;
    };

    std::map<std::pair<int, uint32_t>, Kernel> matvec_cache;
    auto matvec_kernel = [&](Kind kind, uint32_t k) -> Kernel& {
        const auto key = std::make_pair(static_cast<int>(kind), k);
        auto it = matvec_cache.find(key);
        if (it != matvec_cache.end()) {
            return it->second;
        }
        const uint32_t* spirv = matvec_q8_0_spv;
        size_t words = sizeof(matvec_q8_0_spv) / sizeof(uint32_t);
        if (kind == kQ4_K) {
            spirv = matvec_q4_k_spv;
            words = sizeof(matvec_q4_k_spv) / sizeof(uint32_t);
        } else if (kind == kQ5_0) {
            spirv = matvec_q5_0_spv;
            words = sizeof(matvec_q5_0_spv) / sizeof(uint32_t);
        } else if (kind == kQ6_K) {
            spirv = matvec_q6_k_spv;
            words = sizeof(matvec_q6_k_spv) / sizeof(uint32_t);
        } else if (kind == kBF16) {
            spirv = matvec_bf16_spv;
            words = sizeof(matvec_bf16_spv) / sizeof(uint32_t);
        } else if (kind == kF32) {
            spirv = matvec_f32_spv;
            words = sizeof(matvec_f32_spv) / sizeof(uint32_t);
        }
        return matvec_cache.emplace(key, dev->create_kernel(spirv, words, 3, sizeof(PushMatvec),
                                                            {spec_words(kind, k)}))
            .first->second;
    };

    Kernel kn_rms = dev->create_kernel(rms_norm_spv, sizeof(rms_norm_spv) / sizeof(uint32_t), 3, sizeof(PushRms));
    Kernel kn_prep = dev->create_kernel(qkv_prep_spv, sizeof(qkv_prep_spv) / sizeof(uint32_t), 14, sizeof(PushPrep));
    Kernel kn_attn = dev->create_kernel(attention_rel_spv, sizeof(attention_rel_spv) / sizeof(uint32_t), 8,
                                        sizeof(PushAttn), {window});
    Kernel kn_mix = dev->create_kernel(mix_spv, sizeof(mix_spv) / sizeof(uint32_t), 10, sizeof(PushMix));
    Kernel kn_conv = dev->create_kernel(conv_add_spv, sizeof(conv_add_spv) / sizeof(uint32_t), 6, sizeof(PushConvAdd));
    Kernel kn_situ = dev->create_kernel(situ_mul_spv, sizeof(situ_mul_spv) / sizeof(uint32_t), 3, sizeof(PushSitu));
    Kernel kn_sum = dev->create_kernel(moe_sum_spv, sizeof(moe_sum_spv) / sizeof(uint32_t), 3, sizeof(PushMoeSum));
    Kernel kn_route =
        dev->create_kernel(router_topk_spv, sizeof(router_topk_spv) / sizeof(uint32_t), 4, sizeof(PushRouter));
    Kernel kn_cat = dev->create_kernel(cat_norm_spv, sizeof(cat_norm_spv) / sizeof(uint32_t), 3, 2 * sizeof(uint32_t));
    Kernel kn_gate = dev->create_kernel(gate_spv, sizeof(gate_spv) / sizeof(uint32_t), 5, 2 * sizeof(uint32_t));
    Kernel kn_embed = dev->create_kernel(embed_q4k_spv, sizeof(embed_q4k_spv) / sizeof(uint32_t), 2,
                                         sizeof(PushMatvec), {spec_words(kQ4_K, n_embd)});
    Kernel kn_cap = dev->create_kernel(softcap_spv, sizeof(softcap_spv) / sizeof(uint32_t), 2, 8);

    // --- the layers
    std::vector<Layer> stack;
    stack.reserve(layers);
    try {
        for (uint32_t il = 0; il < layers; ++il) {
            Layer L;
            L.il = il;
            L.swa = pattern[il] != 0;
            L.n_head = static_cast<uint32_t>(heads[il]);
            L.n_kv = static_cast<uint32_t>(kv_heads[il]);
            const std::string b = "blk." + std::to_string(il) + ".";
            if (L.swa) {
                f32_tensor(b + "attn_norm.weight", L.norm[0]);
            } else {
                f32_tensor(b + "attn_q_inp_norm.weight", L.norm[0]);
                f32_tensor(b + "attn_k_inp_norm.weight", L.norm[1]);
                f32_tensor(b + "attn_v_inp_norm.weight", L.norm[2]);
            }
            if (il > 0) {
                std::vector<float> query;
                f32_tensor(b + "attn_res_query.weight", query);
                const uint32_t nq = static_cast<uint32_t>(query.size() / n_embd);   // 1 window, 3 full
                for (uint32_t j = 0; j < nq; ++j) {
                    L.attn_query[j].assign(query.begin() + j * n_embd, query.begin() + (j + 1) * n_embd);
                }
            }
            f32_tensor(b + "ffn_res_query.weight", L.ffn_query);
            f32_tensor(b + "ffn_norm.weight", L.ffn_norm);
            f32_tensor(b + "attn_q_clip.weight", L.q_clip);
            f32_tensor(b + "attn_rel_clip.weight", L.rel_clip);
            f32_tensor(b + "attn_rel_bias.weight", L.rel_bias);
            f32_tensor(b + "attn_k_conv.weight", L.k_conv);
            f32_tensor(b + "attn_v_conv.weight", L.v_conv);
            f32_tensor(b + "attn_post_conv.weight", L.a_conv);
            f32_tensor(b + "ffn_post_conv.weight", L.f_conv);
            f32_tensor(b + "ffn_gate_inp.weight", L.gate_inp);
            L.router.kind = kF32;
            L.router.k = n_embd;
            L.router.rows = n_expert;
            L.router.row_bytes = sizeof(float) * n_embd;
            L.router.bytes.resize(sizeof(float) * L.gate_inp.size());
            std::memcpy(L.router.bytes.data(), L.gate_inp.data(), L.router.bytes.size());
            f32_tensor(b + "exp_probs_b.bias", L.probs_b);
            L.q = mat(b + "attn_q.weight", L.n_head * dim, n_embd);
            L.k = mat(b + "attn_k.weight", L.n_kv * dim, n_embd);
            L.v = mat(b + "attn_v.weight", L.n_kv * dim, n_embd);
            L.rel = mat(b + "attn_rel.weight", L.n_head * n_rel, n_embd);
            L.gate = mat(b + "attn_gate.weight", L.n_head * dim, n_embd);
            L.wo = mat(b + "attn_output.weight", n_embd, L.n_head * dim);
            L.sink = mat(b + "attn_sink_proj.weight", L.n_head, n_embd);
            L.gu = mat(b + "ffn_gate_up_exps.weight", 2 * n_ff, n_embd);
            L.down = mat(b + "ffn_down_exps.weight", n_embd, n_ff);
            if (!L.swa) {
                L.kdyn = mat(b + "attn_k_conv_proj.weight", L.n_kv * taps, n_embd);
                L.vdyn = mat(b + "attn_v_conv_proj.weight", L.n_kv * taps, n_embd);
            }
            for (auto* m2 : {&L.q, &L.k, &L.v, &L.rel, &L.gate, &L.wo, &L.sink, &L.router}) {
                m2->device = make(m2->bytes.size());
                m2->device.upload(m2->bytes.data(), m2->bytes.size());
            }   // the expert stacks are uploaded a slice at a time, the experts the router picks
            if (!L.swa) {
                for (auto* m2 : {&L.kdyn, &L.vdyn}) {
                    m2->device = make(m2->bytes.size());
                    m2->device.upload(m2->bytes.data(), m2->bytes.size());
                }
            }
            for (int j = 0; j < 3; ++j) {
                if (!L.norm[j].empty()) {
                    L.b_norm[j] = upload(L.norm[j].data(), sizeof(float) * L.norm[j].size());
                }
                if (!L.attn_query[j].empty()) {
                    L.b_attn_query[j] = upload(L.attn_query[j].data(), sizeof(float) * L.attn_query[j].size());
                }
            }
            L.b_ffn_query = upload(L.ffn_query.data(), sizeof(float) * L.ffn_query.size());
            L.b_ffn_norm = upload(L.ffn_norm.data(), sizeof(float) * L.ffn_norm.size());
            L.b_q_clip = upload(L.q_clip.data(), sizeof(float) * L.q_clip.size());
            L.b_rel_clip = upload(L.rel_clip.data(), sizeof(float) * L.rel_clip.size());
            L.b_rel_bias = upload(L.rel_bias.data(), sizeof(float) * L.rel_bias.size());
            L.b_k_conv = upload(L.k_conv.data(), sizeof(float) * L.k_conv.size());
            L.b_v_conv = upload(L.v_conv.data(), sizeof(float) * L.v_conv.size());
            L.b_a_conv = upload(L.a_conv.data(), sizeof(float) * L.a_conv.size());
            L.b_f_conv = upload(L.f_conv.data(), sizeof(float) * L.f_conv.size());
            L.b_gate_inp = upload(L.gate_inp.data(), sizeof(float) * L.gate_inp.size());
            L.b_probs_b = upload(L.probs_b.data(), sizeof(float) * L.probs_b.size());
            if (il >= 6 && il < 18) {   // a core layer's four loop controllers and its message query
                const char* names[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
                for (int c = 0; c < 4; ++c) {
                    const std::string p2 = b + names[c] + "_";
                    L.ctl[c].gain = mat(p2 + "gain.weight", n_embd, 64);
                    L.ctl[c].forget = mat(p2 + "forget.weight", n_embd, 64);
                    L.ctl[c].down = mat(p2 + "down.weight", 64, 2 * n_embd);
                    L.ctl[c].rank = static_cast<uint32_t>(L.ctl[c].down.rows);
                    L.ctl[c].b_gain = upload(L.ctl[c].gain.bytes.data(), L.ctl[c].gain.bytes.size());
                    L.ctl[c].b_forget = upload(L.ctl[c].forget.bytes.data(), L.ctl[c].forget.bytes.size());
                    L.ctl[c].b_down = upload(L.ctl[c].down.bytes.data(), L.ctl[c].down.bytes.size());
                }
                L.msg_query = mat(b + "loop_msg_query.weight", n_embd, 4);
                L.b_msg_query = upload(L.msg_query.bytes.data(), L.msg_query.bytes.size());
            }
            std::printf("layer %2u: %-6s %2u query heads, %2u key heads, Q %s, experts %s / %s\n", il,
                        L.swa ? "window" : "full", L.n_head, L.n_kv, kind_name(L.q.kind), kind_name(L.gu.kind),
                        kind_name(L.down.kind));
            stack.push_back(std::move(L));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }

    // --- the output head: the output mix and norm, the vocabulary projection and the soft cap
    Mat out_w, emb_w;
    std::vector<float> out_norm, out_query, tok_norm;
    Buffer b_out_w, b_out_norm, b_out_query, b_emb_w, b_tok_norm, b_head_h, b_logits_full, b_capped;
    uint32_t vocab = 0, n_blocks = 0;
    bool have_head = false;
    float softcap = 0.0f;
    try {
        const Tensor* ow = f.find("output.weight");
        const Tensor* ew = f.find("token_embd.weight");
        if (ow != nullptr && ew != nullptr) {
            vocab = static_cast<uint32_t>(ow->dims[1]);
            out_w = mat("output.weight", vocab, n_embd);
            emb_w = mat("token_embd.weight", vocab, n_embd);
            f32_tensor("output_norm.weight", out_norm);
            f32_tensor("output_res_query.weight", out_query);
            f32_tensor("token_embd_norm.weight", tok_norm);
            softcap = f.meta_f32(arch + "final_logit_softcapping");
            b_out_w = upload(out_w.bytes.data(), out_w.bytes.size());
            b_emb_w = upload(emb_w.bytes.data(), emb_w.bytes.size());
            b_out_norm = upload(out_norm.data(), sizeof(float) * out_norm.size());
            b_out_query = upload(out_query.data(), sizeof(float) * out_query.size());
            b_tok_norm = upload(tok_norm.data(), sizeof(float) * tok_norm.size());
            b_head_h = make(sizeof(float) * n_embd);
            b_logits_full = make(sizeof(float) * vocab);
            b_capped = make(sizeof(float) * vocab);
            have_head = true;
            std::printf("head: output %s %u x %u, embedding %s, soft cap %g\n", kind_name(out_w.kind), vocab, n_embd,
                        kind_name(emb_w.kind), softcap);
        }
    } catch (const std::exception& error) {
        std::printf("head: skipped (%s)\n", error.what());
    }
    (void) n_blocks;

    // --- the device's working vectors
    const uint32_t hq = stack[0].n_head * dim;
    const uint32_t kv = stack[0].n_kv * dim;
    const uint32_t rel = stack[0].n_head * n_rel;
    Buffer b_r = make(sizeof(float) * n_embd);
    Buffer b_blk[4];
    Buffer b_xin[3];
    for (auto& b2 : b_blk) {
        b2 = make(sizeof(float) * n_embd);
        zero(b2);
    }
    for (auto& b2 : b_xin) {
        b2 = make(sizeof(float) * n_embd);
    }
    Buffer b_q = make(sizeof(float) * hq);
    Buffer b_kraw = make(sizeof(float) * kv);
    Buffer b_vraw = make(sizeof(float) * kv);
    Buffer b_rr = make(sizeof(float) * rel);
    Buffer b_gate = make(sizeof(float) * hq);
    Buffer b_sink = make(sizeof(float) * stack[0].n_head);
    Buffer b_kdyn = make(sizeof(float) * kv);
    Buffer b_vdyn = make(sizeof(float) * kv);
    Buffer b_att = make(sizeof(float) * hq);
    Buffer b_aoraw = make(sizeof(float) * n_embd);
    Buffer b_ao = make(sizeof(float) * n_embd);
    Buffer b_mixf = make(sizeof(float) * n_embd);
    Buffer b_ffnx = make(sizeof(float) * n_embd);
    Buffer b_logits = make(sizeof(float) * n_expert);
    Buffer b_ids = make(sizeof(int32_t) * n_used);
    Buffer b_wts = make(sizeof(float) * n_used);
    Buffer b_g = make(sizeof(float) * n_used * n_ff);
    Buffer b_u = make(sizeof(float) * n_used * n_ff);
    Buffer b_h = make(sizeof(float) * n_used * n_ff);
    Buffer b_y = make(sizeof(float) * n_used * n_embd);
    Buffer b_moe = make(sizeof(float) * n_embd);
    Buffer b_dummy = make(16);
    zero(b_dummy);
    // one buffer a picked expert: the gate's rows, the up's rows, and the down's
    std::vector<Buffer> b_egate, b_eup, b_edown;
    for (uint32_t e = 0; e < n_used; ++e) {
        b_egate.push_back(make(static_cast<size_t>(n_ff) * stack[0].gu.row_bytes));
        b_eup.push_back(make(static_cast<size_t>(n_ff) * stack[0].gu.row_bytes));
        b_edown.push_back(make(static_cast<size_t>(n_embd) * stack[0].down.row_bytes));
    }

    const float conv_norm = 1.0f / std::sqrt(static_cast<float>(taps) + 1.0f);
    const uint32_t step = n_embd / 64 * 64;

    // --- the CPU's copy of the same state
    std::vector<float> c_r(n_embd), c_xin[3], c_q(hq), c_kraw(kv), c_vraw(kv), c_rr(rel), c_gate(hq),
        c_sink(stack[0].n_head), c_kdyn(kv), c_vdyn(kv), c_att(hq), c_aoraw(n_embd), c_ao(n_embd), c_mixf(n_embd),
        c_ffnx(n_embd), c_logits(n_expert), c_g(n_used * n_ff), c_u(n_used * n_ff), c_h(n_used * n_ff),
        c_y(n_used * n_embd), c_moe(n_embd);
    std::vector<float> c_blk[4];
    for (auto& v : c_blk) {
        v.assign(n_embd, 0.0f);
    }
    for (auto& v : c_xin) {
        v.assign(n_embd, 0.0f);
    }

    auto mv = [&](const Mat& m2, const Buffer& x, Buffer& y, uint32_t row0, uint32_t rows, uint32_t xb = 0,
                  uint32_t yb = 0) {
        const PushMatvec p{rows, m2.k, row0, xb, yb};
        dev->sequence_dispatch(matvec_kernel(m2.kind, m2.k), {&m2.device, &x, &y}, &p, sizeof(p), rows);
    };
    auto mv_buf = [&](const Buffer& w, Kind kind, uint32_t k, const Buffer& x, Buffer& y, uint32_t row0,
                      uint32_t rows, uint32_t xb = 0, uint32_t yb = 0) {
        const PushMatvec p{rows, k, row0, xb, yb};
        dev->sequence_dispatch(matvec_kernel(kind, k), {&w, &x, &y}, &p, sizeof(p), rows);
    };
    auto rms = [&](const Buffer& x, const Buffer& w, Buffer& y) {
        const PushRms p{n_embd, eps, 1.0f};
        dev->sequence_dispatch(kn_rms, {&x, &w, &y}, &p, sizeof(p), 1);
    };
    auto conv_add = [&](const Buffer& x, Buffer& state, const Buffer& w, Buffer& out, Buffer& acc, Buffer& keep,
                        uint32_t mode) {
        const PushConvAdd p{n_embd, taps, mode, conv_norm};
        dev->sequence_dispatch(kn_conv, {&x, &state, &w, &out, &acc, &keep}, &p, sizeof(p), step / 64);
    };
    auto mix = [&](const std::vector<const Buffer*>& states, const Buffer& query, Buffer& out) {
        std::vector<const Buffer*> bnds = states;
        while (bnds.size() < 6) {   // the kernel's six stream bindings; the unused ones get a 16-byte buffer
            bnds.push_back(&b_dummy);
        }
        bnds.push_back(&query);
        bnds.push_back(&out);
        bnds.push_back(&b_dummy);
        bnds.push_back(&b_dummy);
        const PushMix p{static_cast<uint32_t>(states.size()), 1, n_embd, 0, eps};
        dev->sequence_dispatch(kn_mix, bnds, &p, sizeof(p), 1);
    };

    // The CPU's mix, the reference's mix_row(): the softmax over the states and their weighted sum.
    auto cpu_mix = [&](const std::vector<const float*>& states, const float* query, float* out) {
        std::vector<double> inv(states.size()), v(states.size());
        for (size_t s = 0; s < states.size(); ++s) {
            double ss = 0.0, dot = 0.0;
            for (uint32_t i = 0; i < n_embd; ++i) {
                ss += static_cast<double>(states[s][i]) * states[s][i];
                dot += static_cast<double>(states[s][i]) * query[i];
            }
            inv[s] = 1.0 / std::sqrt(ss / n_embd + 1e-6);
            v[s] = dot * inv[s] / std::sqrt(static_cast<double>(n_embd));
        }
        const double mx = *std::max_element(v.begin(), v.end());
        double total = 0.0;
        for (size_t s = 0; s < states.size(); ++s) {
            v[s] = std::exp(v[s] - mx);
            total += v[s];
        }
        for (uint32_t i = 0; i < n_embd; ++i) {
            double acc = 0.0;
            for (size_t s = 0; s < states.size(); ++s) {
                acc += v[s] / total * inv[s] * states[s][i];
            }
            out[i] = static_cast<float>(acc);
        }
    };
    auto cpu_norm = [&](std::vector<float>& x, const std::vector<float>& w) {
        double ss = 0.0;
        for (uint32_t i = 0; i < n_embd; ++i) {
            ss += static_cast<double>(x[i]) * x[i];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / n_embd + eps));
        for (uint32_t i = 0; i < n_embd; ++i) {
            x[i] = x[i] * inv * w[i];
        }
    };
    auto cpu_conv_add = [&](const float* x, float* state, const std::vector<float>& w, float* out, float* acc,
                            float* keep, uint32_t mode, uint32_t channels) {
        std::vector<float> past(taps);
        for (uint32_t c = 0; c < channels; ++c) {
            for (uint32_t k = 0; k < taps; ++k) {
                past[k] = k == 0 ? x[c] : state[(taps - 1 - k) * channels + c];
            }
            double s = 0.0;
            for (uint32_t j = 0; j < taps; ++j) {
                s += static_cast<double>(past[taps - 1 - j]) * w[static_cast<size_t>(c) * taps + j];
            }
            const float y = static_cast<float>((past[0] + s) * conv_norm);
            out[c] = y;
            for (uint32_t k = 0; k + 2 < taps; ++k) {
                state[k * channels + c] = state[(k + 1) * channels + c];
            }
            state[(taps - 2) * channels + c] = x[c];
            if (mode == 0) {
                acc[c] += y;
            } else {
                if (mode == 1 && keep != nullptr) {
                    keep[c] = acc[c];
                }
                acc[c] = y;
            }
        }
    };
    auto cpu_route = [&](const std::vector<float>& logits, const std::vector<float>& bias, std::vector<int32_t>& ids,
                         std::vector<float>& wts) {
        std::vector<double> probs(n_expert), pick(n_expert);
        for (uint32_t e = 0; e < n_expert; ++e) {
            probs[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[e])));
            pick[e] = probs[e] + bias[e];
        }
        double sum = 0.0;
        ids.assign(n_used, 0);
        wts.assign(n_used, 0.0f);
        for (uint32_t k = 0; k < n_used; ++k) {
            int best = 0;
            for (uint32_t e = 1; e < n_expert; ++e) {
                if (pick[e] > pick[best]) {
                    best = static_cast<int>(e);
                }
            }
            pick[best] = -1.0e30;
            ids[k] = best;
            wts[k] = static_cast<float>(probs[best]);
            sum += wts[k];
        }
        const double denom = sum + 1e-20;
        for (uint32_t k = 0; k < n_used; ++k) {
            wts[k] = static_cast<float>(wts[k] / denom * w_scale);
        }
    };

    // --- the visits: the model's own order, layers 0..5, the core three times, then 18..23
    struct Visit {
        uint32_t il;
        uint32_t pass;
    };
    std::vector<Visit> visits;
    const uint32_t core_start = 6, core_end = 18;
    const bool loop = layers >= core_end;
    if (loop) {
        for (uint32_t il = 0; il < core_start; ++il) {
            visits.push_back({il, 0});
        }
        for (uint32_t pass = 0; pass < 3; ++pass) {
            for (uint32_t il = core_start; il < core_end; ++il) {
                visits.push_back({il, pass});
            }
        }
        for (uint32_t il = core_end; il < layers; ++il) {
            visits.push_back({il, 0});
        }
    } else {
        for (uint32_t il = 0; il < layers; ++il) {
            visits.push_back({il, 0});
        }
    }
    const uint32_t core_block = core_start / blk;   // the core's first block in the stream bank
    const uint32_t n_core = core_end - core_start;

    // a visit's own state
    std::vector<Slot> slots(visits.size());
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const Layer& L = stack[visits[vi].il];
        const uint32_t kvl = L.n_kv * dim;
        const uint32_t cap = L.swa ? window : tokens;
        Slot& S = slots[vi];
        S.keys = make(sizeof(float) * cap * kvl);
        S.vals = make(sizeof(float) * cap * kvl);
        S.kstate = make(sizeof(float) * (taps - 1) * kvl);
        S.vstate = make(sizeof(float) * (taps - 1) * kvl);
        S.astate = make(sizeof(float) * (taps - 1) * n_embd);
        S.fstate = make(sizeof(float) * (taps - 1) * n_embd);
        for (auto* b2 : {&S.keys, &S.vals, &S.kstate, &S.vstate, &S.astate, &S.fstate}) {
            zero(*b2);
        }
        S.c_keys.assign(static_cast<size_t>(cap) * kvl, 0.0f);
        S.c_vals.assign(static_cast<size_t>(cap) * kvl, 0.0f);
        S.c_kstate.assign(static_cast<size_t>(taps - 1) * kvl, 0.0f);
        S.c_vstate.assign(static_cast<size_t>(taps - 1) * kvl, 0.0f);
        S.c_astate.assign(static_cast<size_t>(taps - 1) * n_embd, 0.0f);
        S.c_fstate.assign(static_cast<size_t>(taps - 1) * n_embd, 0.0f);
    }

    // the pass's messages, one buffer a core layer (four of them), and the two banks
    std::vector<Buffer> b_msg(layers);
    std::vector<std::vector<float>> c_msg(layers);
    for (uint32_t il = core_start; il < core_end && il < layers; ++il) {
        b_msg[il] = make(sizeof(float) * 4 * n_embd);
        c_msg[il].assign(4 * n_embd, 0.0f);
    }
    Buffer b_bank = make(sizeof(float) * n_embd);
    Buffer b_bank_out = make(sizeof(float) * n_embd);
    std::vector<float> c_bank(n_embd, 0.0f), c_bank_out(n_embd, 0.0f);
    Buffer b_cin[3];
    for (auto& b2 : b_cin) {
        b2 = make(sizeof(float) * n_embd);
    }
    Buffer b_cat = make(sizeof(float) * 2 * n_embd);
    Buffer b_ch = make(sizeof(float) * 64);
    Buffer b_cg = make(sizeof(float) * n_embd);
    Buffer b_cf = make(sizeof(float) * n_embd);
    Buffer b_mixf2 = make(sizeof(float) * n_embd);
    std::vector<float> c_cin[3], c_mixf2(n_embd), c_cat(2 * n_embd), c_ch(64), c_cg(n_embd), c_cf(n_embd);
    for (auto& v : c_cin) {
        v.assign(n_embd, 0.0f);
    }

    // a mix with `nq` queries: the kernel reads them from one buffer and writes the outputs the same way
    auto mix_n = [&](const std::vector<const Buffer*>& states, const Buffer& query, Buffer& out, uint32_t nq) {
        std::vector<const Buffer*> bnds = states;
        while (bnds.size() < 6) {
            bnds.push_back(&b_dummy);
        }
        bnds.push_back(&query);
        bnds.push_back(&out);
        bnds.push_back(&b_dummy);
        bnds.push_back(&b_dummy);
        const PushMix p{static_cast<uint32_t>(states.size()), nq, n_embd, 0, eps};
        dev->sequence_dispatch(kn_mix, bnds, &p, sizeof(p), 1);
    };
    // a loop controller: the two rows normed, rank values down, gain and forget up, then the gate
    auto control = [&](const Buffer& cur, const Buffer& message, uint32_t msg_base, const Ctl& c, Buffer& out) {
        const uint32_t push[2] = {n_embd, msg_base};
        dev->sequence_dispatch(kn_cat, {&cur, &message, &b_cat}, push, sizeof(push), 1);
        {
            const PushMatvec pm{c.rank, 2 * n_embd};
            dev->sequence_dispatch(matvec_kernel(kF32, 2 * n_embd), {&c.b_down, &b_cat, &b_ch}, &pm, sizeof(pm),
                                   c.rank);
        }
        {
            const PushMatvec pm{n_embd, c.rank};
            dev->sequence_dispatch(matvec_kernel(kF32, c.rank), {&c.b_gain, &b_ch, &b_cg}, &pm, sizeof(pm), n_embd);
            dev->sequence_dispatch(matvec_kernel(kF32, c.rank), {&c.b_forget, &b_ch, &b_cf}, &pm, sizeof(pm), n_embd);
        }
        dev->sequence_dispatch(kn_gate, {&cur, &message, &b_cg, &b_cf, &out}, push, sizeof(push),
                               (n_embd + 255) / 256);
    };
    auto cpu_control = [&](const std::vector<float>& cur, const float* message, const Ctl& c,
                           std::vector<float>& out) {
        double a = 0.0, bb = 0.0;
        for (uint32_t i = 0; i < n_embd; ++i) {
            a += static_cast<double>(cur[i]) * cur[i];
            bb += static_cast<double>(message[i]) * message[i];
        }
        const float ia = static_cast<float>(1.0 / std::sqrt(a / n_embd + 1e-6));
        const float ib = static_cast<float>(1.0 / std::sqrt(bb / n_embd + 1e-6));
        for (uint32_t i = 0; i < n_embd; ++i) {
            c_cat[i] = cur[i] * ia;
            c_cat[n_embd + i] = message[i] * ib;
        }
        for (uint32_t r = 0; r < c.rank; ++r) {
            c_ch[r] = static_cast<float>(c.down.dot(r, c_cat.data()));
        }
        for (uint32_t r = 0; r < n_embd; ++r) {
            c_cg[r] = static_cast<float>(c.gain.dot(r, c_ch.data()));
            c_cf[r] = static_cast<float>(c.forget.dot(r, c_ch.data()));
        }
        for (uint32_t i = 0; i < n_embd; ++i) {
            out[i] = cur[i] - std::tanh(c_cf[i]) * cur[i] + std::tanh(c_cg[i]) * message[i];
        }
    };

    bool ok = true;
    // a probe of the controller: the lambda the loop uses, on two fixed rows of layer 6
    if (layers > 6) {
        std::vector<float> cur(n_embd), msg(n_embd), out(n_embd);
        for (uint32_t i = 0; i < n_embd; ++i) {
            cur[i] = std::sin(static_cast<float>(i) * 0.01f);
            msg[i] = std::cos(static_cast<float>(i) * 0.013f);
        }
        Buffer bc = upload(cur.data(), sizeof(float) * n_embd);
        Buffer bm = upload(msg.data(), sizeof(float) * n_embd);
        Buffer bo = make(sizeof(float) * n_embd);
        dev->sequence_begin();
        control(bc, bm, 0, stack[6].ctl[0], bo);
        dev->sequence_end();
        std::vector<float> gotc(n_embd), wantc(n_embd);
        bo.download(gotc.data(), sizeof(float) * n_embd);
        cpu_control(cur, msg.data(), stack[6].ctl[0], wantc);
        std::printf("control on a fixed pair: worst relative %.3g  %s\n", worst_relative(gotc, wantc),
                    worst_relative(gotc, wantc) < 1e-5 ? "ok" : "FAILED");
        ok = ok && worst_relative(gotc, wantc) < 1e-5;
    }

    // --- the run
    std::mt19937 rng(20261127);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> inputs(tokens, std::vector<float>(n_embd));
    for (auto& row : inputs) {
        for (float& v : row) {
            v = dist(rng);
        }
    }
    std::vector<float> got(hq > n_embd ? hq : n_embd);
    std::vector<int32_t> got_ids(n_used), want_ids(n_used);
    std::vector<float> got_wts(n_used), want_wts(n_used);

    double worst_att = 0.0, worst_ffn = 0.0, worst_moe = 0.0, worst_end = 0.0, worst_route = 0.0;

    std::vector<float> c_head(n_embd), c_logits_cpu(1), got_logits(1);
    double worst_head = 0.0;
    uint32_t head_argmax_card = 0, head_argmax_cpu = 0;

    for (uint32_t t = 0; t < tokens; ++t) {
        if (have_head) {   // the token's row of the embedding table, normed: the first stream
            dev->sequence_begin();
            const uint32_t id = id_list.empty() ? token_id : id_list[t];
            const PushMatvec pe{id, n_embd};
            dev->sequence_dispatch(kn_embed, {&b_emb_w, &b_r}, &pe, sizeof(pe), 1);
            rms(b_r, b_tok_norm, b_r);
            dev->sequence_end();
            const uint8_t* row = emb_w.bytes.data() + static_cast<size_t>(id) * emb_w.row_bytes;
            for (uint32_t b = 0; b < n_embd / 256; ++b) {
                const uint8_t* block = row + static_cast<size_t>(b) * 144;
                const double d = h2f(static_cast<uint16_t>(block[0] | (block[1] << 8)));
                const double dmin = h2f(static_cast<uint16_t>(block[2] | (block[3] << 8)));
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mn = 0;
                    get_scale_min_k4(j, block + 4, &sc, &mn);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t byte = block[16 + (j / 2) * 32 + l];
                        const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
                        c_r[b * 256 + j * 32 + l] =
                            static_cast<float>(d * sc * q - dmin * mn);
                    }
                }
            }
            cpu_norm(c_r, tok_norm);
            std::printf("position %u: embedding row %u normed\n", t, id);
        } else {
            c_r = inputs[t];
            b_r.upload(c_r.data(), sizeof(float) * n_embd);
        }
        for (auto& v : c_blk) {
            std::fill(v.begin(), v.end(), 0.0f);
        }
        for (auto& b2 : b_blk) {
            zero(b2);
        }

        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& v = visits[vi];
            Layer& L = stack[v.il];
            Slot& S = slots[vi];
            const uint32_t il = v.il;
            const uint32_t pass = v.pass;
            const uint32_t block = il / blk;
            const bool looped = pass > 0;
            const uint32_t nq = L.attn_query[0].empty() ? 0u : (L.swa ? 1u : 3u);
            const uint32_t nkv = L.n_kv * dim;
            const uint32_t nhq = L.n_head * dim;
            const uint32_t nrel = L.n_head * n_rel;

            // ---- a later pass: the banks, the stream restored, and every core layer's four messages
            if (looped && il == core_start) {
                c_bank = c_blk[core_block + 1];
                c_bank_out = c_r;
                c_r = c_blk[core_block];
                b_bank.upload(c_bank.data(), sizeof(float) * n_embd);
                b_bank_out.upload(c_bank_out.data(), sizeof(float) * n_embd);
                b_r.upload(c_r.data(), sizeof(float) * n_embd);
                const std::vector<const Buffer*> banks = {&b_bank, &b_bank_out};
                const std::vector<const float*> cbanks = {c_bank.data(), c_bank_out.data()};
                dev->sequence_begin();
                for (uint32_t k = 0; k < n_core; ++k) {
                    Layer& M = stack[core_start + k];
                    mix_n(banks, M.b_msg_query, b_msg[core_start + k], 4);
                }
                dev->sequence_end();
                for (uint32_t k = 0; k < n_core; ++k) {
                    Layer& M = stack[core_start + k];
                    const float* q = reinterpret_cast<const float*>(M.msg_query.bytes.data());
                    for (uint32_t j = 0; j < 4; ++j) {
                        cpu_mix(cbanks, q + j * n_embd, c_msg[core_start + k].data() + j * n_embd);
                    }
                }
            }

            // ---- the attention's input, its projections, the attention and the router
            dev->sequence_begin();
            if (il == 0) {
                rms(b_r, L.b_norm[0], b_xin[0]);
                c_xin[0] = c_r;
                cpu_norm(c_xin[0], L.norm[0]);
            } else {
                std::vector<const Buffer*> states;
                std::vector<const float*> cstates;
                for (uint32_t b2 = 0; b2 < block; ++b2) {
                    states.push_back(&b_blk[b2]);
                    cstates.push_back(c_blk[b2].data());
                }
                states.push_back(&b_r);
                cstates.push_back(c_r.data());
                for (uint32_t j = 0; j < nq; ++j) {
                    mix(states, L.b_attn_query[j], b_xin[j]);
                    cpu_mix(cstates, L.attn_query[j].data(), c_xin[j].data());
                    if (looped) {   // the pass's message for this input, then the norm
                        control(b_xin[j], b_msg[il], j * n_embd, L.ctl[j], b_cin[j]);
                        cpu_control(c_xin[j], c_msg[il].data() + j * n_embd, L.ctl[j], c_cin[j]);
                        rms(b_cin[j], L.b_norm[j], b_xin[j]);
                        c_xin[j] = c_cin[j];
                        cpu_norm(c_xin[j], L.norm[j]);
                    } else {
                        rms(b_xin[j], L.b_norm[j], b_xin[j]);
                        cpu_norm(c_xin[j], L.norm[j]);
                    }
                }
            }
            mv(L.q, b_xin[0], b_q, 0, nhq);
            mv(L.rel, b_xin[0], b_rr, 0, nrel);
            mv(L.gate, b_xin[0], b_gate, 0, nhq);
            mv(L.k, b_xin[L.swa ? 0 : 1], b_kraw, 0, nkv);
            mv(L.v, b_xin[L.swa ? 0 : 2], b_vraw, 0, nkv);
            mv(L.sink, b_xin[0], b_sink, 0, L.n_head);
            if (!L.swa) {
                mv(L.kdyn, b_xin[1], b_kdyn, 0, nkv);
                mv(L.vdyn, b_xin[2], b_vdyn, 0, nkv);
            }
            const uint32_t ring = L.swa ? window : 0;
            const PushPrep pp{L.n_head, L.n_kv,  dim,   n_rel, taps, t,       ring, 0u, 0u,
                              L.swa ? 0u : 1u, eps, qk_thr, rel_thr, L.swa ? 0.0f : log_alpha, log_floor, conv_norm,
                              conv_norm};
            dev->sequence_dispatch(kn_prep,
                                   {&b_q, &b_rr, &b_kraw, &b_vraw, &L.b_k_conv, &L.b_v_conv, &S.kstate, &S.vstate,
                                    &L.b_q_clip, &L.b_rel_clip, &S.keys, &S.vals, &b_kdyn, &b_vdyn},
                                   &pp, sizeof(pp), L.n_head + 2 * L.n_kv + L.n_head);
            const PushAttn ap{L.n_kv,       dim,           n_rel,          t,
                              L.swa ? window : 0u, L.swa ? window : tokens, rel_extent, 0u,
                              0u,           L.n_head / L.n_kv, 1u,          1.0f / std::sqrt(static_cast<float>(dim))};
            dev->sequence_dispatch(kn_attn, {&b_q, &b_rr, &b_sink, &S.keys, &S.vals, &L.b_rel_bias, &b_att, &b_gate},
                                   &ap, sizeof(ap), L.n_head);
            mv(L.wo, b_att, b_aoraw, 0, n_embd);
            const uint32_t mode = il % blk == 0 ? 1u : 0u;
            conv_add(b_aoraw, S.astate, L.b_a_conv, b_ao, b_r, mode == 1 ? b_blk[block] : b_dummy, mode);
            {
                std::vector<const Buffer*> states;
                std::vector<const float*> cstates;
                for (uint32_t b2 = 0; b2 <= block; ++b2) {
                    states.push_back(&b_blk[b2]);
                    cstates.push_back(c_blk[b2].data());
                }
                states.push_back(&b_r);
                cstates.push_back(c_r.data());
                mix(states, L.b_ffn_query, b_mixf);
                cpu_mix(cstates, L.ffn_query.data(), c_mixf.data());
            }
            if (looped) {   // the FFN's controller, then the norm
                control(b_mixf, b_msg[il], 3 * n_embd, L.ctl[3], b_mixf2);
                cpu_control(c_mixf, c_msg[il].data() + 3 * n_embd, L.ctl[3], c_mixf2);
                rms(b_mixf2, L.b_ffn_norm, b_ffnx);
                c_mixf = c_mixf2;
            } else {
                rms(b_mixf, L.b_ffn_norm, b_ffnx);
            }
            c_ffnx = c_mixf;
            cpu_norm(c_ffnx, L.ffn_norm);
            mv(L.router, b_ffnx, b_logits, 0, n_expert);
            const PushRouter rp{n_expert, n_used, w_scale, 1};
            dev->sequence_dispatch(kn_route, {&b_logits, &L.b_probs_b, &b_ids, &b_wts}, &rp, sizeof(rp), 1);
            dev->sequence_end();

            // ---- the CPU up to the same point
            for (uint32_t r = 0; r < nhq; ++r) c_q[r] = static_cast<float>(L.q.dot(r, c_xin[0].data()));
            for (uint32_t r = 0; r < nrel; ++r) c_rr[r] = static_cast<float>(L.rel.dot(r, c_xin[0].data()));
            for (uint32_t r = 0; r < nhq; ++r) c_gate[r] = static_cast<float>(L.gate.dot(r, c_xin[0].data()));
            for (uint32_t r = 0; r < nkv; ++r) {
                c_kraw[r] = static_cast<float>(L.k.dot(r, c_xin[L.swa ? 0 : 1].data()));
                c_vraw[r] = static_cast<float>(L.v.dot(r, c_xin[L.swa ? 0 : 2].data()));
            }
            for (uint32_t r = 0; r < L.n_head; ++r) c_sink[r] = static_cast<float>(L.sink.dot(r, c_xin[0].data()));
            if (!L.swa) {   // the convolution taps: n_kv heads' of `taps` values each
                for (uint32_t r = 0; r < L.n_kv * taps; ++r) {
                    c_kdyn[r] = static_cast<float>(L.kdyn.dot(r, c_xin[1].data()));
                    c_vdyn[r] = static_cast<float>(L.vdyn.dot(r, c_xin[2].data()));
                }
            }
            // qkv_prep, then the attention: the same formulas as the shaders
            {
                const float log = 1.0f + (L.swa ? 0.0f : log_alpha) *
                                             std::log(std::max(1.0f, static_cast<float>(t + 1) / log_floor));
                for (uint32_t h = 0; h < L.n_head; ++h) {
                    double ss = 0.0;
                    for (uint32_t i = 0; i < dim; ++i) {
                        const double y = static_cast<double>(c_q[h * dim + i]) * L.q_clip[h * dim + i];
                        ss += y * y;
                    }
                    const float f = static_cast<float>(std::min(qk_thr / (std::sqrt(ss) + 1e-6), 1.0)) * log;
                    for (uint32_t i = 0; i < dim; ++i) {
                        c_q[h * dim + i] = c_q[h * dim + i] * L.q_clip[h * dim + i] * f;
                    }
                }
                for (uint32_t h = 0; h < L.n_head; ++h) {
                    double ss = 0.0;
                    for (uint32_t e = 0; e < n_rel; ++e) {
                        const double y = static_cast<double>(c_rr[h * n_rel + e]) * L.rel_clip[h * n_rel + e];
                        ss += y * y;
                    }
                    const float f = static_cast<float>(std::min(rel_thr / (std::sqrt(ss) + 1e-6), 1.0)) * log;
                    for (uint32_t e = 0; e < n_rel; ++e) {
                        c_rr[h * n_rel + e] = c_rr[h * n_rel + e] * L.rel_clip[h * n_rel + e] * f;
                    }
                }
                float* state_k = S.c_kstate.data();
                float* state_v = S.c_vstate.data();
                const uint32_t row = L.swa ? t % window : t;
                for (int which = 0; which < 2; ++which) {
                    const bool is_v = which == 1;
                    std::vector<float>& raw = is_v ? c_vraw : c_kraw;
                    float* state = is_v ? state_v : state_k;
                    const std::vector<float>& cw = is_v ? L.v_conv : L.k_conv;
                    std::vector<float>& cache = is_v ? S.c_vals : S.c_keys;
                    std::vector<float> head(nkv);
                    for (uint32_t c = 0; c < nkv; ++c) {
                        float past[8];
                        for (uint32_t k = 0; k < taps; ++k) {
                            past[k] = k == 0 ? raw[c] : state[(taps - 1 - k) * nkv + c];
                        }
                        double s = 0.0;
                        for (uint32_t j = 0; j < taps; ++j) {
                            s += static_cast<double>(past[taps - 1 - j]) * cw[static_cast<size_t>(c) * taps + j];
                        }
                        if (!L.swa) {
                            const uint32_t head_idx = c / dim;
                            const std::vector<float>& d = is_v ? c_vdyn : c_kdyn;
                            for (uint32_t lag = 0; lag < taps; ++lag) {
                                s += static_cast<double>(past[lag]) * d[head_idx * taps + lag];
                            }
                        }
                        head[c] = static_cast<float>((past[0] + s) * conv_norm);
                        for (uint32_t k = 0; k + 2 < taps; ++k) {
                            state[k * nkv + c] = state[(k + 1) * nkv + c];
                        }
                        state[(taps - 2) * nkv + c] = raw[c];
                    }
                    for (uint32_t h = 0; h < L.n_kv; ++h) {
                        double ss = 0.0;
                        for (uint32_t i = 0; i < dim; ++i) {
                            ss += static_cast<double>(head[h * dim + i]) * head[h * dim + i];
                        }
                        const float f = is_v ? static_cast<float>(1.0 / std::sqrt(ss / dim + eps))
                                             : static_cast<float>(std::min(qk_thr / (std::sqrt(ss) + 1e-6), 1.0));
                        for (uint32_t i = 0; i < dim; ++i) {
                            cache[static_cast<size_t>(row) * nkv + h * dim + i] = head[h * dim + i] * f;
                        }
                    }
                }
                const uint32_t lo = L.swa && t + 1 > window ? t + 1 - window : 0;
                const uint32_t nk = t - lo + 1;
                std::vector<double> score(nk);
                for (uint32_t h = 0; h < L.n_head; ++h) {
                    const uint32_t kvh = h / (L.n_head / L.n_kv);
                    double mx = -1.0e30;
                    for (uint32_t i = 0; i < nk; ++i) {
                        const uint32_t j = lo + i;
                        const uint32_t crow = L.swa ? j % window : j;
                        double dot = 0.0;
                        for (uint32_t c = 0; c < dim; ++c) {
                            dot += static_cast<double>(c_q[h * dim + c]) *
                                   S.c_keys[static_cast<size_t>(crow) * nkv + kvh * dim + c];
                        }
                        double bias = 0.0;
                        const uint32_t dd = t - j;
                        if (dd < rel_extent) {
                            for (uint32_t e = 0; e < n_rel; ++e) {
                                bias += static_cast<double>(c_rr[h * n_rel + e]) * L.rel_bias[dd * n_rel + e];
                            }
                        }
                        score[i] = dot / std::sqrt(static_cast<double>(dim)) + bias - c_sink[h];
                        mx = std::max(mx, score[i]);
                    }
                    double sum = 0.0;
                    for (uint32_t i = 0; i < nk; ++i) {
                        score[i] = std::exp(score[i] - mx);
                        sum += score[i];
                    }
                    for (uint32_t c = 0; c < dim; ++c) {
                        double acc = 0.0;
                        for (uint32_t i = 0; i < nk; ++i) {
                            const uint32_t crow = L.swa ? (lo + i) % window : lo + i;
                            acc += score[i] / sum * S.c_vals[static_cast<size_t>(crow) * nkv + kvh * dim + c];
                        }
                        acc *= 1.0 / (1.0 + std::exp(-static_cast<double>(c_gate[h * dim + c])));
                        c_att[h * dim + c] = static_cast<float>(acc);
                    }
                }
            }
            for (uint32_t r = 0; r < n_embd; ++r) c_aoraw[r] = static_cast<float>(L.wo.dot(r, c_att.data()));
            cpu_conv_add(c_aoraw.data(), S.c_astate.data(), L.a_conv, c_ao.data(), c_r.data(),
                         mode == 1 ? c_blk[block].data() : nullptr, mode, n_embd);
            {
                std::vector<const float*> cstates;
                for (uint32_t b2 = 0; b2 <= block; ++b2) {
                    cstates.push_back(c_blk[b2].data());
                }
                cstates.push_back(c_r.data());
                cpu_mix(cstates, L.ffn_query.data(), c_mixf.data());
            }
            const std::vector<float> c_mixf_pre = c_mixf;
            if (looped) {
                cpu_control(c_mixf, c_msg[il].data() + 3 * n_embd, L.ctl[3], c_mixf2);
                c_mixf = c_mixf2;
            }
            c_ffnx = c_mixf;
            cpu_norm(c_ffnx, L.ffn_norm);
            if (std::getenv("STRATA_VK_DEBUG") != nullptr && il == 6 && pass == 1) {
                std::vector<float> d(n_embd);
                b_mixf.download(d.data(), sizeof(float) * n_embd);
                const double em = worst_relative(d, c_mixf_pre);
                b_mixf2.download(d.data(), sizeof(float) * n_embd);
                const double ec = worst_relative(d, c_mixf2);
                b_ffnx.download(d.data(), sizeof(float) * n_embd);
                std::printf("  ffn mix %.3g, control %.3g, normed %.3g\n", em, ec, worst_relative(d, c_ffnx));
            }
            for (uint32_t r = 0; r < n_expert; ++r) {
                c_logits[r] = static_cast<float>(L.router.dot(r, c_ffnx.data()));
            }
            cpu_route(c_logits, L.probs_b, want_ids, want_wts);
            b_ids.download(got_ids.data(), sizeof(int32_t) * n_used);
            b_wts.download(got_wts.data(), sizeof(float) * n_used);
            const bool route_ok = got_ids == want_ids;
            double route_diff = 0.0;
            for (uint32_t k = 0; k < n_used; ++k) {
                route_diff = std::max(route_diff, std::fabs(got_wts[k] - want_wts[k]) /
                                                      std::max(1.0, static_cast<double>(std::fabs(want_wts[k]))));
            }
            worst_route = std::max(worst_route, route_diff);
            if (!route_ok) {
                std::fprintf(stderr, "token %u layer %u pass %u: the router picked different experts\n", t, il, pass);
                ok = false;
            }

            // ---- the experts' slices, read from the file, then the experts and the FFN tail on the card
            std::vector<std::vector<uint8_t>> gu_slice(n_used), d_slice(n_used);
            for (uint32_t e = 0; e < n_used; ++e) {
                const uint32_t id = static_cast<uint32_t>(got_ids[e]);
                gu_slice[e] = L.gu.rows_at(id * 2 * n_ff, 2 * n_ff);
                d_slice[e] = L.down.rows_at(id * n_embd, n_embd);
                const size_t gb = static_cast<size_t>(n_ff) * L.gu.row_bytes;
                b_egate[e].upload(gu_slice[e].data(), gb);
                b_eup[e].upload(gu_slice[e].data() + gb, gb);
                b_edown[e].upload(d_slice[e].data(), static_cast<size_t>(n_embd) * L.down.row_bytes);
            }
            dev->sequence_begin();
            for (uint32_t e = 0; e < n_used; ++e) {
                mv_buf(b_egate[e], L.gu.kind, n_embd, b_ffnx, b_g, 0, n_ff, 0, e * n_ff);
                mv_buf(b_eup[e], L.gu.kind, n_embd, b_ffnx, b_u, 0, n_ff, 0, e * n_ff);
            }
            {
                const PushSitu ps{n_used * n_ff, situ_beta, situ_lb};
                dev->sequence_dispatch(kn_situ, {&b_g, &b_u, &b_h}, &ps, sizeof(ps), (n_used * n_ff + 255) / 256);
            }
            for (uint32_t e = 0; e < n_used; ++e) {
                mv_buf(b_edown[e], L.down.kind, n_ff, b_h, b_y, 0, n_embd, e * n_ff, e * n_embd);
            }
            {
                const PushMoeSum ps{n_embd, n_used};
                dev->sequence_dispatch(kn_sum, {&b_y, &b_wts, &b_moe}, &ps, sizeof(ps), (n_embd + 255) / 256);
            }
            conv_add(b_moe, S.fstate, L.b_f_conv, b_ao, b_r, b_dummy, 0);
            dev->sequence_end();

            // ---- the CPU: the experts and the FFN tail
            for (uint32_t e = 0; e < n_used; ++e) {
                for (uint32_t r = 0; r < n_ff; ++r) {
                    c_g[e * n_ff + r] = static_cast<float>(L.gu.dot_in(gu_slice[e], r, c_ffnx.data()));
                    c_u[e * n_ff + r] = static_cast<float>(L.gu.dot_in(gu_slice[e], n_ff + r, c_ffnx.data()));
                }
                for (uint32_t r = 0; r < n_ff; ++r) {
                    const float g = c_g[e * n_ff + r];
                    float u = c_u[e * n_ff + r];
                    if (situ_lb > 0.0f) {
                        u = situ_lb * std::tanh(u / situ_lb);
                    }
                    c_h[e * n_ff + r] = static_cast<float>(situ_beta * std::tanh(g / situ_beta) /
                                                           (1.0 + std::exp(-static_cast<double>(g))) * u);
                }
                for (uint32_t r = 0; r < n_embd; ++r) {
                    c_y[e * n_embd + r] =
                        static_cast<float>(L.down.dot_in(d_slice[e], r, c_h.data(), e * n_ff));
                }
            }
            for (uint32_t i = 0; i < n_embd; ++i) {
                double s = 0.0;
                for (uint32_t e = 0; e < n_used; ++e) {
                    s += static_cast<double>(want_wts[e]) * c_y[e * n_embd + i];
                }
                c_moe[i] = static_cast<float>(s);
            }
            cpu_conv_add(c_moe.data(), S.c_fstate.data(), L.f_conv, c_ao.data(), c_r.data(), nullptr, 0, n_embd);

            // ---- compare this visit
            b_att.download(got.data(), sizeof(float) * nhq);
            const double e_att = worst_relative(got, c_att);
            worst_att = std::max(worst_att, e_att);
            b_ffnx.download(got.data(), sizeof(float) * n_embd);
            const double e_ffn = worst_relative(got, c_ffnx);
            worst_ffn = std::max(worst_ffn, e_ffn);
            b_moe.download(got.data(), sizeof(float) * n_embd);
            const double e_moe = worst_relative(got, c_moe);
            worst_moe = std::max(worst_moe, e_moe);
            b_r.download(got.data(), sizeof(float) * n_embd);
            const double end = worst_relative(got, c_r);
            worst_end = std::max(worst_end, end);
        }
        std::printf("token %u: %zu visits, worst attention %.3g, FFN input %.3g, experts %.3g, stream %.3g\n", t,
                    visits.size(), worst_att, worst_ffn, worst_moe, worst_end);

        if (have_head) {   // the output mix, the norm, the vocabulary, the soft cap
            const std::vector<const Buffer*> streams = {&b_blk[0], &b_blk[1], &b_blk[2], &b_blk[3], &b_r};
            dev->sequence_begin();
            mix(streams, b_out_query, b_head_h);
            rms(b_head_h, b_out_norm, b_head_h);
            {
                const PushMatvec pm{vocab, n_embd};
                dev->sequence_dispatch(matvec_kernel(kQ6_K, n_embd), {&b_out_w, &b_head_h, &b_logits_full}, &pm,
                                       sizeof(pm), vocab);
            }
            {
                const PushSoftcap pc{vocab, softcap};
                dev->sequence_dispatch(kn_cap, {&b_logits_full, &b_capped}, &pc, sizeof(pc), (vocab + 255) / 256);
            }
            dev->sequence_end();
            const std::vector<const float*> cstreams = {c_blk[0].data(), c_blk[1].data(), c_blk[2].data(),
                                                        c_blk[3].data(), c_r.data()};
            cpu_mix(cstreams, out_query.data(), c_head.data());
            cpu_norm(c_head, out_norm);
            c_logits_cpu.assign(vocab, 0.0f);
            double top = -1.0e30;
            for (uint32_t r = 0; r < vocab; ++r) {
                const float v = softcap * std::tanh(static_cast<float>(out_w.dot(r, c_head.data())) / softcap);
                c_logits_cpu[r] = v;
                if (v > top) {
                    top = v;
                    head_argmax_cpu = r;
                }
            }
            got_logits.assign(vocab, 0.0f);
            b_capped.download(got_logits.data(), sizeof(float) * vocab);
            worst_head = worst_relative(got_logits, c_logits_cpu);
            double top_card = -1.0e30;
            head_argmax_card = 0;
            for (uint32_t r = 0; r < vocab; ++r) {
                if (got_logits[r] > top_card) {
                    top_card = got_logits[r];
                    head_argmax_card = r;
                }
            }
            std::printf("head: logits %u rows, worst relative %.3g, argmax card %u (%.6f) cpu %u (%.6f)  %s\n", vocab,
                        worst_head, head_argmax_card, top_card, head_argmax_cpu, top,
                        head_argmax_card == head_argmax_cpu && worst_head < 1e-4 ? "ok" : "FAILED");
            ok = ok && head_argmax_card == head_argmax_cpu && worst_head < 1e-4;
        }
    }

    // --- the loop's controllers: the core's layers, all four of them (q, k, v, ffn), on a random pair of rows
    double worst_ctl = 0.0;
    bool ctl_ok = true;
    {
        const uint32_t core_start = 6, core_end = 18;
        int tested = 0;
        try {
            for (uint32_t il = core_start; il < core_end; ++il) {
                const std::string b = "blk." + std::to_string(il) + ".";
                const char* names[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
                for (int c = 0; c < 4; ++c) {
                    const std::string p2 = b + names[c] + "_";
                    Mat gain = mat(p2 + "gain.weight", n_embd, 64);
                    Mat forget = mat(p2 + "forget.weight", n_embd, 64);
                    Mat down = mat(p2 + "down.weight", 64, 2 * n_embd);
                    const uint32_t rank = static_cast<uint32_t>(down.rows);
                    Buffer bg = upload(gain.bytes.data(), gain.bytes.size());
                    Buffer bf = upload(forget.bytes.data(), forget.bytes.size());
                    Buffer bd = upload(down.bytes.data(), down.bytes.size());
                    std::vector<float> cur(n_embd), msg(n_embd);
                    for (uint32_t i = 0; i < n_embd; ++i) {
                        cur[i] = dist(rng);
                        msg[i] = dist(rng);
                    }
                    Buffer bcur = upload(cur.data(), sizeof(float) * n_embd);
                    Buffer bmsg = upload(msg.data(), sizeof(float) * n_embd);
                    Buffer bcat = make(sizeof(float) * 2 * n_embd);
                    Buffer bch = make(sizeof(float) * rank);
                    Buffer bgain = make(sizeof(float) * n_embd);
                    Buffer bforget = make(sizeof(float) * n_embd);
                    Buffer bout = make(sizeof(float) * n_embd);
                    dev->sequence_begin();
                    const uint32_t cpush[2] = {n_embd, 0};
                    dev->sequence_dispatch(kn_cat, {&bcur, &bmsg, &bcat}, cpush, sizeof(cpush), 1);
                    {
                        const PushMatvec pm{rank, 2 * n_embd};
                        dev->sequence_dispatch(matvec_kernel(kF32, 2 * n_embd), {&bd, &bcat, &bch}, &pm, sizeof(pm),
                                               rank);
                    }
                    {
                        const PushMatvec pm{n_embd, rank};
                        dev->sequence_dispatch(matvec_kernel(kF32, rank), {&bg, &bch, &bgain}, &pm, sizeof(pm), n_embd);
                        dev->sequence_dispatch(matvec_kernel(kF32, rank), {&bf, &bch, &bforget}, &pm, sizeof(pm),
                                               n_embd);
                    }
                    dev->sequence_dispatch(kn_gate, {&bcur, &bmsg, &bgain, &bforget, &bout}, cpush, sizeof(cpush),
                                           (n_embd + 255) / 256);
                    dev->sequence_end();
                    std::vector<float> gotout(n_embd), want(n_embd), cat(2 * n_embd), ch(rank), g(n_embd), f(n_embd);
                    bout.download(gotout.data(), sizeof(float) * n_embd);
                    double a = 0.0, bb = 0.0;
                    for (uint32_t i = 0; i < n_embd; ++i) {
                        a += static_cast<double>(cur[i]) * cur[i];
                        bb += static_cast<double>(msg[i]) * msg[i];
                    }
                    const float ia = static_cast<float>(1.0 / std::sqrt(a / n_embd + 1e-6));
                    const float ib = static_cast<float>(1.0 / std::sqrt(bb / n_embd + 1e-6));
                    for (uint32_t i = 0; i < n_embd; ++i) {
                        cat[i] = cur[i] * ia;
                        cat[n_embd + i] = msg[i] * ib;
                    }
                    for (uint32_t r = 0; r < rank; ++r) ch[r] = static_cast<float>(down.dot(r, cat.data()));
                    for (uint32_t r = 0; r < n_embd; ++r) {
                        g[r] = static_cast<float>(gain.dot(r, ch.data()));
                        f[r] = static_cast<float>(forget.dot(r, ch.data()));
                    }
                    for (uint32_t i = 0; i < n_embd; ++i) {
                        want[i] = cur[i] - std::tanh(f[i]) * cur[i] + std::tanh(g[i]) * msg[i];
                    }
                    const double e = worst_relative(gotout, want);
                    worst_ctl = std::max(worst_ctl, e);
                    ctl_ok = ctl_ok && e < 1e-4;
                    ++tested;
                }
            }
        } catch (const std::exception& error) {
            std::printf("controllers: %s\n", error.what());
            ctl_ok = false;
        }
        std::printf("loop controllers: %d tested (layers 6..17, q/k/v/ffn), worst relative %.3g  %s\n", tested,
                    worst_ctl, ctl_ok ? "ok" : "FAILED");
        ok = ok && ctl_ok;
    }

    const bool pass = ok && worst_att < 5e-4 && worst_ffn < 5e-4 && worst_moe < 1e-3 && worst_end < 1e-3 &&
                      worst_route < 1e-3;
    std::printf("%u layers, %u tokens: worst attention %.3g, FFN input %.3g, experts %.3g, stream %.3g, router "
                "weights %.3g  %s\n",
                layers, tokens, worst_att, worst_ffn, worst_moe, worst_end, worst_route, pass ? "ok" : "FAILED");
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
