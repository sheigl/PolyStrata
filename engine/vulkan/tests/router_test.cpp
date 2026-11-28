// router_test.cpp - every layer's expert router from a real Inkling GGUF, on the card.
//
//   strata_vulkan_router_test --model MODEL.gguf [--device N]
//
// Each layer's F32 [2304, 128] gate_inp is multiplied by a deterministic input; the logits are checked against the
// CPU, then the top-8 pick is checked against the engine's route_by(): sigmoid, plus exp_probs_b.bias for the pick,
// the eight largest, the bare sigmoids normalized and scaled by expert_weights_scale.  A model file is needed, so
// this is run by hand.
#include "gguf.hpp"
#include "runtime.hpp"

#include "matvec_f32.h"
#include "router_topk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::vk::Buffer;
using strata::vk::Device;
using strata::vk::gguf::File;
using strata::vk::gguf::Tensor;
using strata::vk::gguf::Type;

struct PushMatvec {
    uint32_t rows;
    uint32_t k;
    uint32_t row0 = 0;    // the first row of the weight buffer (an expert's slice)
    uint32_t x_base = 0;  // the first value of the input vector
    uint32_t y_base = 0;  // where this dispatch's rows start in the output
};
struct PushRouter {
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    uint32_t has_bias;
};

struct Route {
    std::vector<int32_t> ids;
    std::vector<float> weights;
};

// The engine's route_by(): sigmoid gates, the pick by gate + bias, weights from the bare gates.
Route route_cpu(const std::vector<float>& logits, const std::vector<float>& bias, uint32_t n_used, float scale) {
    const size_t n = logits.size();
    std::vector<float> probs(n);
    std::vector<float> pick(n);
    for (size_t e = 0; e < n; ++e) {
        probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[e];
    }
    Route route;
    route.ids.resize(n_used);
    route.weights.resize(n_used);
    float sum = 0.0f;
    for (uint32_t k = 0; k < n_used; ++k) {
        size_t best = 0;
        for (size_t e = 1; e < n; ++e) {
            if (pick[e] > pick[best]) {
                best = e;
            }
        }
        pick[best] = -1e38f;
        route.ids[k] = static_cast<int32_t>(best);
        route.weights[k] = probs[best];
        sum += probs[best];
    }
    for (uint32_t k = 0; k < n_used; ++k) {
        route.weights[k] = route.weights[k] / (sum + 1e-20f) * scale;
    }
    return route;
}

bool matches(const Route& got, const Route& want, double* worst_weight) {
    if (got.ids.size() != want.ids.size()) {
        return false;
    }
    bool ok = true;
    for (size_t k = 0; k < got.ids.size(); ++k) {
        if (got.ids[k] != want.ids[k]) {
            ok = false;
        }
        const double rel = static_cast<double>(std::fabs(got.weights[k] - want.weights[k])) /
                           std::max(1.0, static_cast<double>(std::fabs(want.weights[k])));
        *worst_weight = std::max(*worst_weight, rel);
        if (!(std::fabs(got.weights[k] - want.weights[k]) <= 3e-6 * std::max(1.0f, std::fabs(want.weights[k])))) {
            ok = false;
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int device_index = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s --model MODEL.gguf [--device N]\n", argv[0]);
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf [--device N]\n", argv[0]);
        return 2;
    }

    std::unique_ptr<File> file;
    try {
        file = File::open(model);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    const std::string arch = file->architecture();
    const uint32_t n_expert = static_cast<uint32_t>(file->meta_u64(arch + ".expert_count", 128));
    const uint32_t n_used = static_cast<uint32_t>(file->meta_u64(arch + ".expert_used_count", 8));
    const float scale = file->meta_f32(arch + ".expert_weights_scale", 0.0f);
    const uint32_t layers = static_cast<uint32_t>(file->block_count());
    std::printf("model: %s, %u layers, %u experts, top %u, expert_weights_scale %.3g\n", arch.c_str(), layers,
                n_expert, n_used, scale);
    if (n_expert == 0 || n_expert > 128 || n_used == 0 || n_used > n_expert) {
        std::fprintf(stderr, "the router kernel takes up to 128 experts and a top-k inside them\n");
        return 1;
    }

    std::unique_ptr<Device> device;
    try {
        device = Device::create(device_index);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
        return 77;
    }
    std::printf("device: %s\n", device->name().c_str());

    auto matvec = device->create_kernel(matvec_f32_spv, sizeof(matvec_f32_spv) / sizeof(uint32_t), 3,
                                        sizeof(PushMatvec));
    auto router = device->create_kernel(router_topk_spv, sizeof(router_topk_spv) / sizeof(uint32_t), 4,
                                        sizeof(PushRouter));

    bool ok = true;
    double worst_logit = 0.0;
    double worst_weight = 0.0;
    uint32_t tested = 0;
    for (uint32_t il = 0; il < layers; ++il) {
        const std::string gate_name = "blk." + std::to_string(il) + ".ffn_gate_inp.weight";
        const std::string bias_name = "blk." + std::to_string(il) + ".exp_probs_b.bias";
        const Tensor* gate = file->find(gate_name);
        const Tensor* bias = file->find(bias_name);
        if (gate == nullptr || bias == nullptr) {
            std::fprintf(stderr, "layer %u: %s or %s is missing\n", il, gate_name.c_str(), bias_name.c_str());
            ok = false;
            continue;
        }
        if (gate->type != Type::F32 || gate->dims.size() != 2 || gate->dims[1] != n_expert ||
            bias->type != Type::F32 || bias->dims.size() != 1 || bias->dims[0] != n_expert) {
            std::fprintf(stderr, "layer %u: router tensors have unexpected types or shapes\n", il);
            ok = false;
            continue;
        }
        const uint32_t k = static_cast<uint32_t>(gate->dims[0]);
        std::vector<float> weights(static_cast<size_t>(n_expert) * k);
        const auto gate_bytes = file->read(*gate);
        std::memcpy(weights.data(), gate_bytes.data(), std::min(gate_bytes.size(), weights.size() * sizeof(float)));
        std::vector<float> bias_values(n_expert);
        const auto bias_bytes = file->read(*bias);
        std::memcpy(bias_values.data(), bias_bytes.data(), std::min(bias_bytes.size(), bias_values.size() * sizeof(float)));

        std::mt19937 rng(1000 + il);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(k);
        for (float& v : x) {
            v = dist(rng);
        }

        Buffer bw = device->create_buffer(sizeof(float) * weights.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bx = device->create_buffer(sizeof(float) * k, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer blo = device->create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bb = device->create_buffer(sizeof(float) * n_expert, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bi = device->create_buffer(sizeof(int32_t) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        Buffer bwt = device->create_buffer(sizeof(float) * n_used, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bw.upload(weights.data(), sizeof(float) * weights.size());
        bx.upload(x.data(), sizeof(float) * k);
        bb.upload(bias_values.data(), sizeof(float) * n_expert);

        const PushMatvec mp{n_expert, k};
        device->dispatch(matvec, {&bw, &bx, &blo}, &mp, sizeof(mp), n_expert);
        std::vector<float> logits(n_expert);
        blo.download(logits.data(), sizeof(float) * n_expert);

        std::vector<float> want_logits(n_expert);
        for (uint32_t e = 0; e < n_expert; ++e) {
            double sum = 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                sum += static_cast<double>(weights[static_cast<size_t>(e) * k + i]) * x[i];
            }
            want_logits[e] = static_cast<float>(sum);
            worst_logit = std::max(worst_logit,
                                   std::fabs(logits[e] - sum) / std::max(1.0, std::fabs(sum)));
        }

        const PushRouter rp{n_expert, n_used, scale, 1};
        device->dispatch(router, {&blo, &bb, &bi, &bwt}, &rp, sizeof(rp), 1);
        Route got;
        got.ids.resize(n_used);
        got.weights.resize(n_used);
        bi.download(got.ids.data(), sizeof(int32_t) * n_used);
        bwt.download(got.weights.data(), sizeof(float) * n_used);

        const Route want = route_cpu(want_logits, bias_values, n_used, scale);
        if (!matches(got, want, &worst_weight)) {
            std::fprintf(stderr, "layer %u: router differs\n", il);
            ok = false;
        }
        if (il == 0) {
            std::printf("layer 0 picks:");
            for (uint32_t kk = 0; kk < n_used; ++kk) {
                std::printf(" %d(%.4f)", got.ids[kk], got.weights[kk]);
            }
            std::printf("\n");
        }
        ++tested;

        if (il == 0) {
            for (int i = 0; i < 10; ++i) {
                device->dispatch(matvec, {&bw, &bx, &blo}, &mp, sizeof(mp), n_expert);
            }
            constexpr uint32_t repeat = 100;
            double ms = device->dispatch_repeat(matvec, {&bw, &bx, &blo}, &mp, sizeof(mp), n_expert, 1, 1, repeat);
            const bool timed = ms >= 0.0;
            const double per = ms / repeat;
            const double bytes = static_cast<double>(gate->bytes + sizeof(float) * (k + n_expert));
            std::printf("layer 0 router matvec: %.3f ms (%s), %.1f GB/s, %.0f tokens/s\n", per,
                        timed ? "GPU timestamps" : "host clock", bytes / (per * 1.0e6), 1000.0 / per);
        }
    }

    std::printf("tested %u/%u layers: worst logit relative %.3g, worst weight relative %.3g\n", tested, layers,
                worst_logit, worst_weight);
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
