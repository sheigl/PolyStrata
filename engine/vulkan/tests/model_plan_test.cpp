// model_plan_test.cpp - the loop and shape plan read from a real Inkling GGUF, without a GPU.
//
//   strata_vulkan_plan_test --model MODEL.gguf
//
// It prints the 24-as-48 visit plan, the full and window slots, the head counts, the expert count and the
// attention's constants, and checks the counts against the file's metadata.  No tensor is read, and no card is
// needed.
#include "gguf.hpp"
#include "loop.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

bool check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
    }
    return ok;
}

uint32_t first_of(const std::vector<uint64_t>& values, uint32_t fallback) {
    return values.empty() ? fallback : static_cast<uint32_t>(values[0]);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s --model MODEL.gguf\n", argv[0]);
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf\n", argv[0]);
        return 2;
    }

    std::unique_ptr<strata::vk::gguf::File> file;
    try {
        file = strata::vk::gguf::File::open(model);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    const std::string arch = file->architecture() + ".";
    const uint32_t layers = static_cast<uint32_t>(file->block_count());
    const uint32_t n_head = first_of(file->meta_array(arch + "attention.head_count"), 0);
    const uint32_t n_head_kv = first_of(file->meta_array(arch + "attention.head_count_kv"), 0);
    const uint32_t head_dim = static_cast<uint32_t>(file->meta_u64(arch + "attention.key_length", 0));
    const uint32_t window = static_cast<uint32_t>(file->meta_u64(arch + "attention.sliding_window", 0));
    const uint32_t rel = static_cast<uint32_t>(file->meta_u64(arch + "attention.relative_length", 0));
    const uint32_t taps = static_cast<uint32_t>(file->meta_u64(arch + "shortconv.l_cache", 0));
    const uint32_t experts = static_cast<uint32_t>(file->meta_u64(arch + "expert_count", 0));
    const uint32_t used = static_cast<uint32_t>(file->meta_u64(arch + "expert_used_count", 0));

    std::printf("model: %s, %u physical layers, %u query heads, %u KV heads of %u, window %u, %u relative values\n",
                file->architecture().c_str(), layers, n_head, n_head_kv, head_dim, window, rel);
    std::printf("       %u experts, top %u, %u convolution taps, expert_weights_scale %.3g, logit softcap %.3g\n",
                experts, used, taps, file->meta_f32(arch + "expert_weights_scale", 0.0f),
                file->meta_f32(arch + "final_logit_softcapping", 0.0f));

    bool ok = true;
    try {
        const auto plan = strata::vk::LoopPlan::from_file(*file);
        std::printf("loop: %s, %zu visits, %u window and %u full\n", strata::vk::describe(plan).c_str(),
                    plan.visits().size(), plan.window_visits(), plan.full_visits());
        std::printf("full layers:");
        for (uint32_t il = 0; il < layers; ++il) {
            if (!plan.window_pattern()[il]) {
                std::printf(" %u", il);
            }
        }
        std::printf("\n");
        ok = check(plan.visits().size() == 48, "48 visits") && ok;
        ok = check(plan.window_visits() == 40, "40 window visits") && ok;
        ok = check(plan.full_visits() == 8, "8 full visits") && ok;
        std::vector<uint32_t> uses(layers, 0);
        for (const auto& visit : plan.visits()) {
            ++uses[visit.layer];
        }
        bool core_three = true;
        for (uint32_t il = 0; il < layers; ++il) {
            const bool in_core = il >= plan.loop_start() && il < plan.loop_end();
            core_three = core_three && uses[il] == (in_core ? plan.passes() : 1u);
        }
        ok = check(core_three, "the core's layers run once per pass and no other layer repeats") && ok;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "loop: %s\n", error.what());
        ok = false;
    }

    const uint64_t key_values = static_cast<uint64_t>(n_head_kv) * head_dim;
    std::printf("KV row: %llu values (%.1f KiB in fp32, %.1f KiB in fp16), keys or values\n",
                static_cast<unsigned long long>(key_values), key_values * 4.0 / 1024.0, key_values * 2.0 / 1024.0);
    std::printf("one full slot at 32K: %.1f MiB fp16 for keys and values; one window slot: %.1f MiB\n",
                2.0 * key_values * 2.0 * 32768 / (1024.0 * 1024.0),
                2.0 * key_values * 2.0 * window / (1024.0 * 1024.0));
    std::printf("the 48 slots at 32K: %.0f MiB fp16 for keys and values\n",
                (8.0 * 2.0 * key_values * 2.0 * 32768 + 40.0 * 2.0 * key_values * 2.0 * window) / (1024.0 * 1024.0));
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
