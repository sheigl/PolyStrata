// gemma4_run.cpp - strata_vulkan_gemma4_run: Gemma 4 26B-A4B on the Vulkan port, a prompt in and text out.
//
//   strata_vulkan_gemma4_run --model MODEL.gguf [--prompt "text" | --prompt-file FILE | --tokens id,id,...]
//                            [-n 32] [--temp 0.8] [--top-k 40] [--top-p 0.95] [--min-p 0] [--seed N]
//                            [--ctx 2048] [--device N] [--ignore-eos]
//                            [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N]
//                            [--dump-text FILE] [--dump-ids FILE] [--dump-top K] [--stats]
//                            [--dump-router FILE] [--dump-logits-bin FILE] [--force-expert L:S:E[@POS]]
//
// The expert flags are S6's two switches: `--expert-ram on` (the default) reads the 14.1 GiB of routed experts into
// host memory at load, with `--expert-ram-gb` (default 32) as the limit; `--expert-vram-mib` sets the per-layer device
// cache's budget where 0, the default, works it out from the card.  `--expert-ram off` and a budget too small for a
// layer's eight picks both keep the S5 path, and every combination produces the same text.
//
// The last three are diagnostics for the S4 finding VK4-S4-4 (plan §9): nothing in the default path touches them.
// `--dump-logits-bin` appends one record per forward (int32 pos, int32 token, then the softcapped logits as f32);
// `--dump-router` appends the router's eight picks, their weights and all 128 scores per layer and position; and
// `--force-expert` replaces one slot's expert before the slices are read, at one position or at every position.
//
// `--temp 0` is llama.cpp's `--temp 0`: the greedy argmax, which is what tools/golden_check.py diffs byte for byte
// against llama.cpp's CPU run of the same prompt.  The prompt is prefilled one token at a time (no batched GEMM yet),
// so a long prompt is slow; the last prompt position is the only one whose logits are downloaded.
//
// stdout carries the generated text and nothing else, so `--dump-text` and a plain redirect agree; every diagnostic
// (the banner, the timings, a warning) goes to stderr.
//
// Positions: prompt + generated must fit `--ctx`, and generation stops when the position reaches it.  A full layer's
// KV cache holds exactly `--ctx` rows; overflowing it is refused, not tolerated.
#include "gemma4_model.hpp"
#include "gemma4_tokenizer.hpp"
#include "gguf.hpp"
#include "runtime.hpp"
#include "sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::vk::Device;
using strata::vk::Gemma4Model;
using strata::vk::Gemma4Params;
using strata::vk::Gemma4RouteForce;
using strata::vk::Gemma4Tokenizer;
using strata::vk::Sampler;
using strata::vk::SamplerConfig;
using strata::vk::gguf::File;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_path;
    std::string prompt = "Hello";
    std::string prompt_file;
    std::string dump_text, dump_ids;
    std::vector<int32_t> ids_in;
    int32_t generate = 32;
    float temp = 0.8f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.0f;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    uint32_t ctx = 2048;
    int device_index = -1;
    uint32_t dump_top = 0;
    bool ignore_eos = false;
    bool stats = false;
    Gemma4Params params;

    const char* usage =
        "usage: %s --model MODEL.gguf [--prompt text | --prompt-file FILE | --tokens id,id,...] [-n N]\n"
        "          [--temp T] [--top-k K] [--top-p P] [--min-p M] [--seed N] [--ctx N] [--device N]\n"
        "          [--ignore-eos] [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N]\n"
        "          [--dump-text FILE] [--dump-ids FILE] [--dump-top K] [--stats]\n"
        "          [--dump-router FILE] [--dump-logits-bin FILE] [--force-expert LAYER:SLOT:EXPERT]\n";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = value("--model");
        } else if (a == "--prompt") {
            prompt = value("--prompt");
        } else if (a == "--prompt-file") {
            prompt_file = value("--prompt-file");
        } else if (a == "-n" || a == "--tokens-out") {
            generate = static_cast<int32_t>(std::strtol(value("-n"), nullptr, 10));
        } else if (a == "--temp") {
            temp = std::strtof(value("--temp"), nullptr);
        } else if (a == "--top-k") {
            top_k = static_cast<int32_t>(std::strtol(value("--top-k"), nullptr, 10));
        } else if (a == "--top-p") {
            top_p = std::strtof(value("--top-p"), nullptr);
        } else if (a == "--min-p") {
            min_p = std::strtof(value("--min-p"), nullptr);
        } else if (a == "--seed") {
            seed = std::strtoull(value("--seed"), nullptr, 10);
        } else if (a == "--ctx") {
            ctx = static_cast<uint32_t>(std::strtoul(value("--ctx"), nullptr, 10));
        } else if (a == "--device") {
            device_index = std::atoi(value("--device"));
        } else if (a == "--tokens") {
            const char* s = value("--tokens");
            char* end = nullptr;
            for (;;) {
                const long v = std::strtol(s, &end, 10);
                if (end == s) {
                    std::fprintf(stderr, "--tokens wants ids separated by commas\n");
                    return 2;
                }
                ids_in.push_back(static_cast<int32_t>(v));
                if (*end != ',') break;
                s = end + 1;
            }
        } else if (a == "--ignore-eos") {
            ignore_eos = true;
        } else if (a == "--expert-ram") {
            const std::string v = value("--expert-ram");
            if (v == "on") {
                params.expert_ram = true;
            } else if (v == "off") {
                params.expert_ram = false;
            } else {
                std::fprintf(stderr, "--expert-ram wants on or off, not '%s'\n", v.c_str());
                return 2;
            }
        } else if (a == "--expert-ram-gb") {
            params.expert_ram_gb = std::strtod(value("--expert-ram-gb"), nullptr);
        } else if (a == "--expert-vram-mib") {
            params.expert_vram_mib = std::strtoull(value("--expert-vram-mib"), nullptr, 10);
        } else if (a == "--dump-text") {
            dump_text = value("--dump-text");
        } else if (a == "--dump-ids") {
            dump_ids = value("--dump-ids");
        } else if (a == "--dump-top") {
            dump_top = static_cast<uint32_t>(std::strtoul(value("--dump-top"), nullptr, 10));
        } else if (a == "--dump-router") {
            params.router_dump = value("--dump-router");
        } else if (a == "--dump-logits-bin") {
            params.logits_dump = value("--dump-logits-bin");
        } else if (a == "--force-expert") {
            // LAYER:SLOT:EXPERT[@POS], repeatable: the alternative expert selection VK4-S4-4's diagnostic needs.
            const char* s = value("--force-expert");
            Gemma4RouteForce force;
            char* end = nullptr;
            force.layer = static_cast<uint32_t>(std::strtoul(s, &end, 10));
            if (*end != ':') {
                std::fprintf(stderr, "--force-expert wants LAYER:SLOT:EXPERT[@POS]\n");
                return 2;
            }
            s = end + 1;
            force.slot = static_cast<uint32_t>(std::strtoul(s, &end, 10));
            if (*end != ':') {
                std::fprintf(stderr, "--force-expert wants LAYER:SLOT:EXPERT[@POS]\n");
                return 2;
            }
            force.expert = static_cast<uint32_t>(std::strtoul(end + 1, &end, 10));
            if (*end == '@') force.pos = static_cast<int32_t>(std::strtol(end + 1, &end, 10));
            if (*end != '\0') {
                std::fprintf(stderr, "--force-expert wants LAYER:SLOT:EXPERT[@POS]\n");
                return 2;
            }
            params.force_experts.push_back(force);
        } else if (a == "--stats") {
            stats = true;
        } else {
            std::fprintf(stderr, usage, argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, usage, argv[0]);
        return 2;
    }
    if (generate < 0) generate = 0;
    if (top_k < 0) top_k = 0;
    if (ctx == 0) {
        std::fprintf(stderr, "--ctx must be at least 1\n");
        return 2;
    }
    if (params.expert_ram_gb < 0.0) {
        std::fprintf(stderr, "--expert-ram-gb must not be negative\n");
        return 2;
    }

    try {
        const std::unique_ptr<File> file = File::open(model_path);
        const Gemma4Tokenizer tokenizer = Gemma4Tokenizer::load(*file);

        // --- the prompt, before the model loads: a prompt longer than the context is refused without paying for it
        std::vector<int32_t> prompt_ids = ids_in;
        if (prompt_ids.empty()) {
            const std::string text = prompt_file.empty() ? prompt : read_file(prompt_file);
            prompt_ids = tokenizer.encode(text);   // BOS included, as llama.cpp always does for gemma4
        }
        if (prompt_ids.empty()) {
            std::fprintf(stderr, "the prompt became no tokens\n");
            return 1;
        }
        if (prompt_ids.size() > ctx) {
            std::fprintf(stderr,
                         "the prompt is %zu tokens, more than --ctx %u: a full layer's cache holds exactly --ctx rows. "
                         "Raise --ctx.\n",
                         prompt_ids.size(), ctx);
            return 1;
        }
        for (const int32_t id : prompt_ids) {
            if (id < 0 || static_cast<uint32_t>(id) >= tokenizer.size()) {
                std::fprintf(stderr, "prompt token %d is outside the vocabulary\n", id);
                return 1;
            }
        }

        std::unique_ptr<Device> device;
        try {
            device = Device::create(device_index);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SKIPPED: no usable Vulkan compute device: %s\n", error.what());
            return 77;
        }
        if ((device->subgroup_operations() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
            std::fprintf(stderr, "SKIPPED: %s has no subgroup arithmetic\n", device->name().c_str());
            return 77;
        }

        params.ctx = ctx;
        params.device = device_index;
        Gemma4Model model = Gemma4Model::load(*file, *device, params);
        std::fprintf(stderr, "model: %s, %u layers, %u experts, vocabulary %u, context %u\n", model_path.c_str(),
                     model.layers(), model.experts(), model.vocab(), model.context());
        std::fprintf(stderr, "device: %s, loaded in %.1f s (%.2f GB in %llu uploads)\n", device->name().c_str(),
                     model.stats().load_seconds,
                     static_cast<double>(model.stats().upload_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned long long>(model.stats().uploads));
        {
            // S6: what the host preload cost and the expert cache the loader could afford.  Always printed, not only
            // with --stats: a cache that came out at 0 slots explains itself here rather than only in a warning.
            const Gemma4Model::Stats& s = model.stats();
            const double mib = 1024.0 * 1024.0;
            if (s.expert_ram_bytes != 0) {
                std::fprintf(stderr, "experts: %.1f GB preloaded into host RAM in %.1f s\n",
                             static_cast<double>(s.expert_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                             s.expert_ram_seconds);
            } else {
                std::fprintf(stderr, "experts: --expert-ram off, every expert slice is a file read (S5's path)\n");
            }
            std::fprintf(stderr,
                         "expert cache: %.0f MiB budget%s (%.0f MiB device-local - %.0f MiB model - 768 MiB reserve), "
                         "%u of %u layers, ",
                         static_cast<double>(s.vram_budget_bytes) / mib,
                         params.expert_vram_mib != 0 ? " (--expert-vram-mib)" : " (automatic)",
                         static_cast<double>(s.vram_device_bytes) / mib,
                         static_cast<double>(s.vram_model_bytes) / mib, s.cache_layers, model.layers());
            if (s.cache_layers == 0) {
                std::fprintf(stderr, "every layer uses S5's path\n");
            } else {
                std::fprintf(stderr, "slots/layer");
                for (size_t i = 0; i < s.slots_per_layer.size(); ++i) {
                    std::fprintf(stderr, " %u", s.slots_per_layer[i]);
                }
                std::fprintf(stderr, "\n");
            }
        }

        SamplerConfig config;
        config.temp = temp;
        config.top_k = static_cast<uint32_t>(top_k);
        config.top_p = top_p;
        config.min_p = min_p;
        config.seed = seed;
        Sampler sampler(config);

        std::vector<int32_t> generated;
        std::string text_out;   // exactly the generated text
        std::vector<float> logits(model.vocab(), 0.0f);

        {
            std::string ids_line;
            for (size_t i = 0; i < prompt_ids.size() && i < 32; ++i) {
                if (i != 0) ids_line.push_back(',');
                ids_line += std::to_string(prompt_ids[i]);
            }
            std::fprintf(stderr, "prompt ids:%s%s\n", ids_line.c_str(), prompt_ids.size() > 32 ? ",..." : "");
        }
        const auto started = std::chrono::steady_clock::now();
        uint32_t pos = 0;
        for (const int32_t id : prompt_ids) {
            model.forward(id, pos++);
        }
        model.logits().download(logits.data(), sizeof(float) * logits.size());
        const auto after_prompt = std::chrono::steady_clock::now();

        std::vector<int32_t> all = prompt_ids;
        std::string printed = tokenizer.decode(prompt_ids);
        std::fprintf(stderr, "prompt: %zu tokens, %.2f s (%.2f tokens/s)\n", prompt_ids.size(),
                     std::chrono::duration<double>(after_prompt - started).count(),
                     static_cast<double>(prompt_ids.size()) /
                         std::chrono::duration<double>(after_prompt - started).count());
        if (dump_top > 0) {
            const auto top = sampler.top(logits, dump_top);
            std::fprintf(stderr, "logits after %u positions:", pos);
            for (const auto& c : top) {
                std::fprintf(stderr, " %d:%.6f(%.4f)", c.id, c.logit, c.prob);
            }
            std::fprintf(stderr, "\n");
        }

        uint32_t forwarded = 0;
        for (int32_t step = 0; step < generate; ++step) {
            if (pos >= ctx) {
                std::fprintf(stderr,
                             "stopping at --ctx %u: the token at position %u would need a %u-th row\n", ctx, pos,
                             pos + 1);
                break;
            }
            // llama.cpp's --ignore-eos does not only skip the stop check: it assigns -INFINITY to every EOG token's
            // logit before sampling (common/common.cpp:1362-1375).  Skipping the check alone would let the model's
            // favourite EOG token through and change the text, not just the stopping point.
            if (ignore_eos) {
                for (const int32_t id : tokenizer.stop_ids()) {
                    if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
                        logits[static_cast<size_t>(id)] = -INFINITY;
                    }
                }
            }
            const int32_t picked = sampler.pick(logits);
            if (!ignore_eos && tokenizer.is_stop(picked)) {
                std::fprintf(stderr, "the model picked the end-of-generation token %d after %zu tokens\n", picked,
                             generated.size());
                break;
            }
            generated.push_back(picked);
            all.push_back(picked);
            const std::string text = tokenizer.decode(all);
            if (text.size() > printed.size()) {
                text_out.append(text, printed.size(), std::string::npos);
                std::fwrite(text.data() + printed.size(), 1, text.size() - printed.size(), stdout);
                printed = text;
            }
            if (step + 1 >= generate) break;   // the last token's logits are never needed
            model.forward(picked, pos++);
            model.logits().download(logits.data(), sizeof(float) * logits.size());
            ++forwarded;
            if (dump_top > 0) {
                const auto top = sampler.top(logits, dump_top);
                std::fprintf(stderr, "logits after %u positions:", pos);
                for (const auto& c : top) {
                    std::fprintf(stderr, " %d:%.6f(%.4f)", c.id, c.logit, c.prob);
                }
                std::fprintf(stderr, "\n");
            }
        }
        std::fflush(stdout);
        const auto finished = std::chrono::steady_clock::now();
        const double decode_seconds = std::chrono::duration<double>(finished - after_prompt).count();

        if (!dump_text.empty()) write_file(dump_text, text_out);
        if (!dump_ids.empty()) {
            std::string line;
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i != 0) line.push_back(',');
                line += std::to_string(generated[i]);
            }
            line.push_back('\n');
            write_file(dump_ids, line);
        }
        if (stats) {
            const Gemma4Model::Stats& s = model.stats();
            const double load = s.load_seconds;
            const double prefill = std::chrono::duration<double>(after_prompt - started).count();
            std::fprintf(stderr,
                         "stats: load %.1f s; prompt %zu tokens in %.2f s (%.2f tokens/s); decode %u forwards in "
                         "%.2f s (%.2f tokens/s, %.0f ms/token); %zu tokens generated\n",
                         load, prompt_ids.size(), prefill,
                         static_cast<double>(prompt_ids.size()) / (prefill > 0 ? prefill : 1.0), forwarded,
                         decode_seconds, decode_seconds > 0 ? forwarded / decode_seconds : 0.0,
                         forwarded > 0 ? 1000.0 * decode_seconds / forwarded : 0.0, generated.size());
            // The transfer path (S5): submissions are sequence_end calls plus Buffer::upload calls, each of which is one
            // vkQueueSubmit; `run_uploads` is that total less the load's, i.e. what the token path did.  Copies and
            // arena fills are recorded inside a submission, so they cost no submission of their own.  The per-generated
            // token logits readback still downloads through its own staging buffer and submit (§6 keeps it), and that
            // one submission is not part of this count in either build.
            const unsigned long long run_uploads = s.uploads - s.load_uploads;
            const double positions = static_cast<double>(pos > 0 ? pos : 1);
            std::fprintf(stderr,
                         "stats: %llu submissions (%llu sequences + %llu uploads; %llu at load, %llu in the run), "
                         "%llu copies of %.1f MB in all, %llu staging buffers, %llu arena fills of %.1f MB\n",
                         static_cast<unsigned long long>(s.sequences) + run_uploads,
                         static_cast<unsigned long long>(s.sequences), run_uploads,
                         static_cast<unsigned long long>(s.load_uploads), run_uploads,
                         static_cast<unsigned long long>(s.copies),
                         static_cast<double>(s.copy_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(s.staging_allocations),
                         static_cast<unsigned long long>(s.arena_fills),
                         static_cast<double>(s.arena_bytes) / (1024.0 * 1024.0));
            std::fprintf(stderr,
                         "stats: per position (prompt + generated): %.2f submissions, %.2f copies, %.2f sequences\n",
                         static_cast<double>(static_cast<unsigned long long>(s.sequences) + run_uploads) / positions,
                         static_cast<double>(s.copies) / positions,
                         static_cast<double>(s.sequences) / positions);
            // S6's cache: what it held, how often a pick was already resident, and how much expert traffic the hits
            // removed.  Hit and miss counts are picks (layers x n_used per position); only a miss gathers and copies,
            // so the per-position gathered and copied figures are what the card still receives per token.
            if (s.cache_layers != 0) {
                const double picks = static_cast<double>(s.cache_hits + s.cache_misses);
                const double expert_mb = static_cast<double>(s.gathered_bytes) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                             "stats: expert cache: %llu hits, %llu misses (%.1f%% hit rate), %llu evictions, %u of %zu "
                             "layers cached on a %.0f MiB budget\n",
                             static_cast<unsigned long long>(s.cache_hits),
                             static_cast<unsigned long long>(s.cache_misses),
                             picks > 0 ? 100.0 * static_cast<double>(s.cache_hits) / picks : 0.0,
                             static_cast<unsigned long long>(s.cache_evictions), s.cache_layers,
                             s.slots_per_layer.size(),
                             static_cast<double>(s.vram_budget_bytes) / (1024.0 * 1024.0));
                std::fprintf(stderr,
                             "stats: per position: %.2f cache hits, %.2f misses, %.1f MB gathered into the staging arena, "
                             "%.1f MB copied to the card\n",
                             static_cast<double>(s.cache_hits) / positions,
                             static_cast<double>(s.cache_misses) / positions, expert_mb / positions,
                             static_cast<double>(s.copy_bytes) / (1024.0 * 1024.0) / positions);
            }
        }
        std::fprintf(stderr, "\n%zu tokens generated\n", generated.size());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
