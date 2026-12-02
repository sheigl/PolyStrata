// gemma4_run.cpp - strata_vulkan_gemma4_run: Gemma 4 26B-A4B on the Vulkan port, a prompt in and text out.
//
//   strata_vulkan_gemma4_run --model MODEL.gguf [--prompt "text" | --prompt-file FILE | --tokens id,id,...]
//                            [-n 32] [--temp 0.8] [--top-k 40] [--top-p 0.95] [--min-p 0] [--seed N]
//                            [--ctx 2048] [--device N] [--ignore-eos] [--kv fp32|fp16]
//                            [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N]
//                            [--prompt-batch N]
//                            [--dump-text FILE] [--dump-ids FILE] [--dump-top K] [--stats]
//                            [--dump-router FILE] [--dump-logits-bin FILE] [--force-expert L:S:E[@POS]]
//
// The expert flags are S6's two switches: `--expert-ram on` (the default) reads the 14.1 GiB of routed experts into
// host memory at load, with `--expert-ram-gb` (default 32) as the limit; `--expert-vram-mib` sets the per-layer device
// cache's budget where 0, the default, works it out from the card.  `--expert-ram off` and a budget too small for a
// layer's eight picks both keep the S5 path, and every combination produces the same text.
//
// `--kv fp16` (W2, off by default: fp32) stores the key and value caches as packed fp16 pairs, halving their bytes.
// There is no fp16 arithmetic anywhere: the shaders pack and unpack with packHalf2x16/unpackHalf2x16 and keep every
// sum in fp32, so the only change is the storage of K and V.  The format is chosen at load, so a run is all fp32 or
// all fp16; `--kv fp32` is the default and byte-identical to the previous release.
//
// `--prefetch-experts N` (W3 step 2, off by default: 0) gathers the N experts a layer is most likely to need for the
// next layer into a second staging arena while the current layer's expert sequence runs, and the run measures whether
// that overlap pays.  On the RX 580 it does not: the rankable (non-resident, ever-picked) list is real, but a replay
// of the picks estimates that only ~32% of misses are on it and the frequency rank serves only 2-7% of misses, little
// better than random; and the prefetch removes only the host staging, never the ~2.98 ms copy a miss still needs, so
// the extra host writes cost more than the staging they remove.  The default stays 0 (VULKAN.md, "The prefetch
// overlap, measured").  The generated ids and text are identical either way.
//
// W5: `--chat` formats the prompt with the model's own chat template (src/gemma4_chat.cpp) as one user turn, so an
// instruct model answers instead of continuing raw text; `--system TEXT` sets the system turn, and giving `--system`
// at all (even `--system ""`) is an explicit system message while omitting it is none; `--no-think` turns the
// template's thinking prompt off (llama.cpp's default is on).  `--interactive` keeps the k/v
// cache and appends each next turn with the template's own markers instead of re-sending the conversation; when the
// next turn would pass --ctx it is refused with the token counts, never truncated.  The raw completion path stays the
// default and byte-identical, and `--ignore-eos` keeps its meaning (ban the EOG logits); chat mode stops on the real
// end-of-turn ids (106 <turn|>, 50 <|tool_response>) with its own check.  The file's template is 16,934 bytes of Jinja;
// the formatter implements its text turns only (no tools, images, audio or reasoning fields), verified byte for byte
// against llama.cpp's rendered strings in tests/golden/chat_*.txt.
//
// W4b: `--spec N` (1..3, default off) enables the sequential verify-first speculative loop with a window of T = N+1
// (the reference's kBlockWindow is 4): the draft proposes T-1 chained tokens from the known token at the target's
// position p, the target verifies them one row at a time at p..p+T-1, the accepted prefix plus the target's bonus token
// is emitted, and the next window starts from that bonus.  The SWA cache grows to min(ctx, window + T) so a wrapping
// window cannot overwrite live history; the draft reads the target's committed K/V and has no KV of its own.  It is
// greedy only (--temp 0) and needs --draft-model; no speed is claimed (the sequential verify is correctness first,
// W4c is the batched verify).  The default path stays the old one, and the raw/chat/golden outputs with --spec off
// are unchanged.  `--spec-follow` prints each window's proposals, the target's picks and the accepted depth.
// `--spec-oracle` makes each draft the target's own continuation (all accepted; it needs no --draft-model) and
// `--spec-corrupt N` replaces the Nth draft (0 = the first) with the next token id to force a rejection at that
// depth.  `--window-hashes` prints a hash of the logits, the hidden, the live SWA rows and the next-draft SWA span
// after every forwarded row (the batched verify prints its accepted rows' logits/hidden and its next-draft span):
// the per-row diagnostic the state parity is read from.  `--spec-no-ring` (test only) forces the SWA ring back to the
// window to show the ring-wrap failure; leave it off.  A stop picked inside a window ends it before the next draft
// row is forwarded, so the speculative arm's rows are the plain path's.
//
// W9 step 1: `--version` prints the engine version and exits before any file or device is touched; `--probe` lists the
// Vulkan devices (index, name, device-local MiB, subgroup width, arithmetic) and exits, for the setup path.  `--serve` loads
// the model once, prints `INFO ...` and `READY <ctx> stop` on stdout, and then speaks the server's resident protocol
// on stdin/stdout: `GEN <max_new>[ key=value ...] <id,id,...>` -> a `T <id>` line per generated token -> `DONE
// <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>` (finish: stop|length|cancel); `STOP` aborts the
// current generation (the engine polls stdin between tokens) and `QUIT` exits.  One request at a time; each request
// starts at pos 0 and only the per-sequence position is reset, because attention reads only rows 0..pos and every
// row is written before it is read (the rows beyond pos are never read, so no cache is cleared).  The sampling keys
// are temperature, top_p, top_k, min_p and seed; the server's penalty_* keys and turn_at are accepted and ignored
// (the port's sampler has no penalties and keeps no turn checkpoints), and the protocol defaults are greedy
// (temperature 0, top_p 1, top_k 0, min_p 0) because the server omits temperature for a greedy request.  This is a
// raw-completion protocol: the server sends token ids, the engine streams ids, and speculation is not wired into
// `--serve` yet (the one-shot --spec is unchanged).  `--chat`/`--interactive` are refused with --serve.
//
// W4c: `--spec-batched` verifies the window in one call of the batch graph (the dense front/back and the all-rows
// head are grouped over T rows; the attention and the routed experts stay per token, T < 32) instead of the
// sequential `--spec-sequential` (the default, the W4b reference mode).  It needs `--prompt-batch` (the batch buffers
// are allocated for that capacity), is greedy only, and keeps the same accept/keep/stop rules; the batched graph
// writes all T K/V rows, so a rejected row after the accepted prefix is overwritten by the next window.  The n=4
// path writes each K/V row just before its own attention, so it is safe at ring = window; the enlarged ring is what
// the blocked path (n >= 32, the prompt batch) needs.  The per-row argmax is taken from the all-rows logits with the
// same EOG ban and sampler as the plain path.  No speed is claimed by the flag alone; --stats prints the per-window
// draft and verify times and the acceptance rate.
//
// W4a-2: `--draft-model PATH` loads the gemma4-assistant MTP draft file (--draft-vocab N keeps the first N of its
// 262144-row output table; 0, the default, keeps all).  A draft with --kv fp16 is refused, because the draft step reads
// the target's fp32 K/V.  W4b loads the draft before the target and reserves its device bytes from the automatic
// expert budget (Gemma4Params::reserved_vram_bytes); --expert-vram-mib still fixes the cache budget itself.
//
// `--prompt-batch N` (W1, off by default: 0) prefills the prompt in chunks of N tokens, from 32 to 256, instead of one
// token at a time.  The dense work is one grouped GEMM a layer (each weight row read once for the chunk) and the MoE
// is grouped by expert within the chunk (each distinct missing expert gathered once, the residents read in place),
// while the attention runs as one blocked dispatch over a chunk of 32 rows or more (per token below that); the logits
// are computed for each chunk's last token only.  Off, the prompt loop
// is exactly the serial loop it always was, byte for byte.  On, the sliding-window caches are a ring of window + N
// rows, which the loader allocates up front; a chunk smaller than 32 (the final partial one) runs one token at a time.
// The grouping pays more the larger the chunk is: a frozen expert cache cannot reuse a previous chunk's residents, so
// N = 256 is the fastest setting measured and N = 32 can be slower than the serial path on a long prompt.
//
// The last three are diagnostics for the S4 finding VK4-S4-4 (plan §9): nothing in the default path touches them.
// `--dump-logits-bin` appends one record per forward (int32 pos, int32 token, then the softcapped logits as f32) --
// with `--prompt-batch` a prompt chunk is one forward, so only its last position gets a record;
// `--dump-router` appends the router's eight picks, their weights and all 128 scores per layer and position; and
// `--force-expert` replaces one slot's expert before the slices are read, at one position or at every position.
//
// `--temp 0` is llama.cpp's `--temp 0`: the greedy argmax, which is what tools/golden_check.py diffs byte for byte
// against llama.cpp's CPU run of the same prompt.  The prompt is prefilled one token at a time unless
// `--prompt-batch` asks for chunks, so a long prompt is slow by default; the last prompt position is the only one
// whose logits are downloaded.
//
// stdout carries the generated text and nothing else, so `--dump-text` and a plain redirect agree; every diagnostic
// (the banner, the timings, a warning) goes to stderr.
//
// Positions: prompt + generated must fit `--ctx`, and generation stops when the position reaches it.  A full layer's
// KV cache holds exactly `--ctx` rows; overflowing it is refused, not tolerated.
#include "gemma4_chat.hpp"
#include "gemma4_draft.hpp"
#include "gemma4_model.hpp"
#include "gemma4_tokenizer.hpp"
#include "gguf.hpp"
#include "runtime.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <poll.h>
#include <unistd.h>
#endif

namespace {

using strata::vk::Device;
using strata::vk::Gemma4Draft;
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

// W9 step 1: the engine's own version, printed by --version before any file or device is touched.
constexpr const char* kRunnerVersion = "0.1.66";

// The stdin reader for --serve.  POSIX reads fd 0 with a zero-timeout poll between tokens, so STOP/QUIT arrive
// without a second thread and the exit cannot race a detached reader; on Windows the idle loop reads one line at a
// time and a STOP during a request is not polled (documented in VULKAN.md, "W9 step 1").
class ServeInput {
public:
    // One line, without its newline.  timeout_ms < 0 waits; 0 returns false when no complete line is waiting.
    bool line(std::string& out, int timeout_ms) {
        for (;;) {
            const size_t nl = buffer_.find('\n');
            if (nl != std::string::npos) {
                out = buffer_.substr(0, nl);
                buffer_.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            if (eof_) return false;
#if defined(_WIN32)
            if (timeout_ms == 0) return false;
            std::string text;
            if (!std::getline(std::cin, text)) {
                eof_ = true;
                return false;
            }
            if (!text.empty() && text.back() == '\r') text.pop_back();
            out = text;
            return true;
#else
            pollfd pfd{STDIN_FILENO, POLLIN, 0};
            const int ready = ::poll(&pfd, 1, timeout_ms);
            if (ready < 0) {
                eof_ = true;
                return false;
            }
            if (ready == 0) return false;
            char chunk[4096];
            const ssize_t got = ::read(STDIN_FILENO, chunk, sizeof chunk);
            if (got <= 0) {
                eof_ = true;
                return false;
            }
            buffer_.append(chunk, static_cast<size_t>(got));
#endif
        }
    }

    bool eof() const { return eof_ && buffer_.find('\n') == std::string::npos; }

private:
    std::string buffer_;
    bool eof_ = false;
};

bool parse_gen_number(const std::string& text, long& value) {
    if (text.empty()) return false;
    char* end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0') return false;
    value = parsed;
    return true;
}

bool parse_gen_float(const std::string& text, float& value) {
    if (text.empty()) return false;
    char* end = nullptr;
    const float parsed = std::strtof(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') return false;
    value = parsed;
    return true;
}

// One `key=value` of a GEN line.  The sampler's five keys are applied; the server's penalty_* keys and its turn_at
// checkpoint position are accepted and ignored (this port's sampler has no penalties and keeps no turn checkpoint).
bool apply_gen_key(const std::string& key, const std::string& value, SamplerConfig& config, std::string& error) {
    if (key == "temperature") {
        if (!parse_gen_float(value, config.temp)) { error = "temperature is not a number"; return false; }
        return true;
    }
    if (key == "top_p") {
        if (!parse_gen_float(value, config.top_p)) { error = "top_p is not a number"; return false; }
        return true;
    }
    if (key == "min_p") {
        if (!parse_gen_float(value, config.min_p)) { error = "min_p is not a number"; return false; }
        return true;
    }
    if (key == "top_k") {
        long v = 0;
        if (!parse_gen_number(value, v) || v < 0) { error = "top_k is not a non-negative integer"; return false; }
        config.top_k = static_cast<uint32_t>(v);
        return true;
    }
    if (key == "seed") {
        if (value.empty()) { error = "seed is not a number"; return false; }
        char* end = nullptr;
        const unsigned long long v = std::strtoull(value.c_str(), &end, 10);
        if (end == value.c_str() || *end != '\0') { error = "seed is not a number"; return false; }
        config.seed = static_cast<uint64_t>(v);
        return true;
    }
    if (key == "penalty_repeat" || key == "penalty_freq" || key == "penalty_present" || key == "penalty_last_n") {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr,
                         "serve: the penalty_* sampling keys are accepted and ignored (this port's sampler has no "
                         "penalties)\n");
            warned = true;
        }
        return true;
    }
    if (key == "turn_at") {
        return true;   // the server's chat checkpoint position; this port keeps no checkpoints
    }
    error = "unknown GEN key " + key;
    return false;
}

// `GEN <max_new>[ key=value ...] <id,id,...>`: the server's line, exactly.  The ids are the final token; the keys are
// between it and max_new, and a key's value never contains a space.
bool parse_gen_line(const std::string& line, uint32_t vocab, uint32_t ctx, const SamplerConfig& base,
                    uint32_t& max_new, std::vector<int32_t>& ids, SamplerConfig& config, std::string& error) {
    std::istringstream in(line);
    std::string command;
    if (!(in >> command) || command != "GEN") {
        error = "expected GEN";
        return false;
    }
    std::string text;
    if (!(in >> text)) {
        error = "GEN needs max_new";
        return false;
    }
    long m = 0;
    if (!parse_gen_number(text, m) || m < 0 || static_cast<unsigned long>(m) > 0x7FFFFFFFul) {
        error = "GEN max_new must be a non-negative integer";
        return false;
    }
    max_new = static_cast<uint32_t>(m);
    config = base;
    std::string ids_text;
    while (in >> text) {
        if (ids_text.empty()) {
            const size_t eq = text.find('=');
            if (eq != std::string::npos) {
                if (!apply_gen_key(text.substr(0, eq), text.substr(eq + 1), config, error)) return false;
                continue;
            }
            ids_text = text;   // the final token is the id list
        } else {
            error = "unexpected text after the ids";
            return false;
        }
    }
    if (ids_text.empty()) {
        error = "GEN needs the comma-separated ids";
        return false;
    }
    const char* p = ids_text.c_str();
    for (;;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            error = "GEN ids are not a comma-separated integer list";
            return false;
        }
        if (v < 0 || static_cast<unsigned long>(v) >= vocab) {
            error = "GEN id is outside the vocabulary";
            return false;
        }
        ids.push_back(static_cast<int32_t>(v));
        if (*end == '\0') break;
        if (*end != ',') {
            error = "GEN ids are not a comma-separated integer list";
            return false;
        }
        p = end + 1;
    }
    if (ids.empty()) {
        error = "GEN needs at least one id";
        return false;
    }
    if (ids.size() > ctx) {
        error = "the prompt is longer than the context";
        return false;
    }
    return true;
}

// W9 step 1: the resident server protocol.  stdout carries only INFO/READY/T/DONE/ERR lines; every diagnostic stays on
// stderr.  The model is already loaded and stays resident; each GEN starts at position 0 and the caches are not
// cleared: a token's attention reads only rows 0..pos, and every row it reads was written by the current request
// before it was read, so the rows a previous request left beyond the new pos are never read.
int run_serve(Gemma4Model& model, const Gemma4Tokenizer& tokenizer, const Gemma4Params& params, uint32_t ctx,
              const SamplerConfig& base_sampler, bool ignore_eos, bool draft_loaded) {
    std::printf("INFO backend=vulkan ctx=%u kv=%s layers=%u experts=%u vocab=%u draft=%u\n", ctx,
                params.kv_fp16 ? "fp16" : "fp32", model.layers(), model.experts(), model.vocab(),
                draft_loaded ? 1u : 0u);
    std::printf("READY %u stop\n", ctx);
    std::fflush(stdout);

    ServeInput input;
    std::vector<float> logits(model.vocab(), 0.0f);
    const std::vector<int32_t>& stops = tokenizer.stop_ids();
    std::string pending;   // a GEN read during a request, handled after its DONE (the server serializes requests)
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto milliseconds = [](const std::chrono::steady_clock::time_point& a,
                                 const std::chrono::steady_clock::time_point& b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    for (;;) {
        std::string line;
        if (!pending.empty()) {
            line.swap(pending);
        } else if (!input.line(line, -1)) {
            break;
        }
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line == "STOP") continue;   // idle: nothing to stop
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unsupported command\n");
            std::fflush(stdout);
            continue;
        }
        uint32_t max_new = 0;
        std::vector<int32_t> ids;
        SamplerConfig config = base_sampler;
        std::string error;
        if (!parse_gen_line(line, model.vocab(), ctx, base_sampler, max_new, ids, config, error)) {
            std::printf("ERR %s\n", error.c_str());
            std::fflush(stdout);
            continue;
        }

        // The prompt from position 0.  --prompt-batch uses the same chunked prefill as the one-shot; the last chunk's
        // last row's logits are the ones the first generated token is drawn from.
        const auto t_request = now();
        if (params.cpu_adaptive) model.begin_adaptive_prompt();
        uint32_t pos = 0;
        try {
            if (params.prompt_batch == 0) {
                for (const int32_t id : ids) model.forward(id, pos++);
            } else {
                size_t done = 0;
                while (done < ids.size()) {
                    uint32_t chunk = params.prompt_batch;
                    if (chunk > model.batch_rows()) chunk = model.batch_rows();
                    const size_t left = ids.size() - done;
                    if (chunk > left) chunk = static_cast<uint32_t>(left);
                    model.forward_batch(ids.data() + done, pos, chunk);
                    pos += chunk;
                    done += chunk;
                }
            }
            model.logits().download(logits.data(), sizeof(float) * logits.size());
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        const auto t_prefill = now();
        const double prompt_ms = milliseconds(t_request, t_prefill);
        const auto t_decode = now();   // the decode wall includes the adaptive preload
        if (params.cpu_adaptive) {
            try {
                model.preload_prompt_hot_set();
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                continue;
            }
        }
        uint32_t generated = 0;
        const char* finish = "length";
        bool quit_after = false;
        Sampler sampler(config);
        while (generated < max_new) {
            std::string command;
            bool stopped = false;
            while (input.line(command, 0)) {
                if (command == "STOP") {
                    finish = "cancel";
                    stopped = true;
                    break;
                }
                if (command == "QUIT") {
                    finish = "cancel";
                    quit_after = true;
                    stopped = true;
                    break;
                }
                if (command.rfind("GEN ", 0) == 0) {
                    pending = command;   // the next request, handled after this DONE
                    continue;
                }
                // An unknown control line inside a request is ignored; ERR is for a malformed request.
            }
            if (stopped) break;
            if (input.eof()) {   // the server closed the pipe: end the request and the loop
                finish = "cancel";
                quit_after = true;
                break;
            }
            if (pos >= ctx) {
                finish = "length";
                break;
            }
            if (ignore_eos) {
                for (const int32_t id : stops) {
                    if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
                        logits[static_cast<size_t>(id)] = -INFINITY;
                    }
                }
            }
            const int32_t id = sampler.pick(logits);
            if (!ignore_eos && tokenizer.is_stop(id)) {
                finish = "stop";
                break;
            }
            std::printf("T %d\n", id);
            std::fflush(stdout);
            ++generated;
            if (generated >= max_new) {
                finish = "length";
                break;   // the last token's logits are never needed
            }
            try {
                model.forward(id, pos++);
                model.logits().download(logits.data(), sizeof(float) * logits.size());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "serve: the token forward failed: %s\n", e.what());
                finish = "length";
                break;
            }
        }
        const double decode_ms = milliseconds(t_decode, now());
        std::printf("DONE %u %zu %.3f %.3f %s\n", generated, ids.size(), prompt_ms, decode_ms, finish);
        std::fflush(stdout);
        if (quit_after) break;
    }
    return 0;
}

// W9 step 2: the setup path's device discovery.  Device::create(index) already enumerates, checks a compute queue and
// builds the logical device; this lists the first eight physical devices in the loader's order with everything the
// setup needs: the explicit index, the card's name, its device-local memory, the subgroup width and whether it has the
// subgroup arithmetic the engine's attention requires.  The setup selects one and writes its index into --device.
int probe_devices() {
    int listed = 0;
    int usable = 0;
    for (int i = 0; i < 8; ++i) {
        try {
            const std::unique_ptr<Device> device = Device::create(i);
            const VkSubgroupFeatureFlags ops = device->subgroup_operations();
            const bool arithmetic = (ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
            const VkPhysicalDeviceType kind = device->properties().deviceType;
            const char* type = kind == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete"
                               : kind == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated"
                               : kind == VK_PHYSICAL_DEVICE_TYPE_CPU ? "cpu"
                               : kind == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? "virtual"
                                                                             : "other";
            std::printf("DEVICE %d name=%s memory_mib=%llu subgroup=%u arithmetic=%d type=%s\n", i,
                        device->name().c_str(), static_cast<unsigned long long>(device->device_local_bytes() >> 20),
                        device->subgroup_size(), arithmetic ? 1 : 0, type);
            ++listed;
            if (arithmetic) ++usable;
        } catch (const std::exception& error) {
            // A physical device with no compute queue, or an index past the last device, does not hide the devices
            // after it: the loader's indexes are fixed, and a usable GPU may come later.  stderr carries the note;
            // stdout stays the DEVICE lines the setup parses.
            std::fprintf(stderr, "probe: device %d unavailable: %s\n", i, error.what());
            continue;
        }
    }
    if (listed == 0) {
        std::printf("PROBE_ERROR no Vulkan device with a compute queue was found\n");
        std::fflush(stdout);
        return 1;
    }
    std::fflush(stdout);
    return usable > 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // W9: the updater's binary smoke test and the server's version probe; never touches a file or the card.
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--version") {
            std::printf("%s\n", kRunnerVersion);
            return 0;
        }
        if (std::string(argv[i]) == "--probe") {
            return probe_devices();   // W9 step 2: no file or model, only the Vulkan devices
        }
    }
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
    bool chat_mode = false;
    bool interactive = false;
    bool no_think = false;
    bool prompt_given = false;
    bool system_given = false;
    std::string system_text;
    std::string draft_path;
    uint32_t draft_vocab = 0;
    uint32_t spec = 0;
    bool spec_follow = false;
    bool spec_oracle = false;
    int32_t spec_corrupt = -1;
    bool spec_no_ring = false;
    bool window_hashes = false;
    bool spec_batched = false;
    bool spec_sequential = false;
    bool serve = false;
    uint32_t dense_bench = 0;
    Gemma4Params params;

    const char* usage =
        "usage: %s --model MODEL.gguf [--prompt text | --prompt-file FILE | --tokens id,id,...] [-n N]\n"
        "          [--temp T] [--top-k K] [--top-p P] [--min-p M] [--seed N] [--ctx N] [--device N]\n"
        "          [--ignore-eos] [--kv fp32|fp16]\n"
        "          [--expert-ram on|off] [--expert-ram-gb N] [--expert-vram-mib N]\n"
        "          [--cpu-experts [--cpu-threads N]] [--cpu-adaptive] [--expert-profile FILE] [--dump-expert-use FILE]\n"
        "          [--prompt-batch N] [--dense-tokens N] [--dense-bench N] [--prefetch-experts N]\n"
        "          [--draft-model PATH] [--draft-vocab N] [--spec N] [--spec-follow]\n"
        "          [--spec-oracle] [--spec-corrupt N] [--spec-batched | --spec-sequential]\n"
        "          [--spec-no-ring] [--window-hashes]\n"
        "          [--serve] [--version] [--probe] [--max-context N]\n"
        "          [--chat | --interactive] [--system TEXT] [--no-think]\n"
        "          [--dump-text FILE] [--dump-ids FILE] [--dump-top K] [--stats]\n"
        "          [--dump-router FILE] [--dump-logits-bin FILE] [--force-expert LAYER:SLOT:EXPERT]\n"
        "          --model is the GGUF, or the first shard ...-00001-of-0000N.gguf of a llama-gguf-split set\n";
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
            prompt_given = true;
        } else if (a == "--prompt-file") {
            prompt_file = value("--prompt-file");
            prompt_given = true;
        } else if (a == "--chat") {
            chat_mode = true;
        } else if (a == "--interactive") {
            interactive = true;
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--system") {
            system_text = value("--system");
            system_given = true;
        } else if (a == "--no-think") {
            no_think = true;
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
        } else if (a == "--ctx" || a == "--max-context") {
            ctx = static_cast<uint32_t>(std::strtoul(value(a.c_str()), nullptr, 10));
        } else if (a == "--device") {
            device_index = std::atoi(value("--device"));
        } else if (a == "--tokens") {
            prompt_given = true;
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
        } else if (a == "--kv") {
            const std::string v = value("--kv");
            if (v == "fp32") {
                params.kv_fp16 = false;
            } else if (v == "fp16") {
                params.kv_fp16 = true;
            } else {
                std::fprintf(stderr, "--kv wants fp32 or fp16, not '%s'\n", v.c_str());
                return 2;
            }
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
        } else if (a == "--cpu-experts") {
            params.cpu_experts = true;
        } else if (a == "--cpu-threads") {
            const long v = std::strtol(value("--cpu-threads"), nullptr, 10);
            if (v < 0 || v > 128) {
                std::fprintf(stderr, "--cpu-threads wants 0 (the hardware's count) up to 128, not %ld\n", v);
                return 2;
            }
            params.cpu_threads = static_cast<uint32_t>(v);
        } else if (a == "--cpu-adaptive") {
            params.cpu_adaptive = true;
        } else if (a == "--expert-profile") {
            params.expert_profile = value("--expert-profile");
        } else if (a == "--dump-expert-use") {
            params.expert_use_out = value("--dump-expert-use");
        } else if (a == "--dense-tokens") {
            const long v = std::strtol(value("--dense-tokens"), nullptr, 10);
            if (v < 1 || v > 32) {
                std::fprintf(stderr, "--dense-tokens wants 1..32 (the grouped GEMM's token accumulator group), not %ld\n", v);
                return 2;
            }
            params.dense_tokens = static_cast<uint32_t>(v);
        } else if (a == "--dense-bench") {
            const long v = std::strtol(value("--dense-bench"), nullptr, 10);
            if (v < 1 || v > static_cast<long>(strata::vk::kBatchRowsMax)) {
                std::fprintf(stderr, "--dense-bench wants 1..%u rows, not %ld\n", strata::vk::kBatchRowsMax, v);
                return 2;
            }
            dense_bench = static_cast<uint32_t>(v);
        } else if (a == "--prefetch-experts") {
            const long v = std::strtol(value("--prefetch-experts"), nullptr, 10);
            if (v < 0 || v > 16) {
                std::fprintf(stderr, "--prefetch-experts wants 0 (off) up to 16, not %ld\n", v);
                return 2;
            }
            params.prefetch_experts = static_cast<uint32_t>(v);
        } else if (a == "--draft-model") {
            draft_path = value("--draft-model");
        } else if (a == "--draft-vocab") {
            const long v = std::strtol(value("--draft-vocab"), nullptr, 10);
            if (v < 0) {
                std::fprintf(stderr, "--draft-vocab wants 0 or a positive row count\n");
                return 2;
            }
            draft_vocab = static_cast<uint32_t>(v);
        } else if (a == "--spec") {
            const long v = std::strtol(value("--spec"), nullptr, 10);
            if (v < 1 || v > 3) {
                std::fprintf(stderr, "--spec wants 1..3 (the window T = N+1 is at most 4), not %ld\n", v);
                return 2;
            }
            spec = static_cast<uint32_t>(v);
        } else if (a == "--spec-follow") {
            spec_follow = true;
        } else if (a == "--spec-oracle") {
            spec_oracle = true;
        } else if (a == "--spec-corrupt") {
            const long v = std::strtol(value("--spec-corrupt"), nullptr, 10);
            if (v < 0) {
                std::fprintf(stderr, "--spec-corrupt wants a draft index from 0\n");
                return 2;
            }
            spec_corrupt = static_cast<int32_t>(v);
        } else if (a == "--spec-no-ring") {
            spec_no_ring = true;
        } else if (a == "--spec-batched") {
            spec_batched = true;
        } else if (a == "--spec-sequential") {
            spec_sequential = true;
        } else if (a == "--window-hashes") {
            window_hashes = true;
        } else if (a == "--prompt-batch") {
            const long v = std::strtol(value("--prompt-batch"), nullptr, 10);
            if (v < 0 || (v != 0 && v < static_cast<long>(strata::vk::kBatchThreshold))) {
                std::fprintf(stderr, "--prompt-batch wants 0 (off) or %u..%u, not %ld\n",
                             strata::vk::kBatchThreshold, strata::vk::kBatchRowsMax, v);
                return 2;
            }
            if (v > static_cast<long>(strata::vk::kBatchRowsMax)) {
                std::fprintf(stderr, "--prompt-batch %ld is capped at %u: a chunk's own K/V rows must fit the\n"
                                     "sliding-window ring (window + capacity)\n",
                             v, strata::vk::kBatchRowsMax);
            }
            params.prompt_batch = static_cast<uint32_t>(v < static_cast<long>(strata::vk::kBatchRowsMax)
                                                            ? v
                                                            : static_cast<long>(strata::vk::kBatchRowsMax));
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
    if (dense_bench != 0) {
        // The bench needs the grouped GEMM's batch buffers for its row count; the prompt is never run.
        if (params.prompt_batch < dense_bench) params.prompt_batch = dense_bench;
    }
    if (params.cpu_threads != 0 && !params.cpu_experts) {
        std::fprintf(stderr, "--cpu-threads needs --cpu-experts\n");
        return 2;
    }
    if (params.cpu_adaptive && !params.cpu_experts) {
        std::fprintf(stderr, "--cpu-adaptive is the CPU tier's prompt hot set; add --cpu-experts\n");
        return 2;
    }
    if (!params.expert_profile.empty() && !params.cpu_experts) {
        std::fprintf(stderr, "--expert-profile chooses the CPU-miss tier's resident set; add --cpu-experts\n");
        return 2;
    }
    if (params.cpu_experts && !params.expert_ram) {
        std::fprintf(stderr, "--cpu-experts reads its misses from the host preload; leave --expert-ram on\n");
        return 2;
    }
    if ((chat_mode || interactive) && !ids_in.empty()) {
        std::fprintf(stderr, "--chat and --interactive need prompt text, not --tokens\n");
        return 2;
    }
    if (!chat_mode && !interactive && (system_given || no_think)) {
        std::fprintf(stderr, "--system and --no-think need --chat or --interactive\n");
        return 2;
    }
    if (draft_path.empty() && draft_vocab != 0) {
        std::fprintf(stderr, "--draft-vocab needs --draft-model\n");
        return 2;
    }
    if (!draft_path.empty() && params.kv_fp16) {
        std::fprintf(stderr, "--draft-model needs the fp32 K/V cache; --kv fp16 is not supported with the draft yet\n");
        return 2;
    }
    if ((spec_oracle || spec_corrupt >= 0) && spec == 0) {
        std::fprintf(stderr, "--spec-oracle and --spec-corrupt need --spec\n");
        return 2;
    }
    if (spec != 0 && draft_path.empty() && !spec_oracle) {
        std::fprintf(stderr, "--spec needs --draft-model (or --spec-oracle)\n");
        return 2;
    }
    if (spec != 0 && spec_corrupt >= static_cast<int32_t>(spec)) {
        std::fprintf(stderr, "--spec-corrupt %d is past the %u drafts of --spec %u\n", spec_corrupt, spec, spec);
        return 2;
    }
    if (spec_no_ring && spec == 0) {
        std::fprintf(stderr, "--spec-no-ring is the ring negative control and needs --spec\n");
        return 2;
    }
    if ((spec_batched || spec_sequential) && spec == 0) {
        std::fprintf(stderr, "--spec-batched and --spec-sequential need --spec\n");
        return 2;
    }
    if (spec_batched && spec_sequential) {
        std::fprintf(stderr, "choose one of --spec-batched and --spec-sequential\n");
        return 2;
    }
    if (spec_batched && params.prompt_batch == 0) {
        std::fprintf(stderr,
                     "--spec-batched needs --prompt-batch 32..256: the batched graph's buffers are allocated for it\n");
        return 2;
    }
    if (spec_no_ring) {
        std::fprintf(stderr,
                     "WARNING: --spec-no-ring forces the SWA ring to the window; this is the negative control only\n");
    }
    if (spec != 0 && interactive) {
        std::fprintf(stderr, "--spec is a one-shot mode; --interactive speculative turns are W4c\n");
        return 2;
    }
    if (serve && (chat_mode || interactive)) {
        std::fprintf(stderr, "--serve speaks token ids; --chat and --interactive are one-shot modes\n");
        return 2;
    }
    if (serve && spec != 0) {
        std::fprintf(stderr,
                     "--serve is the W9 step-1 raw-completion protocol; speculation is not wired into it yet "
                     "(the one-shot --spec is unchanged)\n");
        return 2;
    }
    if (spec != 0 && temp > 0.0f) {
        std::fprintf(stderr,
                     "--spec is greedy only in W4b (the target's exact-match accept); pass --temp 0\n");
        return 2;
    }

    try {
        const std::unique_ptr<File> file = File::open(model_path);
        const Gemma4Tokenizer tokenizer = Gemma4Tokenizer::load(*file);

        // W5: the ids chat mode stops on.  They are looked up from the vocabulary rather than hardcoded, so a file
        // whose markers differ is refused instead of stopping on the wrong tokens; the model this test was built on
        // has <|turn> 105, <turn|> 106, <|think|> 98 and <|tool_response> 50.
        int32_t turn_end_id = -1;
        int32_t tool_response_id = -1;
        if (chat_mode || interactive) {
            const auto marker = [&](const char* text) {
                const std::vector<int32_t> ids = tokenizer.encode(text, false);
                return ids.size() == 1 ? ids[0] : -1;
            };
            turn_end_id = marker("<turn|>");
            tool_response_id = marker("<|tool_response>");
            if (turn_end_id < 0 || tool_response_id < 0) {
                std::fprintf(stderr,
                             "chat: the file's vocabulary has no single-token <turn|> or <|tool_response> marker; "
                             "chat mode needs both\n");
                return 1;
            }
            std::fprintf(stderr, "chat: %s, thinking %s; turn ends <turn|> %d, <|tool_response> %d\n",
                         interactive ? "interactive" : "one-shot", no_think ? "off" : "on", turn_end_id,
                         tool_response_id);
            if (ignore_eos) {
                std::fprintf(stderr,
                             "chat: --ignore-eos bans those end-of-turn ids too, so the response will run to -n\n");
            }
        }

        // --- the prompt, before the model loads: a prompt longer than the context is refused without paying for it
        std::vector<int32_t> prompt_ids = ids_in;
        if (chat_mode || interactive) {
            std::string user_text;
            if (prompt_given || !interactive) {
                // One-shot --chat keeps the runner's default prompt ("Hello") when none is given; interactive
                // without --prompt reads its first turn from stdin.
                user_text = prompt_file.empty() ? prompt : read_file(prompt_file);
            } else {
                std::fprintf(stderr, "user> ");
                std::fflush(stderr);
                if (!std::getline(std::cin, user_text)) {
                    std::fprintf(stderr, "interactive: no first user turn on stdin\n");
                    return 1;
                }
            }
            // --system TEXT, including --system "", means a system message is present; without the flag there is
            // none.  The two render the same with thinking on and differ with it off (the empty message keeps a
            // <|turn>system\n<turn|>\n block), which is the template's own rule.
            const std::string rendered =
                strata::vk::format(system_text, {{false, user_text}}, true, !no_think, system_given);
            prompt_ids = tokenizer.encode(rendered);   // BOS included, as llama.cpp always does for gemma4
        } else if (prompt_ids.empty()) {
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
        params.spec_rows = (spec == 0 || spec_no_ring) ? 0 : spec + 1;   // W4b: window + T rows in the SWA ring
        params.ring_window = spec_no_ring;   // the negative control: exactly `window` rows, even under --prompt-batch
        params.phase_timing = stats;   // W3 step 1: the phase table, printed with --stats only
        params.device = device_index;
        // W4b: the draft loads before the target so its device bytes are known when the target's automatic expert
        // budget is computed (Gemma4Params::reserved_vram_bytes).  An explicit --expert-vram-mib is still used as the
        // cache budget itself; the reservation only informs the automatic calculation.
        std::unique_ptr<File> draft_file;
        std::unique_ptr<Gemma4Draft> draft;
        if (!draft_path.empty()) {
            draft_file = File::open(draft_path);
            draft = std::make_unique<Gemma4Draft>(Gemma4Draft::load(*draft_file, *device, draft_vocab));
            const strata::vk::DraftStats& ds = draft->stats();
            params.reserved_vram_bytes = (ds.bytes + (1ull << 20) - 1) & ~((1ull << 20) - 1);
            std::fprintf(stderr,
                         "draft: %s, %u blocks, A %u, E %u, %u of %u output rows, %llu tensors, %.1f MB in %.2f s "
                         "(reserved %.0f MiB from the automatic expert budget)\n",
                         draft_path.c_str(), draft->spec().blocks, draft->spec().A, draft->spec().E,
                         draft->draft_rows(), draft->spec().vocab,
                         static_cast<unsigned long long>(ds.uploads),
                         static_cast<double>(ds.bytes) / (1024.0 * 1024.0), ds.load_seconds,
                         static_cast<double>(params.reserved_vram_bytes) / (1024.0 * 1024.0));
        }
        Gemma4Model model = Gemma4Model::load(*file, *device, params);
        std::fprintf(stderr, "model: %s, %u layers, %u experts, vocabulary %u, context %u\n", model_path.c_str(),
                     model.layers(), model.experts(), model.vocab(), model.context());
        std::fprintf(stderr, "device: %s, loaded in %.1f s (%.2f GB in %llu uploads)\n", device->name().c_str(),
                     model.stats().load_seconds,
                     static_cast<double>(model.stats().upload_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned long long>(model.stats().uploads));
        std::fprintf(stderr, "kv cache: %s, %.0f MiB (the format is fixed at load; no run mixes them)\n",
                     params.kv_fp16 ? "fp16" : "fp32",
                     static_cast<double>(model.stats().kv_bytes) / (1024.0 * 1024.0));
        {
            // S6: what the host preload cost and the expert cache the loader could afford.  Always printed, not only
            // with --stats: a cache that came out at 0 slots explains itself here rather than only in a warning.
            const Gemma4Model::Stats& s = model.stats();
            const double mib = 1024.0 * 1024.0;
            if (s.expert_ram_bytes != 0) {
                std::fprintf(stderr, "experts: %.1f GB preloaded into host RAM in %.1f s%s\n",
                             static_cast<double>(s.expert_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                             s.expert_ram_seconds,
                             params.cpu_experts ? "; the CPU-miss tier computes every non-resident pick here" : "");
                if (params.cpu_experts) {
                    std::fprintf(stderr,
                                 "CPU experts: %llu resident in the device caches (%.1f GiB in %.1f s), %d worker "
                                 "threads; the resident set is frozen for the run%s\n",
                                 static_cast<unsigned long long>(s.cpu_resident_experts),
                                 static_cast<double>(s.cpu_resident_bytes) / (1024.0 * 1024.0 * 1024.0),
                                 s.cpu_resident_seconds, s.cpu_threads,
                                 params.expert_profile.empty() ? "" : " (chosen by --expert-profile)");
                }
            } else {
                std::fprintf(stderr, "experts: --expert-ram off, every expert slice is a file read (S5's path)\n");
            }
            std::string reserved_note;
            if (s.vram_reserved_bytes != 0) {
                char note[64];
                std::snprintf(note, sizeof note, " - %.0f MiB draft",
                              static_cast<double>(s.vram_reserved_bytes) / mib);
                reserved_note = note;
            }
            std::fprintf(stderr,
                         "expert cache: %.0f MiB budget%s (%.0f MiB device-local - %.0f MiB model - 768 MiB reserve%s), "
                         "%u of %u layers, ",
                         static_cast<double>(s.vram_budget_bytes) / mib,
                         params.expert_vram_mib != 0 ? " (--expert-vram-mib)" : " (automatic)",
                         static_cast<double>(s.vram_device_bytes) / mib,
                         static_cast<double>(s.vram_model_bytes) / mib, reserved_note.c_str(), s.cache_layers,
                         model.layers());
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

        if (dense_bench != 0) {
            model.dense_bench(dense_bench);
            return 0;
        }

        if (serve) {
            // W9 step 1: the resident protocol.  The protocol defaults are greedy: the server omits temperature for a
            // greedy request and sends its sampling keys for a sampled one, so the CLI's one-shot --temp/--top-k/
            // --top-p/--min-p are not used here; --seed is the base seed when the request has none.
            SamplerConfig serve_base;
            serve_base.temp = 0.0f;
            serve_base.top_k = 0;
            serve_base.top_p = 1.0f;
            serve_base.min_p = 0.0f;
            serve_base.seed = seed;
            return run_serve(model, tokenizer, params, ctx, serve_base, ignore_eos, draft != nullptr);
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

        // W4b-2: --window-hashes, the per-row diagnostic.  The FNV-1a hash of the softcapped logits, of the target's
        // normalized hidden state and of the live sliding-window K/V rows (the row set a normal token reads: the last
        // min(pos+1, window) rows, in logical order) after the row; the plain and the speculative path print it with
        // the same (position, token) key, so the two traces line up and a ring row a rejected window overwrote would
        // change the next rows' keys/values.  It is a diagnostic, never a pass/fail gate, and silent unless asked for.
        std::vector<float> hash_hidden;
        std::vector<float> hash_keys;
        std::vector<float> hash_vals;
        bool hash_hidden_ok = true;
        const auto row_hash = [&](uint32_t row, int32_t token) {
            if (!window_hashes) return;
            std::uint64_t hl = 1469598103934665603ull;
            const unsigned char* lp = reinterpret_cast<const unsigned char*>(logits.data());
            for (size_t i = 0; i < logits.size() * sizeof(float); ++i) {
                hl ^= lp[i];
                hl *= 1099511628211ull;
            }
            std::uint64_t hh = 0;
            std::uint64_t hk = 0;
            std::uint64_t hv = 0;
            if (hash_hidden_ok && !params.kv_fp16) {
                try {
                    const strata::vk::Gemma4DraftTarget t = model.draft_target();
                    if (hash_hidden.size() != t.n_embd) hash_hidden.assign(t.n_embd, 0.0f);
                    t.hidden->download(hash_hidden.data(), hash_hidden.size() * sizeof(float));
                    hh = 1469598103934665603ull;
                    const unsigned char* hp = reinterpret_cast<const unsigned char*>(hash_hidden.data());
                    for (size_t i = 0; i < hash_hidden.size() * sizeof(float); ++i) {
                        hh ^= hp[i];
                        hh *= 1099511628211ull;
                    }
                    const strata::vk::Gemma4DraftTarget::Layer& swa = t.layers[0];
                    if (swa.keys != nullptr && swa.swa && swa.cap != 0) {
                        const size_t per_row = static_cast<size_t>(swa.n_kv) * swa.dim;
                        const size_t floats = static_cast<size_t>(swa.cap) * per_row;
                        if (hash_keys.size() != floats) {
                            hash_keys.assign(floats, 0.0f);
                            hash_vals.assign(floats, 0.0f);
                        }
                        swa.keys->download(hash_keys.data(), floats * sizeof(float));
                        swa.vals->download(hash_vals.data(), floats * sizeof(float));
                        const uint32_t span = t.window == 0 ? row + 1 : std::min(row + 1, t.window);
                        const uint32_t lo = row + 1 > span ? row + 1 - span : 0;
                        hk = 1469598103934665603ull;
                        hv = 1469598103934665603ull;
                        for (uint32_t j = lo; j <= row; ++j) {
                            const size_t base = static_cast<size_t>(j % swa.cap) * per_row;
                            const unsigned char* kp =
                                reinterpret_cast<const unsigned char*>(hash_keys.data() + base);
                            const unsigned char* vp =
                                reinterpret_cast<const unsigned char*>(hash_vals.data() + base);
                            for (size_t b = 0; b < per_row * sizeof(float); ++b) {
                                hk ^= kp[b];
                                hk *= 1099511628211ull;
                                hv ^= vp[b];
                                hv *= 1099511628211ull;
                            }
                        }
                        // W4b-2/W4c: the span the next draft reads at row+1 (window - 1 rows ending at this row).
                        // The batched verify's post-window check uses the same span, and the writes after an
                        // accepted prefix are older than it; the plain trace is the comparison.
                        const uint32_t next_span =
                            t.window == 0 ? row + 1 : std::min(row + 1, t.window - 1);
                        const uint32_t next_lo = row + 1 > next_span ? row + 1 - next_span : 0;
                        std::uint64_t nk = 1469598103934665603ull;
                        std::uint64_t nv = 1469598103934665603ull;
                        for (uint32_t j = next_lo; j <= row; ++j) {
                            const size_t base = static_cast<size_t>(j % swa.cap) * per_row;
                            const unsigned char* kp =
                                reinterpret_cast<const unsigned char*>(hash_keys.data() + base);
                            const unsigned char* vp =
                                reinterpret_cast<const unsigned char*>(hash_vals.data() + base);
                            for (size_t b = 0; b < per_row * sizeof(float); ++b) {
                                nk ^= kp[b];
                                nk *= 1099511628211ull;
                                nv ^= vp[b];
                                nv *= 1099511628211ull;
                            }
                        }
                        std::fprintf(stderr, "draft-ring-hash: pos %u k %016llx v %016llx\n", row,
                                     static_cast<unsigned long long>(nk), static_cast<unsigned long long>(nv));
                    }
                } catch (const std::exception&) {
                    hash_hidden_ok = false;   // no accessor on this file: the logits hash alone
                }
            }
            std::fprintf(stderr, "row-hash: pos %u token %d logits %016llx hidden %016llx ring-k %016llx ring-v %016llx\n",
                         row, token, static_cast<unsigned long long>(hl), static_cast<unsigned long long>(hh),
                         static_cast<unsigned long long>(hk), static_cast<unsigned long long>(hv));
        };
        // W4c: the batched verify's row diagnostic.  The logits row is `logits` (the copied verify row) and the
        // hidden is the verify's own row; the live-ring hash is not printed because the batched graph has already
        // written the rows after this one by the time the trace is read up (the C++ state test checks the committed
        // ring rows; this line is for the logits/hidden row comparison).
        const auto verify_row_hash = [&](uint32_t row, int32_t token, const float* hidden_row) {
            if (!window_hashes) return;
            std::uint64_t hl = 1469598103934665603ull;
            const unsigned char* lp = reinterpret_cast<const unsigned char*>(logits.data());
            for (size_t i = 0; i < logits.size() * sizeof(float); ++i) {
                hl ^= lp[i];
                hl *= 1099511628211ull;
            }
            std::uint64_t hh = 1469598103934665603ull;
            const unsigned char* hp = reinterpret_cast<const unsigned char*>(hidden_row);
            for (size_t i = 0; i < static_cast<size_t>(model.n_embd()) * sizeof(float); ++i) {
                hh ^= hp[i];
                hh *= 1099511628211ull;
            }
            std::fprintf(stderr, "verify-row-hash: pos %u token %d logits %016llx hidden %016llx\n", row, token,
                         static_cast<unsigned long long>(hl), static_cast<unsigned long long>(hh));
        };
        // W4c: after a batched window, the live SWA K/V rows the next draft's 1023-row span reads (positions
        // pos-1022..pos), in logical order.  The graph writes the rows after the accepted prefix too, but those writes
        // are older than this span (pos+1-cap is at most pos-1023 for cap >= 1024 and the span starts at pos-1022), so
        // this is the committed ring state the next window actually reads.
        std::vector<float> verify_ring_keys;
        std::vector<float> verify_ring_vals;
        const auto verify_ring_hash = [&](uint32_t pos) {
            if (!window_hashes) return;
            try {
                const strata::vk::Gemma4DraftTarget t = model.draft_target();
                const strata::vk::Gemma4DraftTarget::Layer& swa = t.layers[0];
                if (swa.keys == nullptr || !swa.swa || swa.cap == 0) return;
                const size_t per_row = static_cast<size_t>(swa.n_kv) * swa.dim;
                const size_t floats = static_cast<size_t>(swa.cap) * per_row;
                if (verify_ring_keys.size() != floats) {
                    verify_ring_keys.assign(floats, 0.0f);
                    verify_ring_vals.assign(floats, 0.0f);
                }
                swa.keys->download(verify_ring_keys.data(), floats * sizeof(float));
                swa.vals->download(verify_ring_vals.data(), floats * sizeof(float));
                const uint32_t span = std::min(pos + 1, t.window > 0 ? t.window - 1 : pos + 1);
                const uint32_t lo = pos + 1 > span ? pos + 1 - span : 0;
                std::uint64_t hk = 1469598103934665603ull;
                std::uint64_t hv = 1469598103934665603ull;
                for (uint32_t j = lo; j <= pos; ++j) {
                    const size_t base = static_cast<size_t>(j % swa.cap) * per_row;
                    const unsigned char* kp = reinterpret_cast<const unsigned char*>(verify_ring_keys.data() + base);
                    const unsigned char* vp = reinterpret_cast<const unsigned char*>(verify_ring_vals.data() + base);
                    for (size_t b = 0; b < per_row * sizeof(float); ++b) {
                        hk ^= kp[b];
                        hk *= 1099511628211ull;
                        hv ^= vp[b];
                        hv *= 1099511628211ull;
                    }
                }
                std::fprintf(stderr, "verify-ring-hash: pos %u k %016llx v %016llx\n", pos,
                             static_cast<unsigned long long>(hk), static_cast<unsigned long long>(hv));
            } catch (const std::exception&) {
                // no accessor on this file: the logits/hidden rows alone
            }
        };

        {
            std::string ids_line;
            for (size_t i = 0; i < prompt_ids.size() && i < 32; ++i) {
                if (i != 0) ids_line.push_back(',');
                ids_line += std::to_string(prompt_ids[i]);
            }
            std::fprintf(stderr, "prompt ids:%s%s\n", ids_line.c_str(), prompt_ids.size() > 32 ? ",..." : "");
        }
        // W3 step 1: the runner's own tail phases (they are outside the model) and the phase-table printer.  Every
        // number is the host clock around a synchronous submission (the model's sequences, which wait), around the host
        // gather or router readback, or around the host call named here; the phases are disjoint, so their sum plus the
        // gap is the wall time.  The attention is timed inside the model (`attention_seconds`, the same clock around its
        // submissions); the serial graph's attention is inside its layer submission, so it has no separate line.
        struct TailPhases {
            double logits = 0.0;   // Buffer::download of the vocabulary-sized logit vector
            double sample = 0.0;   // the EOG ban and Sampler::pick
            double print = 0.0;    // detokenize and write
        };
        const auto since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const auto no_time = std::chrono::steady_clock::time_point{};
        TailPhases prompt_tail, decode_tail;
        const auto minus_phases = [](const Gemma4Model::Stats::Phases& a, const Gemma4Model::Stats::Phases& b) {
            Gemma4Model::Stats::Phases d;
            d.layer_seq = a.layer_seq - b.layer_seq;
            d.layer0_seq = a.layer0_seq - b.layer0_seq;
            d.front = a.front - b.front;
            d.ffn = a.ffn - b.ffn;
            d.router = a.router - b.router;
            d.gather = a.gather - b.gather;
            d.experts = a.experts - b.experts;
            d.prefetch = a.prefetch - b.prefetch;
            d.cpu = a.cpu - b.cpu;
            d.adaptive = a.adaptive - b.adaptive;
            d.tail = a.tail - b.tail;
            d.head = a.head - b.head;
            return d;
        };
        const auto print_phases = [&](const char* what, const Gemma4Model::Stats::Phases& p, double attention,
                                     const TailPhases& tail, double model_tokens, double tail_tokens, double wall) {
            const double w = wall > 0.0 ? wall : 1.0;
            const double model_sum = p.layer_seq + p.front + p.ffn + attention + p.router + p.gather + p.experts +
                                     p.adaptive + p.tail + p.head;
            const double tail_sum = tail.logits + tail.sample + tail.print;
            const double mt = model_tokens > 0.0 ? model_tokens : 1.0;
            const double tt = tail_tokens > 0.0 ? tail_tokens : 1.0;
            std::fprintf(stderr,
                         "stats: phases %s: wall %.2f s; model %.2f s (%.0f%%), runner tail %.2f s (%.0f%%), gap "
                         "%.2f s (%.0f%%)\n",
                         what, wall, model_sum, 100.0 * model_sum / w, tail_sum, 100.0 * tail_sum / w, wall - model_sum -
                             tail_sum, 100.0 * (wall - model_sum - tail_sum) / w);
            std::fprintf(stderr,
                         "stats: phases %s: layer_seq %.2f, layer0_seq %.2f, front %.2f, attention %.2f, ffn %.2f, "
                         "router %.2f, gather %.2f, experts %.2f (of which prefetch %.2f), adaptive %.2f, tail %.2f, "
                         "head %.2f, logits_dl %.2f, sample %.2f, print %.2f (s)\n",
                         what, p.layer_seq, p.layer0_seq, p.front, attention, p.ffn, p.router, p.gather, p.experts,
                         p.prefetch, p.adaptive, p.tail, p.head, tail.logits, tail.sample, tail.print);
            std::fprintf(stderr,
                         "stats: phases %s per token (over %.0f model positions, %.0f runner steps): layer_seq %.1f, "
                         "front %.1f, attention "
                         "%.1f, ffn %.1f, router %.1f, gather %.1f, experts %.1f (prefetch %.1f), adaptive %.1f, "
                         "tail %.1f, head %.1f, logits_dl %.1f, sample %.1f, print %.1f (ms)\n",
                         what, model_tokens, tail_tokens, 1000.0 * p.layer_seq / mt, 1000.0 * p.front / mt,
                         1000.0 * attention / mt, 1000.0 * p.ffn / mt, 1000.0 * p.router / mt, 1000.0 * p.gather / mt,
                         1000.0 * p.experts / mt, 1000.0 * p.prefetch / mt, 1000.0 * p.adaptive / mt,
                         1000.0 * p.tail / mt, 1000.0 * p.head / mt, 1000.0 * tail.logits / tt,
                         1000.0 * tail.sample / tt, 1000.0 * tail.print / tt);
            if (params.cpu_experts) {
                // A sub-interval of `experts`: the host products overlapped with the resident experts' submission.
                std::fprintf(stderr, "stats: phases %s: of experts, CPU products %.2f s (%.1f ms a position)\n", what,
                             p.cpu, 1000.0 * p.cpu / mt);
            }
        };
        const Gemma4Model::Stats::Phases phases_load = model.stats().phases;
        const double attention_load = model.stats().attention_seconds;

        const auto started = std::chrono::steady_clock::now();
        uint32_t pos = 0;
        // One chunked forward for the initial prompt and for every interactive turn's append: the same path the raw
        // runner uses for its prompt, so --prompt-batch is honoured in both.  `forward` is the per-token graph when
        // batching is off and the batched graph's one-token form when it is on.
        const auto forward_tokens = [&](const std::vector<int32_t>& ids) {
            if (params.prompt_batch == 0) {
                for (const int32_t id : ids) {
                    model.forward(id, pos++);
                }
                return;
            }
            // W1: chunks of --prompt-batch, clamped to what the model's ring allows and to what is left.  The final
            // chunk is usually partial; below 32 tokens it runs one token at a time.
            size_t done = 0;
            while (done < ids.size()) {
                uint32_t chunk = params.prompt_batch;
                if (chunk > model.batch_rows()) chunk = model.batch_rows();
                const size_t left = ids.size() - done;
                if (chunk > left) chunk = static_cast<uint32_t>(left);
                model.forward_batch(ids.data() + done, pos, chunk);
                pos += chunk;
                done += chunk;
            }
        };
        uint64_t adaptive_hits_before = 0, adaptive_misses_before = 0;
        if (params.cpu_adaptive) model.begin_adaptive_prompt();
        forward_tokens(prompt_ids);
        const auto t_prompt_logits = stats ? std::chrono::steady_clock::now() : no_time;
        model.logits().download(logits.data(), sizeof(float) * logits.size());
        if (stats) prompt_tail.logits += since(t_prompt_logits);
        const auto after_prompt = std::chrono::steady_clock::now();
        const Gemma4Model::Stats::Phases phases_prompt = model.stats().phases;
        const double attention_prompt = model.stats().attention_seconds;
        // Workstream A: the prompt's picks are complete; replace the resident set before the first decode token.  The
        // prompt wall above ends before this, and the decode clock (after_prompt) started before it, so the reported
        // decode rate is the net rate including this preload.
        if (params.cpu_adaptive) {
            adaptive_hits_before = model.stats().cache_hits;
            adaptive_misses_before = model.stats().cache_misses;
            model.preload_prompt_hot_set();
        }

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
        const bool chat_format = chat_mode || interactive;
        // One response, from the current logits: the body the raw path always ran, with W5's own end-of-turn check
        // added.  The check is separate from --ignore-eos's logit ban: the flag keeps banning the EOG ids, and a
        // sampled 106/50 ends a turn whether or not that ban is on (when the ban is on those ids cannot be sampled).
        const auto generate_response = [&]() {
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
                const auto t_sample = stats ? std::chrono::steady_clock::now() : no_time;
                if (ignore_eos) {
                    for (const int32_t id : tokenizer.stop_ids()) {
                        if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
                            logits[static_cast<size_t>(id)] = -INFINITY;
                        }
                    }
                }
                const int32_t picked = sampler.pick(logits);
                if (stats) decode_tail.sample += since(t_sample);
                if (chat_format && (picked == turn_end_id || picked == tool_response_id)) {
                    std::fprintf(stderr, "the model ended the turn with token %d after %zu tokens\n", picked,
                                 generated.size());
                    break;
                }
                if (!ignore_eos && tokenizer.is_stop(picked)) {
                    std::fprintf(stderr, "the model picked the end-of-generation token %d after %zu tokens\n", picked,
                                 generated.size());
                    break;
                }
                const auto t_print = stats ? std::chrono::steady_clock::now() : no_time;
                generated.push_back(picked);
                all.push_back(picked);
                const std::string text = tokenizer.decode(all);
                if (text.size() > printed.size()) {
                    text_out.append(text, printed.size(), std::string::npos);
                    std::fwrite(text.data() + printed.size(), 1, text.size() - printed.size(), stdout);
                    printed = text;
                }
                if (stats) decode_tail.print += since(t_print);
                if (step + 1 >= generate) break;   // the last token's logits are never needed
                const uint32_t row = pos;
                model.forward(picked, pos++);
                const auto t_logits = stats ? std::chrono::steady_clock::now() : no_time;
                model.logits().download(logits.data(), sizeof(float) * logits.size());
                if (stats) decode_tail.logits += since(t_logits);
                ++forwarded;
                row_hash(row, picked);
                if (dump_top > 0) {
                    const auto top = sampler.top(logits, dump_top);
                    std::fprintf(stderr, "logits after %u positions:", pos);
                    for (const auto& c : top) {
                        std::fprintf(stderr, " %d:%.6f(%.4f)", c.id, c.logit, c.prob);
                    }
                    std::fprintf(stderr, "\n");
                }
            }
        };

        // W4b: the sequential verify-first loop.  A window is [t, d0, ..., d(T-2)] with T <= spec+1: the draft's
        // T-1 chained guesses from the known token t, then the target's forward of each row at pos..pos+T-1.  The
        // accept keeps the longest prefix whose next draft is the target's pick; the target's pick at the mismatch
        // (the bonus) is emitted too, and the next window starts from it.  The target's hidden after the last
        // accepted input row seeds the next window's first draft; a rejected guess is never forwarded here, so it
        // leaves no row.  The draft has no KV; it reads the target's committed rows.
        const auto generate_spec = [&]() {
            const auto pick = [&]() -> int32_t {
                const auto t_sample = stats ? std::chrono::steady_clock::now() : no_time;
                if (ignore_eos) {
                    for (const int32_t id : tokenizer.stop_ids()) {
                        if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
                            logits[static_cast<size_t>(id)] = -INFINITY;
                        }
                    }
                }
                const int32_t id = sampler.pick(logits);
                if (stats) decode_tail.sample += since(t_sample);
                return id;
            };
            const auto emit = [&](int32_t id) {
                const auto t_print = stats ? std::chrono::steady_clock::now() : no_time;
                generated.push_back(id);
                all.push_back(id);
                const std::string text = tokenizer.decode(all);
                if (text.size() > printed.size()) {
                    text_out.append(text, printed.size(), std::string::npos);
                    std::fwrite(text.data() + printed.size(), 1, text.size() - printed.size(), stdout);
                    printed = text;
                }
                if (stats) decode_tail.print += since(t_print);
            };
            if (generate <= 0) return;
            if (pos >= ctx) {
                std::fprintf(stderr, "stopping at --ctx %u: the token at position %u would need a %u-th row\n", ctx,
                             pos, pos + 1);
                return;
            }
            int32_t t = pick();
            if (chat_format && (t == turn_end_id || t == tool_response_id)) {
                std::fprintf(stderr, "the model ended the turn with token %d after %zu tokens\n", t,
                             generated.size());
                return;
            }
            if (!ignore_eos && tokenizer.is_stop(t)) {
                std::fprintf(stderr, "the model picked the end-of-generation token %d after %zu tokens\n", t,
                             generated.size());
                return;
            }
            emit(t);
            double spec_draft_seconds = 0.0;
            double spec_verify_seconds = 0.0;
            uint64_t spec_windows = 0;
            uint64_t spec_drafts = 0;
            uint64_t spec_accepted = 0;
            std::vector<float> next_h;   // the batched verify's accepted hidden row; empty = the target's hidden
            while (generated.size() < static_cast<size_t>(generate)) {
                if (pos >= ctx) {
                    std::fprintf(stderr,
                                 "stopping at --ctx %u: the token at position %u would need a %u-th row\n", ctx, pos,
                                 pos + 1);
                    break;
                }
                const size_t room = static_cast<size_t>(generate) - generated.size();
                uint32_t T = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(spec) + 1, room));
                if (T == 0) break;
                if (pos + T > ctx) T = ctx - pos;
                if (T == 0) break;
                const uint32_t p = pos;
                const auto wrong_of = [&](int32_t id) -> int32_t {
                    return (id + 1) % static_cast<int32_t>(model.vocab());
                };
                const auto t_draft = stats ? std::chrono::steady_clock::now() : no_time;
                std::vector<int32_t> window(T);
                window[0] = t;
                // The sequential path starts from the target's hidden (nullptr); the batched path from the previous
                // verify's accepted hidden row, which is what the target's `hidden` would hold.
                std::vector<float> h = next_h;
                if (!spec_oracle) {
                    const strata::vk::Gemma4DraftTarget target = model.draft_target();
                    for (uint32_t i = 1; i < T; ++i) {
                        const float* hp = h.empty() ? nullptr : h.data();
                        const auto r = draft->step(target, window[i - 1], p, hp);
                        window[i] = r.argmax;
                        h = r.h_next;
                    }
                    if (spec_corrupt >= 0 && static_cast<uint32_t>(spec_corrupt) + 1 < T) {
                        const size_t at = static_cast<size_t>(spec_corrupt) + 1;
                        window[at] = wrong_of(window[at]);
                    }
                }
                if (stats) spec_draft_seconds += since(t_draft);
                const auto t_verify = stats ? std::chrono::steady_clock::now() : no_time;
                std::vector<int32_t> outv(T);
                uint32_t a = 0;
                if (spec_batched) {
                    if (spec_oracle) {
                        // The batched verify needs the whole window before the call; the oracle's drafts are the
                        // target's own continuation, so run its plain decode over the window first.  The verify then
                        // writes the same rows again (and the corrupted one), so the state it leaves is the one the
                        // sequential path would have written.
                        for (uint32_t i = 1; i < T; ++i) {
                            model.forward(window[i - 1], p + i - 1);
                            model.logits().download(logits.data(), sizeof(float) * logits.size());
                            ++forwarded;
                            window[i] = pick();
                        }
                        if (spec_corrupt >= 0 && static_cast<uint32_t>(spec_corrupt) + 1 < T) {
                            const size_t at = static_cast<size_t>(spec_corrupt) + 1;
                            window[at] = wrong_of(window[at]);
                        }
                    }
                    std::vector<int32_t> verify_argmax;
                    std::vector<float> verify_logits;
                    std::vector<float> verify_hidden;
                    model.verify_batch(window.data(), p, T, verify_argmax, verify_logits, verify_hidden);
                    forwarded += T;
                    for (uint32_t i = 0; i < T; ++i) {
                        const size_t base = static_cast<size_t>(i) * logits.size();
                        std::copy(verify_logits.begin() + base, verify_logits.begin() + base + logits.size(),
                                  logits.begin());
                        verify_row_hash(p + i, window[i],
                                        verify_hidden.data() + static_cast<size_t>(i) * model.n_embd());
                        if (dump_top > 0) {
                            const auto top = sampler.top(logits, dump_top);
                            std::fprintf(stderr, "logits after %u positions:", p + i + 1);
                            for (const auto& c : top) {
                                std::fprintf(stderr, " %d:%.6f(%.4f)", c.id, c.logit, c.prob);
                            }
                            std::fprintf(stderr, "\n");
                        }
                        outv[i] = pick();
                        a = i;
                        if (i + 1 >= T) break;
                        // The stop rule is the sequential one; the graph has already written the rows after this
                        // one, but they are beyond the committed position and the next window overwrites them.
                        if ((chat_format && (outv[i] == turn_end_id || outv[i] == tool_response_id)) ||
                            (!ignore_eos && tokenizer.is_stop(outv[i]))) {
                            break;
                        }
                        if (window[i + 1] != outv[i]) break;
                    }
                    // The accepted row's hidden for the next window's first draft.  The verify wrote the rows after
                    // it too; the next window starts at p+a+1 and overwrites them from the committed position.
                    next_h.assign(verify_hidden.begin() + static_cast<size_t>(a) * model.n_embd(),
                                  verify_hidden.begin() + static_cast<size_t>(a + 1) * model.n_embd());
                    verify_ring_hash(p + a);
                } else {
                    for (uint32_t i = 0; i < T; ++i) {
                        model.forward(window[i], p + i);
                        const auto t_logits = stats ? std::chrono::steady_clock::now() : no_time;
                        model.logits().download(logits.data(), sizeof(float) * logits.size());
                        if (stats) decode_tail.logits += since(t_logits);
                        ++forwarded;
                        row_hash(p + i, window[i]);
                        if (dump_top > 0) {
                            const auto top = sampler.top(logits, dump_top);
                            std::fprintf(stderr, "logits after %u positions:", p + i + 1);   // as the plain path counts
                            for (const auto& c : top) {
                                std::fprintf(stderr, " %d:%.6f(%.4f)", c.id, c.logit, c.prob);
                            }
                            std::fprintf(stderr, "\n");
                        }
                        outv[i] = pick();
                        a = i;
                        if (i + 1 >= T) break;
                        if (spec_oracle) {
                            // The oracle's next window token is the target's own pick; the corrupt flag replaces it
                            // with the next id, so the check at depth N fails and the corrupted row is never forwarded.
                            int32_t next = outv[i];
                            if (spec_corrupt >= 0 && static_cast<int32_t>(i) == spec_corrupt) next = wrong_of(outv[i]);
                            window[i + 1] = next;
                        }
                        // W4B2-2: a stop picked at this row ends the window before any later draft is forwarded.
                        if ((chat_format && (outv[i] == turn_end_id || outv[i] == tool_response_id)) ||
                            (!ignore_eos && tokenizer.is_stop(outv[i]))) {
                            break;
                        }
                        if (window[i + 1] != outv[i]) break;
                    }
                }
                if (stats) {
                    spec_verify_seconds += since(t_verify);
                    ++spec_windows;
                    spec_drafts += T - 1;
                    spec_accepted += std::min<uint32_t>(a, T - 1);
                }
                if (spec_follow) {
                    const uint32_t shown = (spec_oracle && !spec_batched) ? std::min<uint32_t>(a + 2, T) : T;
                    std::fprintf(stderr, "spec: p %u window", p);
                    for (uint32_t i = 0; i < shown; ++i) std::fprintf(stderr, " %d", window[i]);
                    std::fprintf(stderr, "; outv");
                    for (uint32_t i = 0; i <= a; ++i) std::fprintf(stderr, " %d", outv[i]);
                    std::fprintf(stderr, "; accepted %u of %u\n", a + 1, T);
                }
                bool stop = false;
                for (uint32_t i = 0; i <= a; ++i) {
                    const int32_t id = outv[i];
                    // The plain loop stops before picking a token once -n is reached or the position is `ctx`; the
                    // window must do the same, or its last bonus (the token at p+T) would be emitted past the cache.
                    if (generated.size() >= static_cast<size_t>(generate)) break;
                    if (p + i + 1 >= ctx) {
                        std::fprintf(stderr,
                                     "stopping at --ctx %u: the token at position %u would need a %u-th row\n", ctx,
                                     p + i + 1, p + i + 2);
                        stop = true;
                        break;
                    }
                    if (chat_format && (id == turn_end_id || id == tool_response_id)) {
                        std::fprintf(stderr, "the model ended the turn with token %d after %zu tokens\n", id,
                                     generated.size());
                        stop = true;
                        break;
                    }
                    if (!ignore_eos && tokenizer.is_stop(id)) {
                        std::fprintf(stderr, "the model picked the end-of-generation token %d after %zu tokens\n", id,
                                     generated.size());
                        stop = true;
                        break;
                    }
                    emit(id);
                }
                if (stop || generated.size() >= static_cast<size_t>(generate)) break;
                // outv[a] is the bonus (or the last accepted draft); the next window starts from it, the
                // already-emitted known token at p+a+1.
                t = outv[a];
                pos = p + a + 1;
            }
            if (stats) {
                const double windows = spec_windows > 0 ? static_cast<double>(spec_windows) : 1.0;
                const double rate = spec_drafts > 0 ? 100.0 * static_cast<double>(spec_accepted) /
                                                          static_cast<double>(spec_drafts)
                                                    : 0.0;
                std::fprintf(stderr,
                             "stats: spec %s: %llu windows, %llu of %llu drafts accepted (%.1f%%), draft %.2f s "
                             "(%.1f ms/window), verify %.2f s (%.1f ms/window), %.2f s together\n",
                             spec_batched ? "batched" : "sequential", static_cast<unsigned long long>(spec_windows),
                             static_cast<unsigned long long>(spec_accepted),
                             static_cast<unsigned long long>(spec_drafts), rate, spec_draft_seconds,
                             1000.0 * spec_draft_seconds / windows, spec_verify_seconds,
                             1000.0 * spec_verify_seconds / windows, spec_draft_seconds + spec_verify_seconds);
            }
        };

        uint32_t turns = 1;
        if (!interactive) {
            if (spec == 0) {
                generate_response();
            } else {
                generate_spec();
            }
        } else {
            generate_response();   // the first user turn, read before the model loaded
            std::fprintf(stdout, "\n");
            std::fflush(stdout);
            for (;;) {
                // The response loop can stop after pushing a token without forwarding it (the -n limit).  A next turn
                // must start from a cache that holds every token of the conversation, so forward the missing tail.
                while (all.size() > pos) {
                    model.forward(all[pos], pos++);
                }
                std::fprintf(stderr, "user> ");
                std::fflush(stderr);
                std::string line;
                if (!std::getline(std::cin, line)) break;
                if (line.empty()) continue;
                if (line == "exit" || line == "quit" || line == "/exit" || line == "/quit") break;
                const std::string append_text = strata::vk::format_next_turn(line, !no_think);
                const std::vector<int32_t> append_ids = tokenizer.encode(append_text, false);
                if (append_ids.empty()) continue;
                if (!strata::vk::next_turn_fits(pos, append_ids.size(), ctx)) {
                    const uint32_t left = pos < ctx ? ctx - pos : 0;
                    std::fprintf(stderr,
                                 "interactive: the next turn needs %zu tokens (its markers and generation prompt "
                                 "included), but only %u of --ctx %u remain; stopping before the k/v cache overflows. "
                                 "Start a new session or raise --ctx.\n",
                                 append_ids.size(), left, ctx);
                    break;
                }
                const auto t_append = std::chrono::steady_clock::now();
                forward_tokens(append_ids);
                const auto t_logits = stats ? std::chrono::steady_clock::now() : no_time;
                model.logits().download(logits.data(), sizeof(float) * logits.size());
                if (stats) decode_tail.logits += since(t_logits);
                all.insert(all.end(), append_ids.begin(), append_ids.end());
                printed = tokenizer.decode(all);
                const double append_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_append).count();
                ++turns;
                std::fprintf(stderr, "interactive: turn %u: %zu appended tokens in %.2f s, %u of --ctx %u positions used\n",
                             turns, append_ids.size(), append_seconds, pos, ctx);
                generate_response();
                std::fprintf(stdout, "\n");
                std::fflush(stdout);
            }
        }
        std::fflush(stdout);
        const auto finished = std::chrono::steady_clock::now();
        const double decode_seconds = std::chrono::duration<double>(finished - after_prompt).count();
        const Gemma4Model::Stats::Phases phases_all = model.stats().phases;
        const double attention_all = model.stats().attention_seconds;

        if (interactive) {
            const double session_seconds = std::chrono::duration<double>(finished - started).count();
            std::fprintf(stderr,
                         "interactive: %u turns, %zu response tokens, %u of --ctx %u positions used, %.1f s total\n",
                         turns, generated.size(), pos, ctx, session_seconds);
        }

        if (!dump_text.empty()) write_file(dump_text, text_out);
        if (!params.expert_use_out.empty()) {
            model.write_expert_use(params.expert_use_out);
            std::fprintf(stderr, "expert use: wrote %s\n", params.expert_use_out.c_str());
        }
        if (!dump_ids.empty()) {
            std::string line;
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i != 0) line.push_back(',');
                line += std::to_string(generated[i]);
            }
            line.push_back('\n');
            write_file(dump_ids, line);
        }
        if (stats && !interactive) {
            const Gemma4Model::Stats& s = model.stats();
            const double load = s.load_seconds;
            const double prefill = std::chrono::duration<double>(after_prompt - started).count();
            std::fprintf(stderr,
                         "stats: load %.1f s; prompt %zu tokens in %.2f s (%.2f tokens/s); decode %u positions in "
                         "%.2f s (%.2f positions/s, %.0f ms/position); %zu tokens generated (%.2f tokens/s)\n",
                         load, prompt_ids.size(), prefill,
                         static_cast<double>(prompt_ids.size()) / (prefill > 0 ? prefill : 1.0), forwarded,
                         decode_seconds, decode_seconds > 0 ? forwarded / decode_seconds : 0.0,
                         forwarded > 0 ? 1000.0 * decode_seconds / forwarded : 0.0, generated.size(),
                         decode_seconds > 0 ? static_cast<double>(generated.size()) / decode_seconds : 0.0);
            // W1 Milestone 3's attention cost: only the batched graph times its attention sequences (the serial graph
            // does not), so a serial run would print a misleading zero; the line is printed only when --prompt-batch
            // was asked for, and labelled as the batched path's.
            if (params.prompt_batch != 0) {
                const double positions = static_cast<double>(pos > 0 ? pos : 1);
                std::fprintf(stderr, "stats: batched attention %.2f s (%.2f ms/position of the %zu prompt tokens)\n",
                             s.attention_seconds, 1000.0 * s.attention_seconds / positions, prompt_ids.size());
            }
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
            if (params.cpu_experts) {
                const double picks = static_cast<double>(s.cache_hits + s.cache_misses);
                std::fprintf(stderr,
                             "stats: CPU experts: %llu picks on the CPU, %llu on the card (%.1f%% resident), %.1f CPU "
                             "experts and %.2f s on the host per position\n",
                             static_cast<unsigned long long>(s.cpu_experts),
                             static_cast<unsigned long long>(s.cache_hits),
                             picks > 0 ? 100.0 * static_cast<double>(s.cache_hits) / picks : 0.0,
                             static_cast<double>(s.cpu_experts) / positions, s.phases.cpu / positions);
                std::fprintf(stderr,
                             "stats: CPU experts: %llu resident experts (%.1f GiB) in the device caches, %.1f s of the "
                             "load; no expert weight was gathered or copied in the run\n",
                             static_cast<unsigned long long>(s.cpu_resident_experts),
                             static_cast<double>(s.cpu_resident_bytes) / (1024.0 * 1024.0 * 1024.0),
                             s.cpu_resident_seconds);
                if (params.cpu_adaptive) {
                    const uint64_t decode_hits = s.cache_hits - adaptive_hits_before;
                    const uint64_t decode_misses = s.cache_misses - adaptive_misses_before;
                    const double decode_picks = static_cast<double>(decode_hits + decode_misses);
                    std::fprintf(stderr,
                                 "stats: CPU adaptive: %llu expert slots (%.1f MB copied) preloaded after the prompt in "
                                 "%.2f s; decode resident %.1f%% (%llu hits, %llu misses); the decode wall includes "
                                 "the preload\n",
                                 static_cast<unsigned long long>(s.cpu_adaptive_experts),
                                 static_cast<double>(s.cpu_adaptive_bytes) / (1024.0 * 1024.0), s.phases.adaptive,
                                 decode_picks > 0 ? 100.0 * static_cast<double>(decode_hits) / decode_picks : 0.0,
                                 static_cast<unsigned long long>(decode_hits),
                                 static_cast<unsigned long long>(decode_misses));
                }
                if (s.cpu_batch_x_bytes != 0 || s.cpu_batch_out_bytes != 0) {
                    std::fprintf(stderr,
                                 "stats: CPU batch: %.1f MB batch input rows read back, %.1f MB compact outputs "
                                 "uploaded; no expert weights crossed PCIe\n",
                                 static_cast<double>(s.cpu_batch_x_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(s.cpu_batch_out_bytes) / (1024.0 * 1024.0));
                }
            }
            // W3 step 2: the prefetch's own accounting.  `prefetched_experts` is what was gathered ahead (right or
            // wrong); `prefetch_used` is the picks that found their expert already in the arena, i.e. the misses the
            // prefetch took off the token's critical path.  The previous-picks line tests the doc's predictor idea: a
            // pick that is still resident is one a previous-picks predictor could not have helped with.
            if (params.prefetch_experts != 0) {
                const double used = static_cast<double>(s.prefetch_used);
                const double ahead = static_cast<double>(s.prefetched_experts);
                const double misses = static_cast<double>(s.cache_misses);
                std::fprintf(stderr,
                             "stats: prefetch: %llu experts (%.1f MB) gathered ahead, %llu of them used by a miss "
                             "(%.1f%% of the prefetch, %.1f%% of %llu misses); previous token's picks still resident: "
                             "%llu of %llu\n",
                             static_cast<unsigned long long>(s.prefetched_experts),
                             static_cast<double>(s.prefetched_bytes) / (1024.0 * 1024.0),
                             static_cast<unsigned long long>(s.prefetch_used), ahead > 0 ? 100.0 * used / ahead : 0.0,
                             misses > 0 ? 100.0 * used / misses : 0.0,
                             static_cast<unsigned long long>(s.cache_misses),
                             static_cast<unsigned long long>(s.previous_picks_seen - s.previous_picks_nonresident),
                             static_cast<unsigned long long>(s.previous_picks_seen));
            }
            // W3 step 1: the phase table.  The model's own phases are filled because --stats set phase_timing above;
            // the prompt and decode sections are deltas around the snapshots taken after the load and after the prefill.
            const double prompt_wall = std::chrono::duration<double>(after_prompt - started).count();
            print_phases("prompt", minus_phases(phases_prompt, phases_load), attention_prompt - attention_load,
                         prompt_tail, static_cast<double>(prompt_ids.size()), static_cast<double>(prompt_ids.size()),
                         prompt_wall);
            print_phases("decode", minus_phases(phases_all, phases_prompt), attention_all - attention_prompt,
                         decode_tail, static_cast<double>(forwarded), static_cast<double>(generated.size()),
                         decode_seconds);
        }
        std::fprintf(stderr, "\n%zu tokens generated\n", generated.size());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
