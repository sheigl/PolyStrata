// gemma4_chat.cpp - see gemma4_chat.hpp.  The template's text-turn branches, transcribed.
#include "gemma4_chat.hpp"

#include <cstring>
#include <stdexcept>

namespace strata::vk {
namespace {

constexpr const char* kChannel = "<|channel>";
constexpr const char* kChannelEnd = "<channel|>";

// llama.cpp's minja trim, measured through /apply-template: it strips ASCII whitespace only (space, tab, LF, VT, FF,
// CR) and keeps a leading or trailing non-ASCII space - NBSP U+00A0, em space U+2003 and ideographic space U+3000 were
// all kept.  This matches that, deliberately not Python's str.strip(), which would remove those too.
bool ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string trim(const std::string& text) {
    size_t first = 0;
    while (first < text.size() && ascii_space(text[first])) ++first;
    size_t last = text.size();
    while (last > first && ascii_space(text[last - 1])) --last;
    return text.substr(first, last - first);
}

// The template's strip_thinking macro: split the text on `<channel|>`, keep everything before the first `<|channel>`
// in each part, and concatenate.  The macro trims at the end; the caller trims as well, so this returns the untrimmed
// concatenation and its result is idempotent under trim.
std::string strip_thinking(const std::string& text) {
    std::string out;
    size_t begin = 0;
    for (;;) {
        const size_t close = text.find(kChannelEnd, begin);
        const size_t end = close == std::string::npos ? text.size() : close;
        const size_t open = text.find(kChannel, begin);
        if (open != std::string::npos && open < end) {
            out.append(text, begin, open - begin);
        } else {
            out.append(text, begin, end - begin);
        }
        if (close == std::string::npos) break;
        begin = close + std::strlen(kChannelEnd);
    }
    return out;
}

}  // namespace

std::string format(const std::string& system, const std::vector<Turn>& turns, bool add_generation_prompt,
                   bool enable_thinking, bool has_system) {
    if (!has_system && !system.empty()) {
        throw std::invalid_argument("gemma4_chat: format() got a system string with has_system = false");
    }
    std::string out;

    // The template's system/tool-definitions block.  Tools are out of scope, so the condition is enable_thinking or
    // a system message being present.  With thinking off and no system message there is no block; an explicitly empty
    // system message (has_system true, system "") still emits `<|turn>system\n<turn|>\n`.
    if (has_system || enable_thinking) {
        out += "<|turn>system\n";
        if (enable_thinking) out += "<|think|>\n";
        out += trim(system);
        out += "<turn|>\n";
    }

    bool have_previous = false;
    bool previous_assistant = false;
    for (const Turn& turn : turns) {
        // The template suppresses a second `<|turn>model` header for a model message that continues the previous
        // model message (its prev_nt scan skips tool messages; there are none here).
        if (!(turn.assistant && have_previous && previous_assistant)) {
            out += turn.assistant ? "<|turn>model\n" : "<|turn>user\n";
        }
        out += turn.assistant ? trim(strip_thinking(turn.text)) : trim(turn.text);
        out += "<turn|>\n";
        have_previous = true;
        previous_assistant = turn.assistant;
    }

    if (add_generation_prompt) {
        out += "<|turn>model\n";
        if (!enable_thinking) out += "<|channel>thought\n<channel|>";
    }
    return out;
}

std::string format_next_turn(const std::string& user, bool enable_thinking) {
    // The generated stop token (106, <turn|>) was sampled but not forwarded, so the model turn is completed here.
    std::string out = "<turn|>\n<|turn>user\n";
    out += trim(user);
    out += "<turn|>\n<|turn>model\n";
    if (!enable_thinking) out += "<|channel>thought\n<channel|>";
    return out;
}

bool next_turn_fits(uint32_t pos, std::size_t append_tokens, uint32_t ctx) {
    return static_cast<uint64_t>(pos) + static_cast<uint64_t>(append_tokens) <= static_cast<uint64_t>(ctx);
}

}  // namespace strata::vk
