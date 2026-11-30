// gemma4_chat.hpp - W5's hardcoded rendering of this Gemma 4 file's tokenizer.chat_template.
//
// The file carries a 16,934-byte Jinja template with macros for tools and content parts.  This is the subset its text
// turns use, written from the template itself and verified byte for byte against llama.cpp's minja renderer on
// tests/golden/chat_*.txt (tools/chat_golden.py records how those files were made).  Tools, tool calls, images, audio,
// video and reasoning_content are NOT implemented: the CLI formats plain text turns, and a caller that needs the rest
// must extend this formatter and its goldens rather than assume it.
//
// The rendered string does not start with BOS.  The template emits `bos_token`, but llama.cpp strips it from the
// string and adds BOS as a special token itself (common/chat.cpp:1220-1223); Gemma4Tokenizer::encode(text, true) does
// the same, so `encode(format(...))` has exactly the reference's ids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::vk {

// One text turn.  `assistant` is the template's 'model' role; false is 'user'.  A system message is the separate
// `system` argument of format().
struct Turn {
    bool assistant = false;
    std::string text;
};

// The template's rendering for `system` and `turns`, without the leading BOS.  `has_system` says whether a system
// message is present; `system` is its text, and an empty string is a valid explicit empty system message.  The template
// opens the system block when a system message is present OR `enable_thinking` is on, so a user-only conversation and
// an explicitly empty system message render the same with thinking on and differ with it off (the empty message still
// emits `<|turn>system\n<turn|>\n`).  A non-empty `system` with has_system=false is a caller bug and throws
// std::invalid_argument.  With thinking off the generation prompt carries the empty `<|channel>thought\n<channel|>`,
// exactly as the template does, so the model answers instead of thinking.  The content is trimmed to ASCII whitespace,
// which is what llama.cpp's minja trim does; it keeps a leading/trailing NBSP, em space or ideographic space.  An
// assistant text has its `<|channel>...<channel|>` spans removed first, as the template's strip_thinking macro does.
std::string format(const std::string& system, const std::vector<Turn>& turns, bool add_generation_prompt,
                   bool enable_thinking, bool has_system);

// The append for an interactive session whose KV cache already holds the conversation through the last generated
// token (the stop marker was sampled but not forwarded): the missing `<turn|>` line, the user turn and the next
// generation prompt.  Tokenize it with beginning = false; a tool-response stop is out of scope and treated as an
// ordinary turn end here.
std::string format_next_turn(const std::string& user, bool enable_thinking);

// The interactive context rule: true when the append's tokens still fit from `pos` in a cache of `ctx` rows.  False
// is a refusal, never an overflow: a full layer's KV cache holds exactly `ctx` rows.
bool next_turn_fits(uint32_t pos, std::size_t append_tokens, uint32_t ctx);

}  // namespace strata::vk
