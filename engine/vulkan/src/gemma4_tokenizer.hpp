// gemma4_tokenizer.hpp - Gemma 4's text tokenizer, read from the GGUF's own vocabulary.
//
// Gemma 4 stores a sentencepiece-style BPE vocabulary: tokens are raw UTF-8 with U+2581 (▁, "escaped space") for a
// space, a miss falls back to the file's <0xXX> byte tokens, and the chat markers are ordinary vocabulary entries.
// This follows llama.cpp's llama-vocab.cpp for tokenizer.ggml.model "gemma4" and pre-tokenizer GEMMA4:
//
//   - the text is cut around the file's special tokens, longest spelling first (a literal substring search);
//   - BOS is added (llama.cpp forces add_bos for gemma4, even when the file says otherwise);
//   - in the remaining text every ASCII space becomes ▁ (tabs and other whitespace stay as they are);
//   - the text is split into runs of newlines and runs of non-newlines, and nothing else;
//   - a whole run of newlines that is itself a vocabulary token is that token, without the merges;
//   - otherwise ranked BPE runs over one symbol per UTF-8 code point (not GPT-2 bytes), merging the lowest rank
//     first and the leftmost pair on a tie;
//   - a merged symbol that is not a token becomes one <0xXX> token per raw byte of its UTF-8.
//
// Decoding puts a space back for every ▁, turns a <0xXX> token into its byte, and prints control, user-defined and
// unknown tokens as their own vocabulary text (llama.cpp prints special tokens when asked to, which the golden
// reference does).  A leading BOS is dropped, so decode(encode(text)) comes back as `text`.  The Inkling tokenizer in
// tokenizer.hpp is a different algorithm (GPT-2 bytes, GPT-4o split) and is separate on purpose.
#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::vk {

class Gemma4Tokenizer {
public:
    // Throws std::runtime_error with the reason when the file is not a Gemma 4 vocabulary.
    static Gemma4Tokenizer load(const gguf::File& file);

    // The token ids of `text`.  `beginning` adds the beginning-of-sequence token, which llama.cpp always adds for
    // gemma4.
    std::vector<int32_t> encode(const std::string& text, bool beginning = true) const;
    // The text of `ids`: ▁ back to a space, <0xXX> to its byte, control and user-defined tokens literal.
    std::string decode(const std::vector<int32_t>& ids) const;

    size_t size() const { return tokens_.size(); }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    const std::string& piece(int32_t id) const;
    // EOS, plus the file's other end-of-generation tokens (<eos>, <turn|>, <|tool_response>) when present.
    bool is_stop(int32_t id) const;
    // The same set as ids, for a caller that has to ban their logits (--ignore-eos) rather than stop on them.
    const std::vector<int32_t>& stop_ids() const { return stops_; }

private:
    // A special token the text is cut around: control, user-defined or unknown type.
    struct Special {
        std::string text;
        int32_t id = -1;
    };

    // A run of text between special tokens (token >= 0) or a raw piece of the input (token == -1).
    struct Fragment {
        int32_t token = -1;
        std::string text;
    };

    // One word of the pre-split through the merge loop; `token >= 0` means it was a whole token already.
    void encode_word(const std::string& word, std::vector<int32_t>& out) const;
    void encode_raw(const std::string& text, std::vector<int32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<int8_t> types_;   // llama's: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte
    std::unordered_map<std::string, int32_t> ids_;
    // The merge ranks: "left\0right" -> array index.  NUL separates the pair because no vocabulary piece holds one.
    std::unordered_map<std::string, int32_t> ranks_;
    std::vector<Special> specials_;   // longest spelling first
    std::vector<int32_t> stops_;
    int32_t byte_ids_[256] = {};
    int32_t bos_ = -1;
    int32_t eos_ = -1;
};

}  // namespace strata::vk
