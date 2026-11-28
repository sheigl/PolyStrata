// tokenizer.hpp - the model's text tokenizer, read from the GGUF's own vocabulary.
//
// The reference engine keeps its tokenizer out of C++ on purpose; the Vulkan port needs one to turn a prompt into
// token ids and ids into text, so this reads the file's `tokenizer.ggml.tokens` (201,024 strings for Inkling 2 Mini),
// `tokenizer.ggml.merges` and `tokenizer.ggml.token_type` and runs the same algorithm llama.cpp does for the
// tokenizer's kind: byte-level BPE (GPT-2's byte alphabet), the pre-tokenizer's split, and, while a piece is not a
// token, the merges.
//
// The pre-tokenizer is the GPT-4o split llama.cpp uses for a `tokenizer.ggml.pre` of "inkling2" (llama-vocab.cpp:
// LLAMA_VOCAB_PRE_TYPE_GPT4O): runs of letters split at the upper/lower case boundary (with the marks and the
// non-Latin letters), one to three digits, punctuation runs, and whitespace runs.
#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::vk {

class Tokenizer {
public:
    // Throws std::runtime_error when the file has no vocabulary.
    static Tokenizer load(const gguf::File& file);

    // The token ids of `text`, with the model's beginning-of-sequence token when the file asks for one.
    std::vector<int32_t> encode(const std::string& text, bool beginning = true) const;
    // The text of `ids`: byte tokens through the byte alphabet, control tokens as their own text.
    std::string decode(const std::vector<int32_t>& ids) const;

    size_t size() const { return tokens_.size(); }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    bool add_bos() const { return add_bos_; }
    const std::string& piece(int32_t id) const;

private:
    std::vector<std::string> tokens_;
    std::vector<int32_t> types_;   // llama's: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<std::string, int32_t> ranks_;
    int32_t bos_ = -1, eos_ = -1, unk_ = -1;
    bool add_bos_ = false;
    bool pre_gpt4o_ = true;
};

}  // namespace strata::vk
