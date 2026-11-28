// gemma4_tokenizer.cpp - see gemma4_tokenizer.hpp.
//
// The reference is llama.cpp's llama-vocab.cpp: vocab type BPE with pre-tokenizer GEMMA4 (the "gemma4" branch), the
// special-token partition of tokenizer_st_partition, and the bigram queue of llm_tokenizer_bpe_session.
#include "gemma4_tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <utility>

namespace strata::vk {
namespace {

constexpr const char* kEscapedSpace = "\xE2\x96\x81";   // U+2581 LOWER ONE EIGHTH BLOCK, sentencepiece's "▁"
constexpr size_t kEscapedSpaceLen = 3;

// llama.cpp's unicode_len_utf8: 1, 2, 3 or 4 bytes from the leading byte, and 1 for a stray continuation byte.
size_t codepoint_len(char c) {
    const unsigned char b = static_cast<unsigned char>(c);
    if (b < 0xC0) return 1;
    if (b < 0xE0) return 2;
    if (b < 0xF0) return 3;
    return 4;
}

int32_t hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

// The byte of a <0xXX> token, as llama.cpp's token_to_byte parses it; -1 when the spelling is not that.
int byte_of(const std::string& text) {
    if (text.size() != 6 || text[0] != '<' || text[1] != '0' || text[2] != 'x' || text[5] != '>') return -1;
    const int32_t hi = hex_value(text[3]);
    const int32_t lo = hex_value(text[4]);
    if (hi < 0 || lo < 0) return -1;
    return hi * 16 + lo;
}

int32_t id_of(const gguf::File& file, const char* key, int32_t fallback) {
    constexpr uint64_t kMissing = static_cast<uint64_t>(-1);
    const uint64_t v = file.meta_u64(key, kMissing);
    return v == kMissing ? fallback : static_cast<int32_t>(v);
}

// The GGUF's tokenizer.ggml.token_type: llama's 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte.
// The shared reader skips tokenizer.* integer arrays to keep the vocabulary's 262144 entries out of memory, so this
// one key is decoded here from the file it already opened and validated.  Nothing else is read.
std::vector<int8_t> read_token_types(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot reopen " + path + " to read the token types");
    const auto fail = [&path]() -> void { throw std::runtime_error("cannot read the metadata of " + path); };
    const auto width_of = [](uint32_t type) -> uint64_t {
        switch (type) {
            case 0: case 1: case 7: return 1;      // uint8, int8, bool
            case 2: case 3: return 2;              // uint16, int16
            case 4: case 5: case 6: return 4;      // uint32, int32, float32
            case 10: case 11: case 12: return 8;   // uint64, int64, float64
            default: return 0;
        }
    };
    auto take = [&](uint64_t n) -> uint64_t {
        uint64_t value = 0;
        if (n > sizeof value) fail();
        if (!in.read(reinterpret_cast<char*>(&value), static_cast<std::streamsize>(n))) fail();
        return value;
    };
    const auto skip_bytes = [&](uint64_t n) -> void {
        if (!in.seekg(static_cast<std::streamoff>(n), std::ios::cur)) fail();
    };
    const auto read_string = [&]() -> std::string {
        const uint64_t n = take(8);
        std::string text(static_cast<size_t>(n), '\0');
        if (n > 0 && !in.read(text.data(), static_cast<std::streamsize>(n))) fail();
        return text;
    };

    char magic[4] = {};
    if (!in.read(magic, sizeof magic) || std::memcmp(magic, "GGUF", 4) != 0) fail();
    (void)take(4);   // the version, already checked by gguf::File::open
    (void)take(8);   // tensor count
    const uint64_t kv_count = take(8);
    if (kv_count > 1'000'000) fail();

    for (uint64_t i = 0; i < kv_count; ++i) {
        const std::string key = read_string();
        const uint32_t type = static_cast<uint32_t>(take(4));
        if (type == 9) {   // array
            const uint32_t element = static_cast<uint32_t>(take(4));
            const uint64_t count = take(8);
            if (key == "tokenizer.ggml.token_type") {
                const uint64_t width = width_of(element);
                if (width == 0 || count > 10'000'000) fail();
                std::vector<int8_t> types;
                types.reserve(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    types.push_back(static_cast<int8_t>(take(width)));
                }
                return types;
            }
            if (element == 8) {   // an array of strings: each one is length-prefixed
                for (uint64_t j = 0; j < count; ++j) {
                    skip_bytes(take(8));
                }
            } else {
                const uint64_t width = width_of(element);
                if (width == 0 || count > (UINT64_MAX / width)) fail();
                skip_bytes(count * width);
            }
        } else if (type == 8) {   // a string value
            skip_bytes(take(8));
        } else {
            const uint64_t width = width_of(type);
            if (width == 0) fail();
            skip_bytes(width);
        }
    }
    throw std::runtime_error("the file has no tokenizer.ggml.token_type");
}

}  // namespace

Gemma4Tokenizer Gemma4Tokenizer::load(const gguf::File& file) {
    Gemma4Tokenizer t;

    const std::string& model = file.meta_string("tokenizer.ggml.model");
    if (model != "gemma4") {
        throw std::runtime_error("the file's tokenizer.ggml.model is \"" + model + "\", not \"gemma4\"");
    }

    t.tokens_ = file.meta_strings("tokenizer.ggml.tokens");
    if (t.tokens_.empty()) {
        throw std::runtime_error("the file has no tokenizer.ggml.tokens");
    }
    std::vector<int8_t> types = read_token_types(file.path());
    if (types.size() < t.tokens_.size()) {
        throw std::runtime_error("tokenizer.ggml.token_type has " + std::to_string(types.size()) +
                                 " entries for " + std::to_string(t.tokens_.size()) + " tokens");
    }
    t.types_ = std::move(types);

    const auto merges = file.meta_strings("tokenizer.ggml.merges");
    if (merges.empty()) {
        throw std::runtime_error("the file has no tokenizer.ggml.merges");
    }

    // The id of each token, last entry wins, as llama.cpp's token_to_id does.
    for (size_t i = 0; i < t.tokens_.size(); ++i) {
        t.ids_[t.tokens_[i]] = static_cast<int32_t>(i);
    }

    // The merge ranks: the array index is the rank.  llama.cpp splits at the first space at or after byte 1, because
    // the pair is written "left right" and no gemma4 piece holds a literal space (spaces are ▁).
    for (size_t i = 0; i < merges.size(); ++i) {
        const std::string& merge = merges[i];
        const size_t sep = merge.size() > 1 ? merge.find(' ', 1) : std::string::npos;
        const std::string left = merge.substr(0, sep);
        const std::string right = sep == std::string::npos ? std::string() : merge.substr(sep + 1);
        if (left.find('\0') != std::string::npos || right.find('\0') != std::string::npos) {
            throw std::runtime_error("a tokenizer.ggml.merges entry holds a NUL byte, which this merge table cannot key");
        }
        std::string key;
        key.reserve(left.size() + 1 + right.size());
        key += left;
        key.push_back('\0');
        key += right;
        t.ranks_.emplace(std::move(key), static_cast<int32_t>(i));   // first rank wins, as llama.cpp's emplace does
    }

    // The <0xXX> byte fallback, one lookup table so a miss over raw UTF-8 costs no formatting.
    for (int32_t& id : t.byte_ids_) {
        id = -1;
    }
    for (size_t i = 0; i < t.tokens_.size(); ++i) {
        if (t.types_[i] != 6) continue;
        const int byte = byte_of(t.tokens_[i]);
        if (byte >= 0 && t.byte_ids_[byte] < 0) t.byte_ids_[byte] = static_cast<int32_t>(i);
    }

    t.bos_ = id_of(file, "tokenizer.ggml.bos_token_id", -1);
    t.eos_ = id_of(file, "tokenizer.ggml.eos_token_id", -1);
    if (t.bos_ < 0 || static_cast<size_t>(t.bos_) >= t.tokens_.size()) {
        throw std::runtime_error("the file has no usable tokenizer.ggml.bos_token_id");
    }

    // The tokens the text is cut around: llama.cpp's cache of control, user-defined and unknown tokens, longest
    // spelling first so an overlapping shorter special cannot win.  Ties go by id so the order is deterministic.
    for (size_t i = 0; i < t.tokens_.size(); ++i) {
        const int8_t type = t.types_[i];
        if (type != 2 && type != 3 && type != 4) continue;
        if (t.tokens_[i].empty()) continue;
        t.specials_.push_back({t.tokens_[i], static_cast<int32_t>(i)});
    }
    std::sort(t.specials_.begin(), t.specials_.end(), [](const Special& a, const Special& b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    // End of generation: EOS and the names llama.cpp adds to its EOG set for gemma4.
    if (t.eos_ >= 0) t.stops_.push_back(t.eos_);
    for (const char* name : {"<eos>", "<turn|>", "<|tool_response>"}) {
        const auto it = t.ids_.find(name);
        if (it != t.ids_.end() && std::find(t.stops_.begin(), t.stops_.end(), it->second) == t.stops_.end()) {
            t.stops_.push_back(it->second);
        }
    }

    return t;
}

const std::string& Gemma4Tokenizer::piece(int32_t id) const {
    static const std::string empty;
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return empty;
    return tokens_[static_cast<size_t>(id)];
}

bool Gemma4Tokenizer::is_stop(int32_t id) const {
    return std::find(stops_.begin(), stops_.end(), id) != stops_.end();
}

std::vector<int32_t> Gemma4Tokenizer::encode(const std::string& text, bool beginning) const {
    std::vector<int32_t> out;
    if (beginning && bos_ >= 0) {
        out.push_back(bos_);   // llama.cpp forces add_bos for gemma4; the file's own flag is not consulted
    }
    if (text.empty()) return out;

    // Cut the text around the special tokens, one spelling at a time and longest first, which is what llama.cpp's
    // tokenizer_st_partition does.  A single left-to-right scan is not the same thing: with overlapping spellings
    // the reference lets the longer one win even when it starts later.
    std::vector<Fragment> fragments;
    fragments.push_back({-1, text});
    for (const Special& special : specials_) {
        std::vector<Fragment> next;
        next.reserve(fragments.size());
        for (Fragment& fragment : fragments) {
            if (fragment.token >= 0) {
                next.push_back(std::move(fragment));
                continue;
            }
            size_t start = 0;
            while (true) {
                const size_t match = fragment.text.find(special.text, start);
                if (match == std::string::npos) break;
                if (match > start) next.push_back({-1, fragment.text.substr(start, match - start)});
                next.push_back({special.id, std::string()});
                start = match + special.text.size();
            }
            if (start < fragment.text.size()) next.push_back({-1, fragment.text.substr(start)});
        }
        fragments = std::move(next);
    }

    for (const Fragment& fragment : fragments) {
        if (fragment.token >= 0) {
            out.push_back(fragment.token);
        } else {
            encode_raw(fragment.text, out);
        }
    }
    return out;
}

void Gemma4Tokenizer::encode_raw(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    // Only the ASCII space becomes ▁.  A tab, CR or any other whitespace stays the byte it was.
    std::string escaped;
    escaped.reserve(text.size() + text.size() / 4 + 1);
    for (const char c : text) {
        if (c == ' ') {
            escaped += kEscapedSpace;
        } else {
            escaped.push_back(c);
        }
    }
    // The pre-tokenizer's whole rule: runs of newlines and runs of everything else.
    size_t at = 0;
    while (at < escaped.size()) {
        const bool newline = escaped[at] == '\n';
        size_t end = at + 1;
        while (end < escaped.size() && (escaped[end] == '\n') == newline) {
            ++end;
        }
        encode_word(escaped.substr(at, end - at), out);
        at = end;
    }
}

void Gemma4Tokenizer::encode_word(const std::string& word, std::vector<int32_t>& out) const {
    if (word.empty()) return;

    // A run of newlines that is itself a vocabulary token is emitted as is, without the merges (llama.cpp's gemma4
    // fix for newline runs such as "\n\n\n").
    if (word.find_first_not_of('\n') == std::string::npos) {
        const auto whole = ids_.find(word);
        if (whole != ids_.end()) {
            out.push_back(whole->second);
            return;
        }
    }

    // One symbol per code point over the raw UTF-8; every symbol is a contiguous range of `word`, so a merge only
    // extends the left range and concatenation never copies text.
    struct Symbol {
        int32_t prev = -1;
        int32_t next = -1;
        uint32_t begin = 0;
        uint32_t len = 0;
        bool alive = true;
    };
    struct Bigram {
        int32_t left;
        int32_t right;
        int32_t rank;
        uint32_t len;
    };
    struct Ranked {
        bool operator()(const Bigram& a, const Bigram& b) const {   // the queue's top is the lowest rank, leftmost
            if (a.rank != b.rank) return a.rank > b.rank;
            return a.left > b.left;
        }
    };

    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    size_t offset = 0;
    while (offset < word.size()) {
        const size_t n = std::min(word.size() - offset, codepoint_len(word[offset]));
        Symbol symbol;
        symbol.begin = static_cast<uint32_t>(offset);
        symbol.len = static_cast<uint32_t>(n);
        if (!symbols.empty()) {
            symbol.prev = static_cast<int32_t>(symbols.size()) - 1;
            symbols.back().next = static_cast<int32_t>(symbols.size());
        }
        symbols.push_back(symbol);
        offset += n;
    }

    std::string key;   // reused by every merge lookup
    const auto rank_of = [&](int32_t left, int32_t right) -> int32_t {
        key.assign(word, symbols[static_cast<size_t>(left)].begin, symbols[static_cast<size_t>(left)].len);
        key.push_back('\0');
        key.append(word, symbols[static_cast<size_t>(right)].begin, symbols[static_cast<size_t>(right)].len);
        const auto it = ranks_.find(key);
        return it == ranks_.end() ? -1 : it->second;
    };

    std::priority_queue<Bigram, std::vector<Bigram>, Ranked> queue;
    const auto add_bigram = [&](int32_t left, int32_t right) {
        if (left < 0 || right < 0) return;
        const int32_t rank = rank_of(left, right);
        if (rank < 0) return;
        queue.push({left, right, rank,
                    symbols[static_cast<size_t>(left)].len + symbols[static_cast<size_t>(right)].len});
    };
    for (int32_t i = 1; i < static_cast<int32_t>(symbols.size()); ++i) {
        add_bigram(i - 1, i);
    }

    while (!queue.empty()) {
        const Bigram bigram = queue.top();
        queue.pop();
        Symbol& left = symbols[static_cast<size_t>(bigram.left)];
        Symbol& right = symbols[static_cast<size_t>(bigram.right)];
        // A stale entry: one side has already merged, they are no longer neighbours, or their sizes moved on.
        if (!left.alive || !right.alive || left.next != bigram.right || left.len + right.len != bigram.len) {
            continue;
        }
        left.len += right.len;
        right.alive = false;
        left.next = right.next;
        if (right.next >= 0) {
            symbols[static_cast<size_t>(right.next)].prev = bigram.left;
        }
        add_bigram(left.prev, bigram.left);
        add_bigram(bigram.left, left.next);
    }

    for (size_t i = 0; i < symbols.size(); ++i) {
        if (!symbols[i].alive) continue;
        const std::string piece = word.substr(symbols[i].begin, symbols[i].len);
        const auto it = ids_.find(piece);
        if (it != ids_.end()) {
            out.push_back(it->second);
            continue;
        }
        // Not a token: one <0xXX> token per raw byte of the symbol's UTF-8, as llama.cpp does for non-byte-encoded
        // BPE.  A byte the file has no token for is skipped, which is also what llama.cpp does.
        for (const unsigned char byte : piece) {
            if (byte_ids_[byte] >= 0) out.push_back(byte_ids_[byte]);
        }
    }
}

std::string Gemma4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (size_t at = 0; at < ids.size(); ++at) {
        const int32_t id = ids[at];
        if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) continue;
        // A leading BOS is the encoder's own marker, not text: llama.cpp's detokeniser drops it when it strips the
        // special tokens, and dropping it is what makes decode(encode(text)) come back as `text`.
        if (at == 0 && id == bos_) continue;
        const std::string& text = tokens_[static_cast<size_t>(id)];
        const int8_t type = types_[static_cast<size_t>(id)];
        if (type == 3 || type == 4) {   // control and user-defined: their own vocabulary text, specials printed
            out += text;
            continue;
        }
        if (type == 6) {                // <0xXX>: the one raw byte
            const int byte = byte_of(text);
            if (byte >= 0) out.push_back(static_cast<char>(byte));
            continue;
        }
        if (type != 1) continue;        // unknown and unused decode to nothing, as llama.cpp's BPE path does
        size_t pos = 0;                 // normal: ▁ back to a space
        while (pos < text.size()) {
            if (text.compare(pos, kEscapedSpaceLen, kEscapedSpace) == 0) {
                out.push_back(' ');
                pos += kEscapedSpaceLen;
            } else {
                out.push_back(text[pos]);
                ++pos;
            }
        }
    }
    return out;
}

}  // namespace strata::vk
