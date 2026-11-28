// tokenizer.cpp - see tokenizer.hpp.
#include "tokenizer.hpp"

#include <climits>

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <unordered_set>

namespace strata::vk {
namespace {

// GPT-2's bytes_to_unicode(): the 256 bytes mapped to printable code points, so BPE sees text and not byte soup.
const std::array<uint32_t, 256>& byte_alphabet() {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[static_cast<size_t>(b)] = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        }
        return t;
    }();
    return table;
}

std::string utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// One code point at `i`, advanced past its UTF-8 bytes.
uint32_t next_cp(const std::string& s, size_t& i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        ++i;
        return c;
    }
    int extra = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
        extra = 1;
        cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
        extra = 2;
        cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
        extra = 3;
        cp = c & 0x07;
    } else {
        ++i;
        return 0xFFFD;
    }
    for (int k = 0; k < extra && i + 1 < s.size(); ++k) {
        cp = (cp << 6) | (static_cast<unsigned char>(s[++i]) & 0x3F);
    }
    ++i;
    return cp;
}

// Rough Unicode categories: exact for ASCII and Latin-1, and letters for the common non-Latin blocks.  The split
// only decides how a run of letters is cut; English text is exact.
bool is_letter(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (c < 0x80) return false;
    if (c <= 0x24F) return c != 0xD7 && c != 0xF7;   // Latin extended
    if (c >= 0x370 && c <= 0x3FF) return true;       // Greek
    if (c >= 0x400 && c <= 0x4FF) return true;       // Cyrillic
    if (c >= 0x590 && c <= 0x5FF) return true;       // Hebrew
    if (c >= 0x600 && c <= 0x6FF) return true;       // Arabic
    if (c >= 0x900 && c <= 0x97F) return true;       // Devanagari
    if (c >= 0x3040 && c <= 0x30FF) return true;     // Kana
    if (c >= 0x3400 && c <= 0x9FFF) return true;     // CJK
    if (c >= 0xAC00 && c <= 0xD7AF) return true;     // Hangul
    if (c >= 0xF900 && c <= 0xFAFF) return true;
    if (c >= 0x1F00 && c <= 0x1FFF) return true;
    return false;
}
bool is_upper(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return true;
    return is_letter(c) && c >= 0xC0 && c <= 0x24F && (c < 0xE0 || c > 0xFF);   // a rough Lu
}
bool is_lower(uint32_t c) {
    if (c >= 'a' && c <= 'z') return true;
    return is_letter(c) && c >= 0xE0 && c <= 0x24F;
}
bool is_mark(uint32_t c) { return c >= 0x300 && c <= 0x36F; }
bool is_number(uint32_t c) {
    if (c >= '0' && c <= '9') return true;
    return (c >= 0x660 && c <= 0x669) || (c >= 0x6F0 && c <= 0x6F9) || (c >= 0xFF10 && c <= 0xFF19);
}
bool is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x85 || c == 0xA0;
}

bool starts_upper(uint32_t c) { return is_upper(c) || is_mark(c) || (is_letter(c) && !is_lower(c)); }
bool starts_lower(uint32_t c) { return is_lower(c) || is_mark(c); }

std::vector<std::string> split_cps(const std::string& piece) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < piece.size()) {
        const size_t at = i;
        (void) next_cp(piece, i);
        out.push_back(piece.substr(at, i - at));
    }
    return out;
}

// The contraction at `i` starts with an ASCII apostrophe (either kind) and the letters of one of the English
// contractions, in any case.
size_t contraction(const std::string& s, size_t i) {
    if (i >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c != '\'' && c != 0xE2) return 0;   // ' or the first byte of a curly quote
    size_t j = i;
    if (c == 0xE2) {
        if (i + 2 >= s.size()) return 0;
        j = i + 3;   // the three bytes of a curly apostrophe
    } else {
        j = i + 1;
    }
    const size_t at = j;
    std::string word;
    while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j]))) {
        word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[j]))));
        ++j;
    }
    static const char* kWords[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* w : kWords) {
        if (word == w) return j - i;
    }
    (void) at;
    return 0;
}

// One piece of the GPT-4o split starting at `i` (llama-vocab.cpp's regex for LLAMA_VOCAB_PRE_TYPE_GPT4O).
size_t pre_token(const std::string& s, size_t i) {
    size_t j = i;
    const auto peek = [&](size_t k) -> uint32_t {
        size_t at = k;
        return at < s.size() ? next_cp(s, at) : 0xFFFFFFFF;
    };
    const uint32_t c = peek(i);
    if (c == 0xFFFFFFFF) return 0;
    // 1 and 2: an optional other-than-letter/number character, then upper* lower+ or upper+ lower*
    if (!(c == '\r' || c == '\n') && !is_letter(c) && !is_number(c)) {
        j = i;
        (void) next_cp(s, j);
    }
    {
        size_t k = j;
        size_t upper = 0;
        while (k < s.size()) {
            const uint32_t d = peek(k);
            if (!starts_upper(d)) break;
            (void) next_cp(s, k);
            ++upper;
        }
        size_t lower_start = k;
        size_t lower = 0;
        while (k < s.size()) {
            const uint32_t d = peek(k);
            if (!starts_lower(d)) break;
            (void) next_cp(s, k);
            ++lower;
        }
        if (lower > 0) {
            const size_t con = contraction(s, k);
            return k + con - i;
        }
        if (upper > 0) {   // upper+ lower*
            (void) lower_start;
            size_t k2 = j;
            while (k2 < s.size()) {
                const uint32_t d = peek(k2);
                if (!starts_upper(d)) break;
                (void) next_cp(s, k2);
            }
            while (k2 < s.size()) {
                const uint32_t d = peek(k2);
                if (!starts_lower(d)) break;
                (void) next_cp(s, k2);
            }
            const size_t con = contraction(s, k2);
            return k2 + con - i;
        }
        // the optional character alone is not a match: the regex needs the letters that follow it
    }
    // 3: one to three digits
    if (is_number(c)) {
        size_t k = i;
        int n = 0;
        while (k < s.size() && n < 3) {
            const uint32_t d = peek(k);
            if (!is_number(d)) break;
            (void) next_cp(s, k);
            ++n;
        }
        return k - i;
    }
    // 4: an optional space, then punctuation, then the line ends and slashes
    {
        size_t k = i;
        if (c == ' ') {
            (void) next_cp(s, k);
        }
        size_t other = 0;
        while (k < s.size()) {
            const uint32_t d = peek(k);
            if (is_space(d) || is_letter(d) || is_number(d)) break;
            (void) next_cp(s, k);
            ++other;
        }
        if (other > 0) {
            while (k < s.size()) {
                const uint32_t d = peek(k);
                if (d != '\r' && d != '\n' && d != '/') break;
                (void) next_cp(s, k);
            }
            return k - i;
        }
    }
    // 5 and 6: whitespace; `\s+(?!\S)` gives up its last space when a non-space follows, so a run of spaces
    // before a word is cut one space at a time
    {
        size_t k = i;
        while (k < s.size() && is_space(peek(k))) {
            (void) next_cp(s, k);
        }
        const size_t run = k - i;
        if (run > 0) {
            // the line ends: \s*[\r\n]+ takes the whitespace up to the last line end
            size_t last_nl = 0;
            size_t at = i;
            while (at < k) {
                const size_t here = at;
                const uint32_t d = peek(at);
                (void) next_cp(s, at);
                if (d == '\r' || d == '\n') last_nl = at - here;
            }
            (void) last_nl;
            size_t cut = run;
            if (k < s.size() && run > 1) {
                cut = run - 1;   // (?!\S) backtracks by one when a non-space follows
            }
            return cut;
        }
    }
    return 0;
}

}  // namespace

Tokenizer Tokenizer::load(const gguf::File& file) {
    Tokenizer t;
    t.tokens_ = file.meta_strings("tokenizer.ggml.tokens");
    if (t.tokens_.empty()) {
        throw std::runtime_error("the file has no tokenizer.ggml.tokens");
    }
    const auto& types = file.meta_array("tokenizer.ggml.token_type");
    t.types_.reserve(types.size());
    for (const uint64_t v : types) {
        t.types_.push_back(static_cast<int32_t>(v));
    }
    const auto merges = file.meta_strings("tokenizer.ggml.merges");
    std::string pre = file.meta_string("tokenizer.ggml.pre");
    t.pre_gpt4o_ = pre != "default" && pre != "llama-bpe" && pre != "deepseek-llm";   // gpt-4o's split, as llama.cpp
    for (size_t i = 0; i < t.tokens_.size(); ++i) {
        t.ids_.emplace(t.tokens_[i], static_cast<int32_t>(i));
    }
    for (size_t i = 0; i < merges.size(); ++i) {
        t.ranks_.emplace(merges[i], static_cast<int32_t>(i));
    }
    const auto id_of = [&](const char* key, int32_t fallback) -> int32_t {
        const uint64_t v = file.meta_u64(key, static_cast<uint64_t>(INT32_MAX));
        if (v == static_cast<uint64_t>(INT32_MAX)) return fallback;
        return static_cast<int32_t>(v);
    };
    t.bos_ = id_of("tokenizer.ggml.bos_token_id", -1);
    t.eos_ = id_of("tokenizer.ggml.eos_token_id", -1);
    t.unk_ = id_of("tokenizer.ggml.unknown_token_id", -1);
    t.add_bos_ = file.meta_u64("tokenizer.ggml.add_bos_token", 1) != 0 && t.bos_ >= 0;
    return t;
}

const std::string& Tokenizer::piece(int32_t id) const {
    static const std::string empty;
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return empty;
    return tokens_[static_cast<size_t>(id)];
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool beginning) const {
    std::vector<int32_t> out;
    if (beginning && add_bos_ && bos_ >= 0) {
        out.push_back(bos_);
    }
    const std::array<uint32_t, 256>& alphabet = byte_alphabet();
    const auto byte_piece = [&](const std::string& bytes) {
        std::string mapped;
        for (const unsigned char b : bytes) {
            mapped += utf8(alphabet[b]);
        }
        return mapped;
    };
    size_t i = 0;
    std::vector<std::string> symbols;
    const auto flush = [&]() {
        if (symbols.empty()) return;
        // the merges, while a pair is known; the lowest rank first
        while (symbols.size() > 1) {
            int32_t best = INT32_MAX;
            size_t at = 0;
            for (size_t k = 0; k + 1 < symbols.size(); ++k) {
                const auto it = ranks_.find(symbols[k] + " " + symbols[k + 1]);
                if (it != ranks_.end() && it->second < best) {
                    best = it->second;
                    at = k;
                }
            }
            if (best == INT32_MAX) break;
            symbols[at] += symbols[at + 1];
            symbols.erase(symbols.begin() + static_cast<long>(at) + 1);
        }
        for (const std::string& sym : symbols) {
            const auto it = ids_.find(sym);
            if (it != ids_.end()) {
                out.push_back(it->second);
                continue;
            }
            for (const std::string& one : split_cps(sym)) {   // a byte at a time, each its own token
                const auto one_it = ids_.find(one);
                out.push_back(one_it != ids_.end() ? one_it->second : (unk_ >= 0 ? unk_ : 0));
            }
        }
        symbols.clear();
    };
    while (i < text.size()) {
        const size_t n = pre_token(text, i);
        if (n == 0) {
            ++i;
            continue;
        }
        const std::string mapped = byte_piece(text.substr(i, n));
        const auto whole = ids_.find(mapped);
        if (whole != ids_.end()) {   // the pre-tokenizer's piece is a token: no merges (llama.cpp's ignore_merges)
            flush();
            out.push_back(whole->second);
        } else {
            symbols = split_cps(mapped);
            flush();
        }
        i += n;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    const std::array<uint32_t, 256>& alphabet = byte_alphabet();
    std::unordered_map<uint32_t, unsigned char> reverse;
    for (size_t b = 0; b < 256; ++b) {
        reverse.emplace(alphabet[b], static_cast<unsigned char>(b));
    }
    std::string out;
    for (const int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) continue;
        const bool control = id < static_cast<int32_t>(types_.size()) && types_[static_cast<size_t>(id)] == 3;
        const std::string& text = tokens_[static_cast<size_t>(id)];
        if (control) {
            out += text;
            continue;
        }
        size_t at = 0;
        while (at < text.size()) {
            const uint32_t cp = next_cp(text, at);
            const auto it = reverse.find(cp);
            if (it != reverse.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out += utf8(cp);   // a token outside the byte alphabet (a added token): as it is
            }
        }
    }
    return out;
}

}  // namespace strata::vk
