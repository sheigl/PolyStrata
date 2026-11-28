// tokenizer_test.cpp - the file's own tokenizer: text to ids, ids to text, and the round trip.
//
//   strata_vulkan_tokenizer_test --model MODEL.gguf [--text "..." ...]
//
// The vocabulary, the merges and the byte alphabet come from the file.  For each text the test prints the ids and
// decodes them back; a text that comes back unchanged passes.  The ids can be compared with llama.cpp's
// `llama-tokenize -m FILE -p TEXT`, which is the reference the algorithm follows.
#include "gguf.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model;
    std::vector<std::string> texts;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else if (std::strcmp(argv[i], "--text") == 0 && i + 1 < argc) {
            texts.emplace_back(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s --model MODEL.gguf [--text \"...\"]\n", argv[0]);
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model MODEL.gguf [--text \"...\"]\n", argv[0]);
        return 2;
    }
    if (texts.empty()) {
        texts = {
            "Hello world",
            "The quick brown fox jumps over the lazy dog.",
            "def main():\n    print('hi')\n",
            "1234 + 5678 = 6912, and 0.5 is a half.",
            "Ünïcode: café, naïve, Ελληνικά, 日本語.",
            "  leading and trailing spaces  ",
            "Don't stop; it's 3.14 - isn't it?",
        };
    }
    std::unique_ptr<strata::vk::gguf::File> file;
    try {
        file = strata::vk::gguf::File::open(model);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot read the model: %s\n", error.what());
        return 1;
    }
    strata::vk::Tokenizer tokenizer;
    try {
        tokenizer = strata::vk::Tokenizer::load(*file);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "no tokenizer: %s\n", error.what());
        return 1;
    }
    std::printf("vocabulary %zu, bos %d, eos %d, add_bos %d\n", tokenizer.size(), tokenizer.bos(), tokenizer.eos(),
                tokenizer.add_bos() ? 1 : 0);
    bool ok = true;
    for (const std::string& text : texts) {
        const std::vector<int32_t> ids = tokenizer.encode(text);
        const std::string back = tokenizer.decode(ids);
        const bool same = back == text;
        ok = ok && same;
        std::printf("text %-52s %3zu ids  %s\n", ("\"" + text + "\"").c_str(), ids.size(), same ? "round trip ok" : "DIFFERS");
        std::printf("  ids:");
        for (size_t i = 0; i < ids.size() && i < 40; ++i) {
            std::printf(" %d", ids[i]);
        }
        if (ids.size() > 40) {
            std::printf(" ...");
        }
        std::printf("\n");
        if (!same) {
            std::printf("  back: \"%s\"\n", back.c_str());
        }
    }
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
