// gemma4_tokenizer_test.cpp - the Gemma 4 tokenizer against llama.cpp, case by case.
//
//   strata_vulkan_gemma4_tokenizer_test                 compare the corpus with tests/golden/tokenizer_ids.txt
//   strata_vulkan_gemma4_tokenizer_test --write-golden  ask llama-tokenize for the ids and write that file
//
// The model is read from STRATA_VK_MODEL and the test exits 77 (the project's skip code) when it is unset.  The
// reference is llama.cpp:
//
//   printf '%s' "TEXT" | llama-tokenize -m MODEL --stdin --ids --no-escape
//
// BOS and special-token parsing are on by default, which is the behaviour being matched.  --write-golden asks the same
// tool through -f, which reads a file verbatim, because popen() cannot write stdin and read stdout at once.  The
// llama.cpp binaries come from STRATA_VK_LLAMA_BIN (default /mnt/4TB/AI/llama.cpp/build/bin).  Every case also has to
// survive decode(encode(text)) == text, with the special tokens printed as their own text.
#include "gemma4_tokenizer.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef STRATA_VK_SOURCE_DIR
#define STRATA_VK_SOURCE_DIR "."
#endif

namespace {

struct Case {
    const char* name;
    std::string text;
};

std::vector<Case> corpus() {
    std::string long_line;
    for (int i = 0; i < 6; ++i) {
        long_line += "The quick brown fox jumps over the lazy dog while 1234 numbers and punctuation, stay put. ";
    }
    std::string newline_run(40, '\n');
    return {
        {"plain ascii", "Hello world"},
        {"sentence", "The quick brown fox jumps over the lazy dog."},
        {"contractions", "Don't stop; it's 3.14 - isn't it?"},
        {"digits", "1234 + 5678 = 6912, and 0.5 is a half."},
        {"leading and trailing spaces", "  leading and trailing spaces  "},
        {"single space", " "},
        {"double space", "a  b"},
        {"empty", ""},
        {"one newline", "\n"},
        {"three newlines", "\n\n\n"},
        {"eight newlines", "\n\n\n\n\n\n\n\n"},
        {"crlf", "a\r\nb\r\n"},
        {"mixed unicode", "Ünïcode: café, naïve, Ελληνικά, 日本語."},
        {"emoji", "😀 🎉 rocket 🚀"},
        {"special token", "x <|channel> y"},
        {"special token alone", "<|channel>"},
        {"two special tokens", "<turn|><|tool_response>"},
        {"code", "def main():\n    print('hi')\n"},
        {"tabs", "a\tb\t\tc"},
        {"space before newline", "a \n b"},
        {"unicode without spaces", "日本語のテキストです"},
        {"punctuation runs", "!!! ??? ... --- === ***"},
        {"multi-line prose", "Line one\nLine two\n\nLine four"},
        {"special then newline", "<|channel>\nHello\n"},
        {"long newline run", newline_run},
        {"long line", long_line},
    };
}

std::string golden_path() {
    return std::string(STRATA_VK_SOURCE_DIR) + "/tests/golden/tokenizer_ids.txt";
}

// The text as one reviewable line: printable ASCII as is, everything else as an escape.
std::string escaped(const std::string& text) {
    std::string out;
    for (const unsigned char c : text) {
        if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c >= 0x20 && c < 0x7F) {
            out.push_back(static_cast<char>(c));
        } else {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\x%02X", c);
            out += buf;
        }
    }
    return out;
}

std::string shell_quote(const std::string& s) {
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (const char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out += "'";
    return out;
#endif
}

// Runs `llama-tokenize -m MODEL -f TEXTFILE --ids --no-escape` and returns the ids.  The text goes through a file
// rather than stdin because popen() is one-directional: writing the text and reading the ids need two pipes, and the
// tool's -f reads the file verbatim with --no-escape.
std::vector<int32_t> reference_ids(const std::string& bin, const std::string& model, const std::string& text) {
    const std::filesystem::path temp =
        std::filesystem::temp_directory_path() /
        ("strata_gemma4_tokenize_" + std::to_string(std::random_device{}()) + ".txt");
    {
        std::ofstream file(temp, std::ios::binary);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();
        if (!file) {
            throw std::runtime_error("cannot write the temporary text file " + temp.string());
        }
    }
    const std::string command = shell_quote(bin + "/llama-tokenize") + " -m " + shell_quote(model) + " -f " +
                                shell_quote(temp.string()) + " --ids --no-escape 2>" +
#ifdef _WIN32
                                "NUL";
#else
                                "/dev/null";
#endif
#ifdef _WIN32
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) {
        std::filesystem::remove(temp);
        throw std::runtime_error("cannot run " + bin + "/llama-tokenize");
    }
    std::string output;
    char buffer[256];
    while (std::fgets(buffer, sizeof buffer, pipe) != nullptr) {
        output += buffer;
    }
    const int status =
#ifdef _WIN32
        _pclose(pipe);
#else
        pclose(pipe);
#endif
    std::filesystem::remove(temp);
    if (status != 0) {
        throw std::runtime_error("llama-tokenize failed with status " + std::to_string(status));
    }
    const size_t open = output.find('[');
    const size_t close = output.find(']', open == std::string::npos ? 0 : open);
    if (open == std::string::npos || close == std::string::npos || close < open) {
        throw std::runtime_error("llama-tokenize printed no id list: " + output);
    }
    std::string list = output.substr(open + 1, close - open - 1);
    std::replace(list.begin(), list.end(), ',', ' ');
    std::istringstream in(list);
    std::vector<int32_t> ids;
    int32_t id = 0;
    while (in >> id) {
        ids.push_back(id);
    }
    return ids;
}

int write_golden(const std::string& model, const std::vector<Case>& cases,
                 const strata::vk::Gemma4Tokenizer& tokenizer) {
    const char* bin_env = std::getenv("STRATA_VK_LLAMA_BIN");
    const std::string bin = bin_env != nullptr && *bin_env != '\0' ? bin_env : "/mnt/4TB/AI/llama.cpp/build/bin";
    const std::string path = golden_path();
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());

    std::ostringstream out;
    out << "# Gemma 4 tokenizer golden ids, written by tests/gemma4_tokenizer_test.cpp --write-golden.\n"
        << "# Reference: llama-tokenize -m MODEL --stdin --ids --no-escape (BOS and special parsing on).\n"
        << "# One line per case: <case index>: <token id>...\n";
    bool ok = true;
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<int32_t> ids;
        try {
            ids = reference_ids(bin, model, cases[i].text);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "case %zu (%s): %s\n", i, cases[i].name, error.what());
            return 1;
        }
        out << "# " << i << ": " << cases[i].name << ": " << escaped(cases[i].text) << "\n";
        out << i << ":";
        for (const int32_t id : ids) {
            out << " " << id;
        }
        out << "\n";
        // The reference's ids are also compared with ours here, so a disagreement fails the run even though the file
        // still records the reference's answer.
        const std::vector<int32_t> ours = tokenizer.encode(cases[i].text);
        if (ours != ids) {
            std::fprintf(stderr, "case %zu (%s): our ids differ from llama-tokenize while writing the golden file\n", i,
                         cases[i].name);
            ok = false;
        }
        if (tokenizer.decode(ours) != cases[i].text) {
            std::fprintf(stderr, "case %zu (%s): decode(encode(text)) does not round trip\n", i, cases[i].name);
            ok = false;
        }
        std::fprintf(stderr, "case %zu: %zu ids\n", i, ids.size());
    }
    std::ofstream file(path, std::ios::binary);
    file << out.str();
    file.close();
    if (!file) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }
    std::fprintf(stderr, "wrote %s (%zu cases)\n", path.c_str(), cases.size());
    return ok ? 0 : 1;
}

// The golden file's cases, in order; a missing or malformed file throws.
std::vector<std::vector<int32_t>> read_golden(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path + " (run with --write-golden to create it)");
    }
    std::vector<std::vector<int32_t>> cases;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("bad golden line: " + line);
        }
        if (std::stoul(line.substr(0, colon)) != cases.size()) {
            throw std::runtime_error("golden case out of order at line: " + line);
        }
        std::istringstream in(line.substr(colon + 1));
        std::vector<int32_t> ids;
        int32_t id = 0;
        while (in >> id) {
            ids.push_back(id);
        }
        cases.push_back(std::move(ids));
    }
    return cases;
}

void report_difference(const std::vector<int32_t>& expected, const std::vector<int32_t>& got) {
    size_t first = 0;
    while (first < expected.size() && first < got.size() && expected[first] == got[first]) {
        ++first;
    }
    std::fprintf(stderr, "  expected %zu ids, got %zu; first difference at %zu\n", expected.size(), got.size(), first);
    const size_t begin = first > 3 ? first - 3 : 0;
    const size_t end = std::min(std::max(expected.size(), got.size()), first + 8);
    std::fprintf(stderr, "  expected:");
    for (size_t i = begin; i < end && i < expected.size(); ++i) std::fprintf(stderr, " %d", expected[i]);
    std::fprintf(stderr, "\n  got:     ");
    for (size_t i = begin; i < end && i < got.size(); ++i) std::fprintf(stderr, " %d", got[i]);
    std::fprintf(stderr, "\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool write = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--write-golden") == 0) {
            write = true;
        } else {
            std::fprintf(stderr, "usage: %s [--write-golden]\n", argv[0]);
            return 2;
        }
    }
    const char* env = std::getenv("STRATA_VK_MODEL");
    if (env == nullptr || *env == '\0') {
        std::fprintf(stderr, "STRATA_VK_MODEL is not set: skipping without a model\n");
        return 77;
    }
    const std::string model = env;

    std::unique_ptr<strata::vk::gguf::File> file;
    strata::vk::Gemma4Tokenizer tokenizer;
    try {
        file = strata::vk::gguf::File::open(model);
        tokenizer = strata::vk::Gemma4Tokenizer::load(*file);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cannot load the Gemma 4 tokenizer: %s\n", error.what());
        return 1;
    }
    const std::vector<Case> cases = corpus();
    std::fprintf(stderr, "gemma4 tokenizer: %zu tokens, bos %d, eos %d, %zu cases\n", tokenizer.size(),
                 tokenizer.bos(), tokenizer.eos(), cases.size());
    if (!tokenizer.is_stop(tokenizer.eos())) {
        std::fprintf(stderr, "EOS (%d) is not one of the stop tokens\n", tokenizer.eos());
        return 1;
    }
    if (write) {
        return write_golden(model, cases, tokenizer);
    }

    std::vector<std::vector<int32_t>> golden;
    try {
        golden = read_golden(golden_path());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    if (golden.size() != cases.size()) {
        std::fprintf(stderr, "%s has %zu cases, the corpus has %zu (regenerate with --write-golden)\n",
                     golden_path().c_str(), golden.size(), cases.size());
        return 1;
    }

    size_t failed = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<int32_t> expected = golden[i];
        const std::vector<int32_t> got = tokenizer.encode(cases[i].text);
        const std::string back = tokenizer.decode(got);
        const bool round_trip = back == cases[i].text;
        if (got == expected && round_trip) {
            std::printf("PASS %2zu %-28s %3zu ids\n", i, cases[i].name, got.size());
            continue;
        }
        ++failed;
        std::printf("FAIL %2zu %-28s\n", i, cases[i].name);
        if (got != expected) {
            std::fprintf(stderr, "case %zu (%s): ids differ from the golden file\n", i, cases[i].name);
            report_difference(expected, got);
        }
        if (!round_trip) {
            std::fprintf(stderr, "case %zu (%s): decode(encode(text)) is \"%s\", not \"%s\"\n", i, cases[i].name,
                         escaped(back).c_str(), escaped(cases[i].text).c_str());
        }
    }
    std::printf("%s: %zu of %zu cases match\n", failed == 0 ? "PASSED" : "FAILED", cases.size() - failed,
                cases.size());
    return failed == 0 ? 0 : 1;
}
