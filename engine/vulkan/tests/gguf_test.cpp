// gguf_test.cpp - the Vulkan port's GGUF reader against a file written for the test.
//
// It covers the parts the model loader needs: scalar and string metadata, arrays that must be skipped exactly,
// tensor infos, the aligned data offset, a whole tensor, and a byte range inside one.  No model file is needed.
#include "gguf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using strata::vk::gguf::File;
using strata::vk::gguf::Type;

class Writer {
public:
    explicit Writer(const std::filesystem::path& path) : out_(path, std::ios::binary) {
        if (!out_) {
            throw std::runtime_error("cannot write " + path.string());
        }
    }
    uint64_t pos() { return static_cast<uint64_t>(out_.tellp()); }
    void u32(uint32_t v) {
        const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                              static_cast<uint8_t>(v >> 24)};
        out_.write(reinterpret_cast<const char*>(b), sizeof(b));
    }
    void u64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) {
            b[i] = static_cast<uint8_t>(v >> (8 * i));
        }
        out_.write(reinterpret_cast<const char*>(b), sizeof(b));
    }
    void str(const std::string& s) {
        u64(s.size());
        out_.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    void bytes(const void* data, size_t n) { out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n)); }
    void pad_to(uint64_t alignment) {
        while (pos() % alignment != 0) {
            out_.put('\0');
        }
    }
    void flush() { out_.flush(); }

private:
    std::ofstream out_;
};

bool check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
    }
    return ok;
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "strata-vulkan-gguf-test";
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    const auto path = dir / "reader.gguf";
    const auto bad_magic = dir / "bad-magic.gguf";
    const auto truncated = dir / "truncated.gguf";

    // Two tensors: 24 F32 values and 64 Q8_0 values (two blocks).  Six metadata entries, two of them arrays.
    Writer w(path);
    w.bytes("GGUF", 4);
    w.u32(3);
    w.u64(2);   // tensors
    w.u64(6);   // key/value pairs

    w.str("general.architecture");
    w.u32(8);
    w.str("testarch");
    w.str("testarch.block_count");
    w.u32(4);
    w.u32(1);
    w.str("testarch.embedding_length");
    w.u32(4);
    w.u32(8);
    w.str("general.alignment");
    w.u32(4);
    w.u32(32);
    w.str("test.array.int");
    w.u32(9);   // array
    w.u32(5);   // int32 elements
    w.u64(5);
    for (int i = 0; i < 5; ++i) {
        w.u32(static_cast<uint32_t>(i + 1));
    }
    w.str("test.array.str");
    w.u32(9);
    w.u32(8);   // string elements
    w.u64(2);
    w.str("alpha");
    w.str("beta");

    w.str("t.f32");
    w.u32(2);
    w.u64(8);
    w.u64(3);
    w.u32(static_cast<uint32_t>(Type::F32));
    w.u64(0);
    w.str("t.q8");
    w.u32(2);
    w.u64(32);
    w.u64(2);
    w.u32(static_cast<uint32_t>(Type::Q8_0));
    w.u64(96);
    const uint64_t expected_data = (w.pos() + 31) / 32 * 32;
    w.pad_to(32);

    std::vector<float> f32(24);
    for (size_t i = 0; i < f32.size(); ++i) {
        f32[i] = static_cast<float>(i) * 0.5f;
    }
    w.bytes(f32.data(), f32.size() * sizeof(float));
    std::vector<uint8_t> q8(68);
    q8[0] = 0x00;  // a half scale, not interpreted here
    q8[1] = 0x3C;
    for (int i = 0; i < 32; ++i) {
        q8[2 + i] = static_cast<uint8_t>(i);
        q8[36 + i] = static_cast<uint8_t>(255 - i);
    }
    q8[34] = 0x00;
    q8[35] = 0x3C;
    w.bytes(q8.data(), q8.size());
    w.flush();

    bool ok = true;
    auto file = File::open(path.string());
    ok = check(file->architecture() == "testarch", "architecture") && ok;
    ok = check(file->block_count() == 1, "block_count") && ok;
    ok = check(file->embedding_length() == 8, "embedding_length") && ok;
    ok = check(file->alignment() == 32, "alignment") && ok;
    ok = check(file->tensor_count() == 2, "tensor count") && ok;
    ok = check(file->data_offset() == expected_data, "data offset") && ok;

    const auto* t32 = file->find("t.f32");
    ok = check(t32 != nullptr && t32->type == Type::F32 && t32->dims.size() == 2 && t32->dims[0] == 8 &&
                   t32->dims[1] == 3 && t32->bytes == 96,
               "f32 tensor info") &&
         ok;
    if (t32 != nullptr) {
        const auto bytes = file->read(*t32);
        const size_t want_bytes = f32.size() * sizeof(float);
        ok = check(bytes.size() == want_bytes && std::memcmp(bytes.data(), f32.data(), want_bytes) == 0,
                   "f32 tensor bytes") &&
             ok;
    }

    const auto* tq8 = file->find("t.q8");
    ok = check(tq8 != nullptr && tq8->type == Type::Q8_0 && tq8->bytes == 68, "q8 tensor info") && ok;
    if (tq8 != nullptr) {
        const auto all = file->read(*tq8);
        ok = check(all.size() == q8.size() && std::memcmp(all.data(), q8.data(), q8.size()) == 0, "q8 tensor bytes") && ok;
        const auto second = file->read(*tq8, 34, 34);
        ok = check(second.size() == 34 && std::memcmp(second.data(), q8.data() + 34, 34) == 0, "q8 byte range") && ok;
    }

    ok = check(file->find("no.such.tensor") == nullptr, "missing tensor") && ok;

    // The magic and a truncated header must be refused, not read as something else.
    {
        std::ofstream bad(bad_magic, std::ios::binary);
        bad.write("GGUX", 4);
    }
    bool threw = false;
    try {
        (void)File::open(bad_magic.string());
    } catch (const std::exception&) {
        threw = true;
    }
    ok = check(threw, "bad magic refused") && ok;

    {
        std::ofstream trunc(truncated, std::ios::binary);
        trunc.write("GGUF", 4);
        trunc.put(3);
    }
    threw = false;
    try {
        (void)File::open(truncated.string());
    } catch (const std::exception&) {
        threw = true;
    }
    ok = check(threw, "truncated header refused") && ok;

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    std::filesystem::remove(path, error);
    std::filesystem::remove(bad_magic, error);
    std::filesystem::remove(truncated, error);
    return ok ? 0 : 1;
}
