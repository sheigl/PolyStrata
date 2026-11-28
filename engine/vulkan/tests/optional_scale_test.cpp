// optional_scale_test.cpp - the optional ffn_down_exps.scale contract, against GGUFs this test writes itself.
//
//   strata_vulkan_optional_scale_test
//
// Gemma 4's per-expert down scale is optional: engine/src/poly/gemma4.cpp:236-244 and the plan's §3 default an absent
// tensor to ones, never a zero vector.  Loading the real 16.8 GB file cannot exercise that branch, so the test writes
// two small GGUFs (one with the tensor, one without) and checks the loader helper the model's constructor calls.  A
// third file holds the tensor in the wrong type, which must be refused rather than silently read.
#include "gemma4_model.hpp"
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
        if (!out_) throw std::runtime_error("cannot write " + path.string());
    }
    uint64_t pos() { return static_cast<uint64_t>(out_.tellp()); }
    void u32(uint32_t v) {
        const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                              static_cast<uint8_t>(v >> 24)};
        out_.write(reinterpret_cast<const char*>(b), sizeof(b));
    }
    void u64(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
        out_.write(reinterpret_cast<const char*>(b), sizeof(b));
    }
    void str(const std::string& s) {
        u64(s.size());
        out_.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    void bytes(const void* data, size_t n) {
        out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    }
    void pad_to(uint64_t alignment) {
        while (pos() % alignment != 0) out_.put('\0');
    }

private:
    std::ofstream out_;
};

bool check(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAILED: %s\n", what);
    return ok;
}

// A minimal GGUF v3 with no metadata and either no tensor, one F32 4-vector, or one Q8_0 32-vector.
enum class Case { kAbsent, kF32, kQ8 };

std::filesystem::path write_gguf(const std::filesystem::path& dir, const char* file, Case which) {
    const auto path = dir / file;
    Writer w(path);
    w.bytes("GGUF", 4);
    w.u32(3);
    w.u64(which == Case::kAbsent ? 0 : 1);   // tensors
    w.u64(0);                                // metadata entries
    if (which != Case::kAbsent) {
        w.str("blk.0.ffn_down_exps.scale");
        w.u32(1);                                          // one dimension
        w.u64(which == Case::kF32 ? 4 : 32);               // values
        w.u32(static_cast<uint32_t>(which == Case::kF32 ? Type::F32 : Type::Q8_0));
        w.u64(0);                                          // data offset
    }
    w.pad_to(32);
    if (which == Case::kF32) {
        const float values[4] = {1.5f, 0.5f, 2.0f, 0.25f};
        w.bytes(values, sizeof(values));
    } else if (which == Case::kQ8) {
        std::vector<uint8_t> block(34, 0);   // a Q8_0 block: fp16 scale (0x0000) and 32 zero values
        w.bytes(block.data(), block.size());
    }
    return path;
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "strata-vulkan-optional-scale-test";
    std::error_code error;
    std::filesystem::create_directories(dir, error);

    bool ok = true;

    // Present: the file's four values, not ones and not zero.
    {
        const auto path = write_gguf(dir, "present.gguf", Case::kF32);
        const auto file = File::open(path.string());
        const std::vector<float> scale = strata::vk::load_optional_scale(*file, "blk.0.ffn_down_exps.scale", 4);
        ok = check(scale.size() == 4, "a present tensor returns n values") && ok;
        ok = check(scale[0] == 1.5f && scale[1] == 0.5f && scale[2] == 2.0f && scale[3] == 0.25f,
                   "a present tensor returns the file's values") && ok;
    }

    // Absent: ones, as the reference loader defaults it.  A zero here would zero the routed experts' contribution.
    {
        const auto path = write_gguf(dir, "absent.gguf", Case::kAbsent);
        const auto file = File::open(path.string());
        const std::vector<float> scale = strata::vk::load_optional_scale(*file, "blk.0.ffn_down_exps.scale", 128);
        ok = check(scale.size() == 128, "an absent tensor still returns n values") && ok;
        bool all_ones = true;
        for (const float value : scale) all_ones = all_ones && value == 1.0f;
        ok = check(all_ones, "an absent tensor defaults to ones") && ok;
    }

    // Present in the wrong type: refused, rather than read as garbage.
    {
        const auto path = write_gguf(dir, "wrong-type.gguf", Case::kQ8);
        const auto file = File::open(path.string());
        bool threw = false;
        try {
            (void)strata::vk::load_optional_scale(*file, "blk.0.ffn_down_exps.scale", 32);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ok = check(threw, "a non-F32 scale is refused") && ok;
    }

    std::printf("\n%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
