// gemma4_vision_loader_test.cpp - the mmproj loader's refusals, against synthetic headers (no model file needed).
//
// A full 356-entry tensor table with the right names and shapes but a type this build does not accept, a table with
// one tensor missing, and a wrong architecture or projector type.  The tensors have no data (their type is unknown
// to the reader, so the reader skips their bounds), which is enough for the loader's metadata/type checks.
#include "gemma4_vision.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::vk::Gemma4Vision;
using strata::vk::gguf::File;

class Writer {
public:
    explicit Writer(const std::filesystem::path& path) : out_(path, std::ios::binary) {
        if (!out_) throw std::runtime_error("cannot write " + path.string());
    }
    uint64_t pos() { return static_cast<uint64_t>(out_.tellp()); }
    void u16(uint16_t v) {
        const uint8_t b[2] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8)};
        out_.write(reinterpret_cast<const char*>(b), sizeof(b));
    }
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
    void flush() { out_.flush(); }

private:
    std::ofstream out_;
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
};

void add_tensor(std::vector<TensorSpec>& tensors, std::string name, std::vector<uint64_t> dims) {
    tensors.push_back({std::move(name), std::move(dims)});
}

std::vector<TensorSpec> tensor_specs() {
    std::vector<TensorSpec> tensors;
    add_tensor(tensors, "v.patch_embd.weight", {16, 16, 3, 1152});
    add_tensor(tensors, "v.position_embd.weight", {1152, 10240, 2});
    add_tensor(tensors, "v.std_bias", {1152});
    add_tensor(tensors, "v.std_scale", {1152});
    add_tensor(tensors, "mm.input_projection.weight", {1152, 2816});
    for (uint32_t il = 0; il < 27; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        add_tensor(tensors, b + "ln1.weight", {1152});
        add_tensor(tensors, b + "ln2.weight", {1152});
        add_tensor(tensors, b + "attn_post_norm.weight", {1152});
        add_tensor(tensors, b + "ffn_post_norm.weight", {1152});
        add_tensor(tensors, b + "attn_q_norm.weight", {72});
        add_tensor(tensors, b + "attn_k_norm.weight", {72});
        add_tensor(tensors, b + "attn_q.weight", {1152, 1152});
        add_tensor(tensors, b + "attn_k.weight", {1152, 1152});
        add_tensor(tensors, b + "attn_v.weight", {1152, 1152});
        add_tensor(tensors, b + "attn_out.weight", {1152, 1152});
        add_tensor(tensors, b + "ffn_gate.weight", {1152, 4304});
        add_tensor(tensors, b + "ffn_up.weight", {1152, 4304});
        add_tensor(tensors, b + "ffn_down.weight", {4304, 1152});
    }
    return tensors;
}

enum class Variant { WrongType, MissingTensor, BadArchitecture, BadProjector };

void write_float_array(Writer& w, const char* key, const float* values, uint64_t count) {
    w.str(key);
    w.u32(9);   // array
    w.u32(6);   // float32
    w.u64(count);
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(float));
        w.u32(bits);
    }
}

void write_mmproj(const std::filesystem::path& path, Variant variant) {
    const std::vector<TensorSpec> all = tensor_specs();
    const bool missing = variant == Variant::MissingTensor;
    const uint64_t tensors = missing ? 355 : all.size();
    const std::string architecture = variant == Variant::BadArchitecture ? "clipx" : "clip";
    const std::string projector = variant == Variant::BadProjector ? "other" : "gemma4v";
    const float mean[3] = {0.0f, 0.0f, 0.0f};
    const float std[3] = {1.0f, 1.0f, 1.0f};

    Writer w(path);
    w.bytes("GGUF", 4);
    w.u32(3);
    w.u64(tensors);
    w.u64(14);
    w.str("general.architecture");
    w.u32(8);
    w.str(architecture);
    w.str("clip.has_vision_encoder");
    w.u32(4);
    w.u32(1);
    w.str("clip.vision.projector_type");
    w.u32(8);
    w.str(projector);
    w.str("clip.vision.projection_dim");
    w.u32(4);
    w.u32(2816);
    w.str("clip.vision.image_size");
    w.u32(4);
    w.u32(224);
    w.str("clip.vision.patch_size");
    w.u32(4);
    w.u32(16);
    w.str("clip.vision.embedding_length");
    w.u32(4);
    w.u32(1152);
    w.str("clip.vision.feed_forward_length");
    w.u32(4);
    w.u32(4304);
    w.str("clip.vision.block_count");
    w.u32(4);
    w.u32(27);
    w.str("clip.vision.attention.head_count");
    w.u32(4);
    w.u32(16);
    write_float_array(w, "clip.vision.image_mean", mean, 3);
    write_float_array(w, "clip.vision.image_std", std, 3);
    w.str("clip.vision.attention.layer_norm_epsilon");
    w.u32(6);
    w.u32(0x358637BDu);   // 1e-6f
    w.str("general.alignment");
    w.u32(4);
    w.u32(32);

    const size_t written = missing ? all.size() - 1 : all.size();
    for (size_t i = 0; i < written; ++i) {
        w.str(all[i].name);
        w.u32(static_cast<uint32_t>(all[i].dims.size()));
        for (const uint64_t d : all[i].dims) w.u64(d);
        w.u32(16);   // IQ2_XXS: unknown to this reader, so bytes = 0 and no data is needed
        w.u64(0);
    }
    w.pad_to(32);
    w.flush();
}

bool refuses(const std::filesystem::path& path, const std::string& first, const std::string& second,
             const char* what) {
    try {
        const std::unique_ptr<File> file = File::open(path.string());
        (void)Gemma4Vision::load(*file);
    } catch (const std::exception& e) {
        const std::string message = e.what();
        if (message.find(first) != std::string::npos && message.find(second) != std::string::npos) {
            std::printf("refused: %s: %s\n", what, message.c_str());
            return true;
        }
        std::printf("FAILED: %s (message: %s)\n", what, message.c_str());
        return false;
    }
    std::printf("FAILED: %s (no error)\n", what);
    return false;
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "strata-vulkan-vision-loader-test";
    std::error_code error;
    std::filesystem::remove_all(dir, error);
    std::filesystem::create_directories(dir, error);
    bool ok = true;

    write_mmproj(dir / "wrong-type.gguf", Variant::WrongType);
    ok = refuses(dir / "wrong-type.gguf", "v.patch_embd.weight", "IQ2_XXS", "a wrong tensor type") && ok;

    write_mmproj(dir / "missing.gguf", Variant::MissingTensor);
    ok = refuses(dir / "missing.gguf", "355 tensors", "needs 356", "a missing tensor") && ok;

    write_mmproj(dir / "bad-arch.gguf", Variant::BadArchitecture);
    ok = refuses(dir / "bad-arch.gguf", "architecture", "clipx", "a wrong architecture") && ok;

    write_mmproj(dir / "bad-projector.gguf", Variant::BadProjector);
    ok = refuses(dir / "bad-projector.gguf", "projector_type", "gemma4v", "a wrong projector type") && ok;

    std::filesystem::remove_all(dir, error);
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
