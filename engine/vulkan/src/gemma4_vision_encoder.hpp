// gemma4_vision_encoder.hpp - the standalone Gemma 4 vision encoder (W8 milestone 2b).
//
// This is its own class, not Gemma4Model: it uploads the mmproj's 356 tensors (1.1127 GiB) and runs the 27 blocks,
// the pooler and the projection.  It does not touch the text model's weights, expert-cache budget or default path.
// The reference version is fixed: llama.cpp's tanh-GELU (geglu_mul.comp) and PAD_NONE preprocessing.
//
// The encoder must be loaded before the text model when both are used: its weights and work buffers have to be
// allocated before Gemma4Model computes the automatic expert-cache budget (the text integration is a later W8 story).
#pragma once

#include "gemma4_vision.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::vk {

struct VisionEmbedding {
    int rows = 0;
    int nx = 0;
    int ny = 1;
    int dim = 0;
    std::vector<float> values;   // rows * dim
};

class Gemma4VisionEncoder {
public:
    // `file` and `vision` must outlive only this call (the tensors are copied to the device).
    static Gemma4VisionEncoder load(const gguf::File& file, const Gemma4Vision& vision, Device& device);
    ~Gemma4VisionEncoder();
    Gemma4VisionEncoder(Gemma4VisionEncoder&&) noexcept;
    Gemma4VisionEncoder& operator=(Gemma4VisionEncoder&&) noexcept;
    Gemma4VisionEncoder(const Gemma4VisionEncoder&) = delete;
    Gemma4VisionEncoder& operator=(const Gemma4VisionEncoder&) = delete;

    // The prepared image must be on the 48-pixel grid and within the 70..1120 row limit (preprocess_vision_image).
    // Throws no exception; `err` carries a device or layout failure.  The first call allocates the work buffers.
    bool encode(const VisionPrepared& prepared, VisionEmbedding& out, std::string& err);

    uint64_t weight_bytes() const;   // 1,194,805,440 for this mmproj
    uint64_t work_bytes() const;     // the last encode's allocated work buffers

private:
    struct Impl;
    explicit Gemma4VisionEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// SVE1: int32 {0x31455653, rows, nx, ny, dim} then rows*dim f32 values.  False and `err` on a bad shape or file.
bool write_sve(const std::string& path, const VisionEmbedding& embedding, std::string& err);

}  // namespace strata::vk
