// gemma4_vision_encoder_test.cpp - W8 milestone 2b: the standalone 27-block vision encoder, its SVE record and timings.
//
//   STRATA_VK_MMPROJ=… ./strata_vulkan_gemma4_vision_encoder_test
//   STRATA_VK_VISION_SVE_DIR=/tmp/... STRATA_VK_VISION_ALL=1 …  # all three fixtures
//
// It loads the real mmproj, uploads the 356 tensors, runs the graph once for shapes.png (or all three fixtures with
// STRATA_VK_VISION_ALL=1), writes the SVE1 record and reports the measured seconds and row count.  The stage kernels
// have independent double references in gemma4_vision_kernels_test; a llama.cpp tanh-GELU/PAD_NONE oracle is not
// available here, so this test does not claim an SVE cosine.  It needs STRATA_VK_MMPROJ, the fixtures and a compute
// device; otherwise it skips 77.
#include "gemma4_vision.hpp"
#include "gemma4_vision_encoder.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace strata::vk;

int main() {
    const char* mmproj = std::getenv("STRATA_VK_MMPROJ");
    if (mmproj == nullptr || *mmproj == '\0') {
        std::printf("SKIPPED: STRATA_VK_MMPROJ is not set\n");
        return 77;
    }
    std::filesystem::path fixtures;
    if (const char* env = std::getenv("STRATA_VK_VISION_FIXTURES")) {
        fixtures = env;
    } else {
#ifdef STRATA_VK_SOURCE_DIR
        fixtures = std::filesystem::path(STRATA_VK_SOURCE_DIR).parent_path().parent_path() /
                   "terminal/tools/qwen35/pictures";
#else
        fixtures = "terminal/tools/qwen35/pictures";
#endif
    }
    const bool all = [] {
        const char* env = std::getenv("STRATA_VK_VISION_ALL");
        return env != nullptr && *env != '\0' && *env != '0';
    }();

    std::unique_ptr<gguf::File> file;
    try {
        file = gguf::File::open(mmproj);
    } catch (const std::exception& e) {
        std::printf("FAIL: cannot open the mmproj: %s\n", e.what());
        return 1;
    }
    Gemma4Vision vision;
    try {
        vision = Gemma4Vision::load(*file);
    } catch (const std::exception& e) {
        std::printf("FAIL: the mmproj loader refused the file: %s\n", e.what());
        return 1;
    }
    std::unique_ptr<Device> device;
    try {
        device = Device::create(-1);
    } catch (const std::exception& e) {
        std::printf("SKIPPED: no usable Vulkan compute device: %s\n", e.what());
        return 77;
    }
    std::unique_ptr<Gemma4VisionEncoder> encoder;
    try {
        encoder = std::make_unique<Gemma4VisionEncoder>(Gemma4VisionEncoder::load(*file, vision, *device));
    } catch (const std::exception& e) {
        std::printf("FAIL: cannot load the encoder weights: %s\n", e.what());
        return 1;
    }
    std::printf("device: %s, weights %llu bytes (%.4f GiB)\n", device->name().c_str(),
                static_cast<unsigned long long>(encoder->weight_bytes()),
                static_cast<double>(encoder->weight_bytes()) / (1024.0 * 1024.0 * 1024.0));

    std::filesystem::path sve_dir;
    if (const char* env = std::getenv("STRATA_VK_VISION_SVE_DIR")) {
        sve_dir = env;
    } else {
        sve_dir = std::filesystem::temp_directory_path() / "strata-vulkan-vision-sve";
    }
    std::error_code ignored;
    std::filesystem::create_directories(sve_dir, ignored);

    struct Case {
        const char* name;
        int rows;
        int nx;
        int ny;
    };
    std::vector<Case> cases{{"shapes.png", 104, 104, 1}};
    if (all) {
        cases = {{"shapes.png", 104, 104, 1}, {"code4217.png", 153, 153, 1}, {"big1024.png", 441, 441, 1}};
    }
    if (const char* only = std::getenv("STRATA_VK_VISION_FIXTURE")) {
        cases.clear();
        if (std::string(only) == "big1024.png") cases.push_back({"big1024.png", 441, 441, 1});
        else if (std::string(only) == "code4217.png") cases.push_back({"code4217.png", 153, 153, 1});
        else cases.push_back({"shapes.png", 104, 104, 1});
    }

    bool ok = true;
    for (const Case& c : cases) {
        VisionImage image;
        std::string err;
        if (!load_vision_image((fixtures / c.name).string(), image, err)) {
            std::printf("FAIL %s: %s\n", c.name, err.c_str());
            ok = false;
            continue;
        }
        VisionPrepared prepared;
        if (!preprocess_vision_image(image, vision.spec(), prepared, err)) {
            std::printf("FAIL %s: %s\n", c.name, err.c_str());
            ok = false;
            continue;
        }
        VisionEmbedding embedding;
        const auto start = std::chrono::steady_clock::now();
        if (!encoder->encode(prepared, embedding, err)) {
            std::printf("FAIL %s: %s\n", c.name, err.c_str());
            ok = false;
            continue;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        bool finite = true;
        for (const float v : embedding.values) {
            if (!std::isfinite(v)) finite = false;
        }
        const bool shape_ok = embedding.rows == c.rows && embedding.nx == c.nx && embedding.ny == c.ny &&
                              embedding.dim == 2816 &&
                              embedding.values.size() == static_cast<size_t>(c.rows) * 2816;
        const std::filesystem::path path = sve_dir / (std::string(c.name) + ".sve");
        if (!write_sve(path.string(), embedding, err)) {
            std::printf("FAIL %s: %s\n", c.name, err.c_str());
            ok = false;
            continue;
        }
        std::printf("%s: source %dx%d -> prepared %dx%d, %d rows (nx=%d ny=1), %d x 2816, %.3f s, work %.1f MiB, "
                    "SVE %s\n",
                    c.name, image.width, image.height, prepared.width, prepared.height, embedding.rows, embedding.nx,
                    embedding.rows, seconds, static_cast<double>(encoder->work_bytes()) / (1024.0 * 1024.0),
                    path.string().c_str());
        if (!shape_ok || !finite) {
            std::printf("FAIL %s: shape %s, all finite %s\n", c.name, shape_ok ? "ok" : "BAD",
                        finite ? "yes" : "NO");
            ok = false;
        }
    }
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
