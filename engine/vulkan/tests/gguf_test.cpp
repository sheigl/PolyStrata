// gguf_test.cpp - the Vulkan port's GGUF reader against a file written for the test.
//
// It covers the parts the model loader needs: scalar and string metadata, arrays that must be skipped exactly,
// tensor infos, the aligned data offset, a whole tensor, and a byte range inside one.  No model file is needed.
#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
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

struct TensorSpec {
    std::string name;
    Type type = Type::F32;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
};

struct ShardSpec {
    uint32_t no = 0;
    uint32_t count = 2;
    int32_t total_tensors = 2;
    bool model_metadata = false;
    std::string architecture = "testarch";
    uint32_t block_count = 1;
    uint32_t embedding_length = 8;
    uint32_t alignment = 32;
    uint32_t count_type = 2;    // split.count's GGUF type: 2 is uint16; 4 makes a deliberately wrong-typed set
    TensorSpec tensor;
    std::vector<uint8_t> data;
    uint64_t write_bytes = 0;   // 0: all of data; less writes a short data section
};

std::filesystem::path shard_file(const std::filesystem::path& dir, const std::string& prefix, uint32_t index,
                                 uint32_t count) {
    char name[80];
    std::snprintf(name, sizeof(name), "%s-%05u-of-%05u.gguf", prefix.c_str(), static_cast<unsigned>(index),
                  static_cast<unsigned>(count));
    return dir / name;
}

ShardSpec shard(uint32_t no, bool model_metadata, TensorSpec tensor, std::vector<uint8_t> data) {
    ShardSpec spec;
    spec.no = no;
    spec.model_metadata = model_metadata;
    spec.tensor = std::move(tensor);
    spec.data = std::move(data);
    return spec;
}

// One shard as llama-gguf-split writes it: the model's metadata only in the first, the three split keys in each, and
// the shard's own tensor table and data section.
void write_shard(const std::filesystem::path& path, const ShardSpec& spec) {
    const uint64_t kv_count = 3 + (spec.model_metadata ? 4 : 0);
    Writer w(path);
    w.bytes("GGUF", 4);
    w.u32(3);
    w.u64(1);   // one tensor in this shard
    w.u64(kv_count);
    if (spec.model_metadata) {
        w.str("general.architecture");
        w.u32(8);   // string
        w.str(spec.architecture);
        w.str("testarch.block_count");
        w.u32(4);   // uint32
        w.u32(spec.block_count);
        w.str("testarch.embedding_length");
        w.u32(4);
        w.u32(spec.embedding_length);
        w.str("general.alignment");
        w.u32(4);
        w.u32(spec.alignment);
    }
    w.str("split.no");
    w.u32(2);   // uint16
    w.u16(static_cast<uint16_t>(spec.no));
    w.str("split.count");
    w.u32(spec.count_type);
    if (spec.count_type == 2) {
        w.u16(static_cast<uint16_t>(spec.count));
    } else {
        w.u32(spec.count);
    }
    w.str("split.tensors.count");
    w.u32(5);   // int32
    w.u32(static_cast<uint32_t>(spec.total_tensors));
    w.str(spec.tensor.name);
    w.u32(static_cast<uint32_t>(spec.tensor.dims.size()));
    for (const uint64_t d : spec.tensor.dims) {
        w.u64(d);
    }
    w.u32(static_cast<uint32_t>(spec.tensor.type));
    w.u64(spec.tensor.offset);
    w.pad_to(spec.alignment);
    const uint64_t bytes =
        spec.write_bytes == 0 ? spec.data.size() : std::min<uint64_t>(spec.write_bytes, spec.data.size());
    w.bytes(spec.data.data(), static_cast<size_t>(bytes));
    w.flush();
}

bool refused(const std::function<void()>& action, const std::string& needle, const char* what) {
    try {
        action();
    } catch (const std::exception& e) {
        const std::string message = e.what();
        if (message.find(needle) != std::string::npos) {
            std::printf("refused: %s: %s\n", what, message.c_str());
            return true;
        }
        std::fprintf(stderr, "FAILED: %s (message: %s)\n", what, message.c_str());
        return false;
    }
    std::fprintf(stderr, "FAILED: %s (no error)\n", what);
    return false;
}

bool test_shards(const std::filesystem::path& dir) {
    const auto root = dir / "shards";
    std::error_code error;
    std::filesystem::remove_all(root, error);
    std::filesystem::create_directories(root, error);
    bool ok = true;

    std::vector<uint8_t> f32(32);
    for (size_t i = 0; i < f32.size(); ++i) {
        f32[i] = static_cast<uint8_t>(i * 3 + 1);
    }
    std::vector<uint8_t> q8(34);
    for (size_t i = 0; i < q8.size(); ++i) {
        q8[i] = static_cast<uint8_t>(255 - i * 5);
    }
    const TensorSpec t_f32{"t.first", Type::F32, {8}, 0};
    const TensorSpec t_q8{"t.second", Type::Q8_0, {32}, 0};

    // A normal two-shard set: the model metadata and the tokenizer would live only in shard 1.
    {
        write_shard(shard_file(root, "good", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "good", 2, 2), shard(1, false, t_q8, q8));
        try {
            const std::unique_ptr<File> set = File::open(shard_file(root, "good", 1, 2).string());
            ok = check(set->shard_count() == 2, "two shards") && ok;
            ok = check(set->architecture() == "testarch", "the set's metadata comes from the first shard") && ok;
            ok = check(set->tensor_count() == 2, "the set merges both tensor tables") && ok;
            const auto* a = set->find("t.first");
            const auto* b = set->find("t.second");
            ok = check(a != nullptr && b != nullptr, "both tensors are found") && ok;
            if (a != nullptr && b != nullptr) {
                ok = check(a->shard == 0 && b->shard == 1, "find records the owning shard") && ok;
                ok = check(set->read(*a) == f32, "the first shard's tensor reads") && ok;
                ok = check(set->read(*b) == q8, "the second shard's tensor reads") && ok;
                const auto range = set->read(*b, 4, 6);
                ok = check(range.size() == 6 && std::memcmp(range.data(), q8.data() + 4, 6) == 0,
                           "a range of the second shard's tensor reads") &&
                     ok;
                std::printf("normal: %llu shards, %llu tensors, find/read/range ok\n",
                            static_cast<unsigned long long>(set->shard_count()),
                            static_cast<unsigned long long>(set->tensor_count()));
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAILED: a two-shard set opens (%s)\n", e.what());
            ok = false;
        }
    }

    // A shard that is not there.
    {
        write_shard(shard_file(root, "missing", 1, 2), shard(0, true, t_f32, f32));
        ok = refused([&] { (void)File::open(shard_file(root, "missing", 1, 2).string()); }, "incomplete",
                     "a missing shard is refused") &&
             ok;
    }

    // GGUF splits by tensor: a name may appear in exactly one file.
    {
        write_shard(shard_file(root, "duplicate", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "duplicate", 2, 2), shard(1, false, t_f32, f32));
        ok = refused([&] { (void)File::open(shard_file(root, "duplicate", 1, 2).string()); }, "repeats tensor",
                     "a duplicate tensor is refused") &&
             ok;
    }

    // A bad shard count and a bad shard number.
    {
        ShardSpec second = shard(1, false, t_q8, q8);
        second.count = 3;
        write_shard(shard_file(root, "badcount", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "badcount", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "badcount", 1, 2).string()); }, "split.count",
                     "a bad split count is refused") &&
             ok;
    }
    {
        write_shard(shard_file(root, "badid", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "badid", 2, 2), shard(0, false, t_q8, q8));   // split.no 0, not 1
        ok = refused([&] { (void)File::open(shard_file(root, "badid", 1, 2).string()); }, "split.no",
                     "a bad split number is refused") &&
             ok;
    }
    {
        ShardSpec second = shard(1, false, t_q8, q8);
        second.count_type = 4;   // uint32, where llama-gguf-split writes uint16
        write_shard(shard_file(root, "badtype", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "badtype", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "badtype", 1, 2).string()); }, "uint16 split.count",
                     "a wrongly typed split count is refused") &&
             ok;
    }

    // A tensor whose bytes would run past its shard: a tensor may never straddle two files.
    {
        ShardSpec second = shard(1, false, t_q8, q8);
        second.write_bytes = 10;
        write_shard(shard_file(root, "straddle", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "straddle", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "straddle", 1, 2).string()); }, "runs past the end",
                     "a tensor that straddles a shard is refused") &&
             ok;
    }

    // A shard from another architecture, another geometry or another alignment.
    {
        ShardSpec second = shard(1, true, t_q8, q8);
        second.architecture = "otherarch";
        write_shard(shard_file(root, "arch", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "arch", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "arch", 1, 2).string()); }, "architecture",
                     "a different architecture is refused") &&
             ok;
    }
    {
        ShardSpec second = shard(1, true, t_q8, q8);
        second.block_count = 99;
        write_shard(shard_file(root, "geometry", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "geometry", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "geometry", 1, 2).string()); }, "block_count",
                     "a different geometry is refused") &&
             ok;
    }
    {
        ShardSpec second = shard(1, true, t_q8, q8);
        second.alignment = 64;   // its data starts at 64, the first shard's at 32
        write_shard(shard_file(root, "alignment", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "alignment", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "alignment", 1, 2).string()); }, "alignment",
                     "a different alignment is refused") &&
             ok;
    }

    // A wrong total tensor count, a set opened by a non-first shard, and a split-declaring file with no shard name.
    {
        ShardSpec second = shard(1, false, t_q8, q8);
        second.total_tensors = 3;
        write_shard(shard_file(root, "total", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "total", 2, 2), second);
        ok = refused([&] { (void)File::open(shard_file(root, "total", 1, 2).string()); }, "split.tensors.count",
                     "a wrong tensor count is refused") &&
             ok;
    }
    {
        write_shard(shard_file(root, "notfirst", 1, 2), shard(0, true, t_f32, f32));
        write_shard(shard_file(root, "notfirst", 2, 2), shard(1, false, t_q8, q8));
        ok = refused([&] { (void)File::open(shard_file(root, "notfirst", 2, 2).string()); }, "open the first shard",
                     "a non-first shard is refused") &&
             ok;
    }
    {
        write_shard(root / "plain.gguf", shard(0, true, t_f32, f32));
        ok = refused([&] { (void)File::open((root / "plain.gguf").string()); }, "not a llama-gguf-split shard",
                     "a split-declaring file without a shard name is refused") &&
             ok;
    }

    std::filesystem::remove_all(root, error);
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

    ok = test_shards(dir) && ok;

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    std::filesystem::remove(path, error);
    std::filesystem::remove(bad_magic, error);
    std::filesystem::remove(truncated, error);
    return ok ? 0 : 1;
}
