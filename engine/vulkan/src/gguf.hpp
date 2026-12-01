// gguf.hpp - a small GGUF v3 reader for the Vulkan port.
//
// It reads the metadata this port needs and the table of tensors, and hands out a tensor's bytes on request.  It
// is deliberately independent of ggml: the Vulkan build needs no llama.cpp checkout, and the file's own blocks
// (Q4_K, Q8_0, F32, ...) are what the shaders decode.  A llama-gguf-split set is presented as one File: the first
// shard's metadata is the model's, find() searches every shard's table, and read() goes to the file that owns the
// tensor.  Memory mapping is not done; one range is read at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::vk::gguf {

// The ggml type ids a GGUF stores (the values of enum ggml_type).
enum class Type : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
};

const char* type_name(Type type);

// Values in one block, and bytes of one block: Q8_0 is 32 values in 34 bytes, Q4_K 256 in 144, NVFP4 64 in 36.
uint64_t type_block_values(Type type);
uint64_t type_block_bytes(Type type);

// Bytes of a tensor of `elements` values, or 0 when this reader does not know the type ("no" in type_name).
uint64_t type_size(Type type, uint64_t elements);

struct Tensor {
    std::string name;
    Type type = Type::F32;
    std::vector<uint64_t> dims;   // ne[0] first, as the file stores them
    uint64_t offset = 0;          // from the start of that shard's data section
    uint64_t bytes = 0;           // 0 when the type is unknown to this reader
    uint32_t shard = 0;           // the file of a split set that holds this tensor (0: the first, or a single file)
};

class File {
public:
    // Throws std::runtime_error with the reason on a bad file or an incomplete/inconsistent llama-gguf-split set.
    // A split set is opened by its first shard, `...-00001-of-0000N.gguf`; the other shards are found by that name.
    static std::unique_ptr<File> open(const std::string& path);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    const std::string& path() const { return path_; }
    uint64_t size() const { return size_; }

    const std::string& architecture() const { return architecture_; }
    uint64_t block_count() const { return block_count_; }
    uint64_t embedding_length() const { return embedding_length_; }
    uint64_t context_length() const { return context_length_; }
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t tensor_count() const { return tensors_.size(); }
    uint64_t kv_count() const { return kv_count_; }
    uint64_t shard_count() const { return shards_.size(); }

    const std::vector<Tensor>& tensors() const { return tensors_; }
    const Tensor* find(const std::string& name) const;

    // Scalar metadata by key.  `meta_array` returns an integer or boolean array (the model's window pattern, its
    // per-layer head counts); an absent key gives the fallback or an empty vector.
    uint64_t meta_u64(const std::string& key, uint64_t fallback = 0) const;
    // A split key's own type: uint16 for split.no/split.count and int32 for split.tensors.count.  False when the key
    // is absent or stored as another type; a file that merely borrows the names is refused by the shard loader.
    bool meta_u16(const std::string& key, uint16_t& out) const;
    bool meta_i32(const std::string& key, int32_t& out) const;
    float meta_f32(const std::string& key, float fallback = 0.0f) const;
    const std::vector<uint64_t>& meta_array(const std::string& key) const;
    // A float-array metadata value (the vision tower's image mean/std), or an empty vector.
    const std::vector<float>& meta_f32_array(const std::string& key) const;
    // A string-array metadata value (the tokenizer's vocabulary and merges), or an empty vector.
    const std::vector<std::string>& meta_strings(const std::string& key) const;
    // A string metadata value (the tokenizer's kind), or an empty string.
    const std::string& meta_string(const std::string& key) const;

    // `offset` and `bytes` are relative to the tensor's first byte; bytes=0 reads to the end of the tensor.
    std::vector<uint8_t> read(const Tensor& tensor, uint64_t offset = 0, uint64_t bytes = 0) const;

private:
    struct ShardInfo {
        std::string path;
        uint64_t data_offset = 0;
    };

    File() = default;
    static std::unique_ptr<File> open_one(const std::string& path);
    void parse();
    void load_shards(const std::string& first_path, const std::string& prefix, uint32_t count);

    std::string path_;
    uint64_t size_ = 0;
    std::string architecture_;
    uint64_t block_count_ = 0;
    uint64_t embedding_length_ = 0;
    uint64_t context_length_ = 0;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    uint64_t kv_count_ = 0;
    std::vector<Tensor> tensors_;
    std::vector<ShardInfo> shards_;
    std::unordered_map<std::string, size_t> by_name_;
    std::unordered_map<std::string, uint64_t> ints_;
    std::unordered_map<std::string, uint32_t> types_;
    std::unordered_map<std::string, float> floats_;
    std::unordered_map<std::string, std::vector<uint64_t>> arrays_;
    std::unordered_map<std::string, std::vector<float>> float_arrays_;
    std::unordered_map<std::string, std::vector<std::string>> string_arrays_;
    std::unordered_map<std::string, std::string> strings_;
    static const std::vector<uint64_t> kNoArray;
};

}  // namespace strata::vk::gguf
