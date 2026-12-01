// gguf.cpp - see gguf.hpp.
#include "gguf.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace strata::vk::gguf {
namespace {

class Reader {
public:
    Reader(const std::string& path, uint64_t size) : in_(path, std::ios::binary), size_(size) {
        if (!in_) {
            throw std::runtime_error("cannot open " + path);
        }
    }

    uint64_t pos() const { return pos_; }

    uint8_t u8() {
        uint8_t v = 0;
        read(&v, sizeof(v));
        return v;
    }
    uint16_t u16() {
        uint8_t b[2];
        read(b, sizeof(b));
        return static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    }
    uint32_t u32() {
        uint8_t b[4];
        read(b, sizeof(b));
        return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    }
    uint64_t u64() {
        uint8_t b[8];
        read(b, sizeof(b));
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) {
            v = (v << 8) | b[i];
        }
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        if (n > size_ - pos_) {
            throw std::runtime_error("GGUF string runs past the end of the file");
        }
        std::string s(static_cast<size_t>(n), '\0');
        read(s.data(), s.size());
        return s;
    }
    void skip(uint64_t n) {
        if (n > size_ - pos_) {
            throw std::runtime_error("GGUF skip runs past the end of the file");
        }
        pos_ += n;
        in_.seekg(static_cast<std::streamoff>(pos_));
        if (!in_) {
            throw std::runtime_error("GGUF seek failed");
        }
    }
    void read(void* dst, size_t n) {
        if (n > size_ - pos_) {
            throw std::runtime_error("GGUF read runs past the end of the file");
        }
        in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!in_) {
            throw std::runtime_error("GGUF read failed");
        }
        pos_ += n;
    }

private:
    std::ifstream in_;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
};

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

uint64_t kv_scalar_size(uint32_t type) {
    switch (type) {
        case 0:  // uint8
        case 1:  // int8
        case 7:  // bool
            return 1;
        case 2:  // uint16
        case 3:  // int16
            return 2;
        case 4:  // uint32
        case 5:  // int32
        case 6:  // float32
            return 4;
        case 10:  // uint64
        case 11:  // int64
        case 12:  // float64
            return 8;
        default:
            return 0;
    }
}

uint64_t dims_product(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) {
        if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d) {
            throw std::runtime_error("GGUF tensor has too many values");
        }
        n *= d;
    }
    return n;
}

// llama-gguf-split writes `<prefix>-00001-of-00002.gguf` ... `<prefix>-00002-of-00002.gguf` (llama.cpp's
// llama_split_path).  `split.no` is the 0-based number inside the file, `split.count` the shard count, and
// `split.tensors.count` the total number of tensors of the original model (llama-arch.cpp).  The first shard carries
// the model's metadata; the others carry only the three split keys.
struct ShardName {
    std::string prefix;   // the file name without "-NNNNN-of-NNNNN.gguf"
    uint32_t index = 0;   // 1-based, as the name says; split.no is index - 1
    uint32_t count = 0;
};

bool all_digits(const std::string& text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

uint32_t number_in(const std::string& digits) {
    uint32_t value = 0;
    for (char c : digits) {
        value = value * 10 + static_cast<uint32_t>(c - '0');
    }
    return value;
}

bool parse_shard_name(const std::string& path, ShardName& out) {
    const std::string name = std::filesystem::path(path).filename().string();
    const std::string suffix = ".gguf";
    if (name.size() < 20 || name.size() <= suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    const std::string stem = name.substr(0, name.size() - suffix.size());
    const std::string marker = "-of-";
    const size_t of = stem.rfind(marker);
    if (of == std::string::npos || of < 6 || of + marker.size() + 5 != stem.size()) {
        return false;
    }
    if (stem[of - 6] != '-') {
        return false;
    }
    const std::string index = stem.substr(of - 5, 5);
    const std::string count = stem.substr(of + marker.size(), 5);
    if (!all_digits(index) || !all_digits(count)) {
        return false;
    }
    const uint32_t i = number_in(index);
    const uint32_t n = number_in(count);
    if (i == 0 || n == 0 || i > n) {
        return false;
    }
    out.prefix = stem.substr(0, of - 6);
    out.index = i;
    out.count = n;
    return true;
}

std::string shard_path(const std::string& first_path, const std::string& prefix, uint32_t index, uint32_t count) {
    char suffix[40];
    std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf", static_cast<unsigned>(index),
                  static_cast<unsigned>(count));
    return (std::filesystem::path(first_path).parent_path() / (prefix + suffix)).string();
}

}  // namespace

const char* type_name(Type type) {
    switch (type) {
        case Type::F32: return "F32";
        case Type::F16: return "F16";
        case Type::Q4_0: return "Q4_0";
        case Type::Q4_1: return "Q4_1";
        case Type::Q5_0: return "Q5_0";
        case Type::Q5_1: return "Q5_1";
        case Type::Q8_0: return "Q8_0";
        case Type::Q8_1: return "Q8_1";
        case Type::Q2_K: return "Q2_K";
        case Type::Q3_K: return "Q3_K";
        case Type::Q4_K: return "Q4_K";
        case Type::Q5_K: return "Q5_K";
        case Type::Q6_K: return "Q6_K";
        case Type::Q8_K: return "Q8_K";
        case Type::IQ2_XXS: return "IQ2_XXS";
        case Type::IQ2_XS: return "IQ2_XS";
        case Type::IQ3_XXS: return "IQ3_XXS";
        case Type::IQ1_S: return "IQ1_S";
        case Type::IQ4_NL: return "IQ4_NL";
        case Type::IQ3_S: return "IQ3_S";
        case Type::IQ2_S: return "IQ2_S";
        case Type::IQ4_XS: return "IQ4_XS";
        case Type::I8: return "I8";
        case Type::I16: return "I16";
        case Type::I32: return "I32";
        case Type::I64: return "I64";
        case Type::F64: return "F64";
        case Type::IQ1_M: return "IQ1_M";
        case Type::BF16: return "BF16";
        case Type::TQ1_0: return "TQ1_0";
        case Type::TQ2_0: return "TQ2_0";
        case Type::MXFP4: return "MXFP4";
        case Type::NVFP4: return "NVFP4";
        case Type::Q1_0: return "Q1_0";
        case Type::Q2_0: return "Q2_0";
        default: return "no";
    }
}

uint64_t type_block_values(Type type) {
    switch (type) {
        case Type::F32:
        case Type::F16:
        case Type::BF16:
        case Type::I8:
        case Type::I16:
        case Type::I32:
        case Type::I64:
        case Type::F64:
            return 1;
        case Type::Q4_0:
        case Type::Q4_1:
        case Type::Q5_0:
        case Type::Q5_1:
        case Type::Q8_0:
        case Type::Q8_1:
        case Type::IQ4_NL:
        case Type::MXFP4:
            return 32;
        case Type::Q2_K:
        case Type::Q3_K:
        case Type::Q4_K:
        case Type::Q5_K:
        case Type::Q6_K:
        case Type::Q8_K:
            return 256;
        case Type::NVFP4:
            return 64;
        default:
            return 0;
    }
}

uint64_t type_block_bytes(Type type) {
    switch (type) {
        case Type::F32: return 4;
        case Type::F16:
        case Type::BF16: return 2;
        case Type::I8: return 1;
        case Type::I16: return 2;
        case Type::I32: return 4;
        case Type::I64: return 8;
        case Type::F64: return 8;
        case Type::Q4_0: return 18;
        case Type::Q4_1: return 20;
        case Type::Q5_0: return 22;
        case Type::Q5_1: return 24;
        case Type::Q8_0: return 34;
        case Type::Q8_1: return 36;
        case Type::Q2_K: return 84;
        case Type::Q3_K: return 110;
        case Type::Q4_K: return 144;
        case Type::Q5_K: return 176;
        case Type::Q6_K: return 210;
        case Type::Q8_K: return 292;
        case Type::MXFP4: return 17;
        case Type::NVFP4: return 36;
        default: return 0;
    }
}

uint64_t type_size(Type type, uint64_t elements) {
    const uint64_t values = type_block_values(type);
    const uint64_t bytes = type_block_bytes(type);
    if (values == 0 || bytes == 0) {
        return 0;
    }
    if (elements % values != 0) {
        throw std::runtime_error(std::string("tensor is not a whole number of ") + type_name(type) + " blocks");
    }
    return elements / values * bytes;
}

std::unique_ptr<File> File::open_one(const std::string& path) {
    auto file = std::unique_ptr<File>(new File());
    file->path_ = path;
    std::error_code error;
    file->size_ = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("cannot stat " + path + ": " + error.message());
    }
    file->parse();
    return file;
}

std::unique_ptr<File> File::open(const std::string& path) {
    ShardName name;
    const bool shard_name = parse_shard_name(path, name);
    auto file = open_one(path);
    uint16_t declared_count = 0;
    const uint64_t declared = file->meta_u16("split.count", declared_count) ? declared_count : 0;
    if ((!shard_name || name.count == 1) && declared > 1) {
        throw std::runtime_error(path + " declares split.count " + std::to_string(declared) +
                                 " but its name is not a llama-gguf-split shard; open the first shard "
                                 "...-00001-of-0000N.gguf or merge the set");
    }
    if (!shard_name || name.count == 1) {
        return file;
    }
    if (name.index != 1) {
        throw std::runtime_error(path + " is shard " + std::to_string(name.index) + " of " +
                                 std::to_string(name.count) + "; open the first shard " +
                                 shard_path(path, name.prefix, 1, name.count));
    }
    if (name.count > 65535) {
        throw std::runtime_error(path + " names " + std::to_string(name.count) +
                                 " shards; split.count is a uint16, so this cannot be a llama-gguf-split set");
    }
    file->load_shards(path, name.prefix, name.count);
    return file;
}

File::~File() = default;

void File::parse() {
    Reader reader(path_, size_);
    char magic[4] = {};
    reader.read(magic, sizeof(magic));
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error(path_ + " is not a GGUF file");
    }
    const uint32_t version = reader.u32();
    if (version != 3) {
        throw std::runtime_error("GGUF version " + std::to_string(version) + " is not supported (need 3)");
    }
    const uint64_t n_tensors = reader.u64();
    kv_count_ = reader.u64();
    if (n_tensors > 1'000'000 || kv_count_ > 1'000'000) {
        throw std::runtime_error("GGUF header counts are implausible");
    }

    // Scalar values and the small integer/boolean arrays this port uses.  Everything else is skipped by its
    // encoded size, so a 200k-entry tokenizer array costs a pass over the file, not memory.
    std::unordered_map<std::string, std::string> strings;

    const bool dump_meta = std::getenv("STRATA_VK_META") != nullptr;
    for (uint64_t i = 0; i < kv_count_; ++i) {
        const std::string key = reader.str();
        const uint32_t type = reader.u32();
        types_[key] = type;
        if (dump_meta) {
            std::fprintf(stderr, "%s type %u\n", key.c_str(), type);
        }
        if (type == 9) {  // array
            const uint32_t element_type = reader.u32();
            const uint64_t count = reader.u64();
            const bool small_integer = element_type == 0 || element_type == 1 || element_type == 4 ||
                                       element_type == 5 || element_type == 7;
            if (element_type == 8) {
                const bool keep = key.rfind("tokenizer.", 0) == 0;   // the vocabulary, the merges
                if (keep) {
                    std::vector<std::string> values;
                    values.reserve(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        values.push_back(reader.str());
                    }
                    string_arrays_[key] = std::move(values);
                } else {
                    for (uint64_t j = 0; j < count; ++j) {
                        (void)reader.str();
                    }
                }
            } else if (small_integer && count <= 4096 && key.rfind("tokenizer.", 0) != 0) {
                std::vector<uint64_t> values(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    values[static_cast<size_t>(j)] = kv_scalar_size(element_type) == 1 ? reader.u8() : reader.u32();
                }
                arrays_[key] = std::move(values);
            } else if (element_type == 6 && count <= 4096) {   // float32: the vision tower's image mean/std
                std::vector<float> values(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    const uint32_t bits = reader.u32();
                    std::memcpy(&values[static_cast<size_t>(j)], &bits, sizeof(float));
                }
                float_arrays_[key] = std::move(values);
            } else {
                const uint64_t size = kv_scalar_size(element_type);
                if (size == 0) {
                    throw std::runtime_error("GGUF array type " + std::to_string(element_type) + " is not valid");
                }
                if (count > (std::numeric_limits<uint64_t>::max() / size)) {
                    throw std::runtime_error("GGUF array is too large");
                }
                reader.skip(count * size);
            }
        } else if (type == 8) {  // string
            strings[key] = reader.str();
            if (dump_meta) {
                std::fprintf(stderr, "%s = %s\n", key.c_str(), strings[key].c_str());
            }
        } else if (type == 6) {  // float32
            const uint32_t bits = reader.u32();
            float value = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            floats_[key] = value;
        } else {
            const uint64_t size = kv_scalar_size(type);
            if (size == 0) {
                throw std::runtime_error("GGUF value type " + std::to_string(type) + " is not valid");
            }
            uint64_t value = 0;
            if (size == 1) {
                value = reader.u8();
            } else if (size == 2) {
                value = reader.u16();
            } else if (size == 4) {
                value = reader.u32();
            } else {
                value = reader.u64();
            }
            ints_[key] = value;
        }
    }

    strings_ = strings;
    const auto str = [&strings](const std::string& key) -> std::string {
        const auto it = strings.find(key);
        return it == strings.end() ? std::string() : it->second;
    };
    const auto num = [this](const std::string& key) -> uint64_t {
        const auto it = ints_.find(key);
        return it == ints_.end() ? 0 : it->second;
    };

    architecture_ = str("general.architecture");
    block_count_ = num(architecture_ + ".block_count");
    embedding_length_ = num(architecture_ + ".embedding_length");
    context_length_ = num(architecture_ + ".context_length");
    const uint64_t alignment = num("general.alignment");
    alignment_ = alignment == 0 ? 32 : alignment;
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0) {
        throw std::runtime_error("GGUF alignment is not a power of two");
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor tensor;
        tensor.name = reader.str();
        const uint32_t n_dims = reader.u32();
        if (n_dims == 0 || n_dims > 8) {
            throw std::runtime_error("GGUF tensor " + tensor.name + " has " + std::to_string(n_dims) + " dimensions");
        }
        tensor.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            tensor.dims[d] = reader.u64();
        }
        tensor.type = static_cast<Type>(reader.u32());
        tensor.offset = reader.u64();
        tensor.bytes = type_size(tensor.type, dims_product(tensor.dims));
        if (!by_name_.emplace(tensor.name, tensors_.size()).second) {
            throw std::runtime_error("GGUF tensor " + tensor.name + " appears twice");
        }
        tensors_.push_back(std::move(tensor));
    }

    data_offset_ = align_up(reader.pos(), alignment_);
    if (data_offset_ > size_) {
        throw std::runtime_error("GGUF data section starts past the end of the file");
    }
    for (const Tensor& tensor : tensors_) {
        if (tensor.offset % alignment_ != 0) {
            throw std::runtime_error("GGUF tensor " + tensor.name + " starts at byte " + std::to_string(tensor.offset) +
                                     ", which is not a multiple of the file's alignment " + std::to_string(alignment_));
        }
        if (tensor.bytes == 0) {
            continue;  // a type this reader does not know; read() refuses it
        }
        if (tensor.offset > size_ - data_offset_ || tensor.bytes > size_ - data_offset_ - tensor.offset) {
            throw std::runtime_error("GGUF tensor " + tensor.name + " runs past the end of the file");
        }
    }
    shards_.clear();
    shards_.push_back({path_, data_offset_});
}

void File::load_shards(const std::string& first_path, const std::string& prefix, uint32_t count) {
    uint16_t declared_count = 0;
    if (!meta_u16("split.count", declared_count)) {
        throw std::runtime_error("the first shard " + first_path + " has no uint16 split.count (expected " +
                                 std::to_string(count) + ")");
    }
    if (declared_count != count) {
        throw std::runtime_error("the first shard " + first_path + " declares split.count " +
                                 std::to_string(declared_count) + " but its name says " + std::to_string(count));
    }
    uint16_t first_no = 0;
    if (!meta_u16("split.no", first_no)) {
        throw std::runtime_error("the first shard " + first_path + " has no uint16 split.no (expected 0)");
    }
    if (first_no != 0) {
        throw std::runtime_error("the first shard " + first_path + " has split.no " + std::to_string(first_no) +
                                 " (expected 0)");
    }
    int32_t declared_t = 0;
    if (!meta_i32("split.tensors.count", declared_t)) {
        throw std::runtime_error("the first shard " + first_path +
                                 " has no int32 split.tensors.count, so the set's tensor count cannot be checked");
    }
    if (declared_t < 0) {
        throw std::runtime_error("the first shard " + first_path + " declares a negative split.tensors.count " +
                                 std::to_string(declared_t));
    }
    const uint64_t declared_tensors = static_cast<uint64_t>(declared_t);
    if (declared_tensors > 10'000'000) {
        throw std::runtime_error("the first shard " + first_path + " declares an implausible split.tensors.count " +
                                 std::to_string(declared_tensors));
    }
    for (uint32_t i = 1; i < count; ++i) {
        const std::string path = shard_path(first_path, prefix, i + 1, count);
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error)) {
            throw std::runtime_error("the shard set " + first_path + " is incomplete: shard " +
                                     std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") is missing" + (error ? " (" + error.message() + ")" : ""));
        }
        std::unique_ptr<File> shard;
        try {
            shard = open_one(path);
        } catch (const std::exception& exc) {
            throw std::runtime_error("the shard set " + first_path + " has an unreadable shard " +
                                     std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path + "): " +
                                     exc.what());
        }
        uint16_t no = 0;
        if (!shard->meta_u16("split.no", no)) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has no uint16 split.no (expected " + std::to_string(i) + ")");
        }
        if (no != i) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has split.no " + std::to_string(no) + ", expected " + std::to_string(i));
        }
        uint16_t shard_count = 0;
        if (!shard->meta_u16("split.count", shard_count)) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has no uint16 split.count (expected " + std::to_string(count) + ")");
        }
        if (shard_count != count) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has split.count " + std::to_string(shard_count) + ", expected " +
                                     std::to_string(count));
        }
        int32_t shard_t = 0;
        if (!shard->meta_i32("split.tensors.count", shard_t)) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has no int32 split.tensors.count (the first shard declares " +
                                     std::to_string(declared_tensors) + ")");
        }
        if (shard_t < 0) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") declares a negative split.tensors.count " + std::to_string(shard_t));
        }
        const uint64_t shard_tensors = static_cast<uint64_t>(shard_t);
        if (shard_tensors != declared_tensors) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") declares split.tensors.count " + std::to_string(shard_tensors) +
                                     ", the first shard declares " + std::to_string(declared_tensors));
        }
        if (!shard->architecture_.empty() && shard->architecture_ != architecture_) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") is for architecture " + shard->architecture_ + ", the first shard is for " +
                                     architecture_);
        }
        if (shard->block_count_ != 0 && shard->block_count_ != block_count_) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has block_count " + std::to_string(shard->block_count_) +
                                     ", the first shard has " + std::to_string(block_count_));
        }
        if (shard->embedding_length_ != 0 && shard->embedding_length_ != embedding_length_) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has embedding_length " + std::to_string(shard->embedding_length_) +
                                     ", the first shard has " + std::to_string(embedding_length_));
        }
        if (shard->context_length_ != 0 && shard->context_length_ != context_length_) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has context_length " + std::to_string(shard->context_length_) +
                                     ", the first shard has " + std::to_string(context_length_));
        }
        const uint64_t shard_alignment = shard->meta_u64("general.alignment", 0);
        if (shard_alignment != 0 && shard->alignment_ != alignment_) {
            throw std::runtime_error("shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + path +
                                     ") has alignment " + std::to_string(shard->alignment_) +
                                     ", the first shard has " + std::to_string(alignment_));
        }
        for (Tensor tensor : shard->tensors_) {
            tensor.shard = i;
            if (!by_name_.emplace(tensor.name, tensors_.size()).second) {
                throw std::runtime_error("the shard set " + first_path + " repeats tensor " + tensor.name + " in shard " +
                                         std::to_string(i + 1) + "; GGUF splits by tensor, so every tensor must appear "
                                         "in exactly one file");
            }
            tensors_.push_back(std::move(tensor));
        }
        shards_.push_back({path, shard->data_offset_});
    }
    if (tensors_.size() != declared_tensors) {
        throw std::runtime_error("the shard set " + first_path + " declares " + std::to_string(declared_tensors) +
                                 " tensors but its files hold " + std::to_string(tensors_.size()));
    }
}

const Tensor* File::find(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const std::vector<uint64_t> File::kNoArray;

uint64_t File::meta_u64(const std::string& key, uint64_t fallback) const {
    const auto it = ints_.find(key);
    return it == ints_.end() ? fallback : it->second;
}

bool File::meta_u16(const std::string& key, uint16_t& out) const {
    const auto value = ints_.find(key);
    const auto type = types_.find(key);
    if (value == ints_.end() || type == types_.end() || type->second != 2 || value->second > 0xFFFF) {
        return false;
    }
    out = static_cast<uint16_t>(value->second);
    return true;
}

bool File::meta_i32(const std::string& key, int32_t& out) const {
    const auto value = ints_.find(key);
    const auto type = types_.find(key);
    if (value == ints_.end() || type == types_.end() || type->second != 5) {
        return false;
    }
    out = static_cast<int32_t>(static_cast<uint32_t>(value->second));
    return true;
}

float File::meta_f32(const std::string& key, float fallback) const {
    const auto it = floats_.find(key);
    return it == floats_.end() ? fallback : it->second;
}

const std::vector<float>& File::meta_f32_array(const std::string& key) const {
    static const std::vector<float> empty;
    const auto it = float_arrays_.find(key);
    return it == float_arrays_.end() ? empty : it->second;
}

const std::vector<std::string>& File::meta_strings(const std::string& key) const {
    static const std::vector<std::string> empty;
    const auto it = string_arrays_.find(key);
    return it == string_arrays_.end() ? empty : it->second;
}

const std::string& File::meta_string(const std::string& key) const {
    static const std::string empty;
    const auto it = strings_.find(key);
    return it == strings_.end() ? empty : it->second;
}

const std::vector<uint64_t>& File::meta_array(const std::string& key) const {
    const auto it = arrays_.find(key);
    return it == arrays_.end() ? kNoArray : it->second;
}

std::vector<uint8_t> File::read(const Tensor& tensor, uint64_t offset, uint64_t bytes) const {
    if (tensor.bytes == 0) {
        throw std::runtime_error("cannot read " + tensor.name + ": type " + type_name(tensor.type) +
                                 " is not implemented");
    }
    if (bytes == 0) {
        if (offset > tensor.bytes) {
            throw std::runtime_error("read of " + tensor.name + " starts past its end");
        }
        bytes = tensor.bytes - offset;
    }
    if (offset > tensor.bytes || bytes > tensor.bytes - offset) {
        throw std::runtime_error("read of " + tensor.name + " is past its end");
    }
    if (tensor.shard >= shards_.size()) {
        throw std::runtime_error("tensor " + tensor.name + " names shard " + std::to_string(tensor.shard) +
                                 ", but this file set has " + std::to_string(shards_.size()));
    }
    const ShardInfo& shard = shards_[tensor.shard];
    std::ifstream in(shard.path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + shard.path);
    }
    const uint64_t at = shard.data_offset + tensor.offset + offset;
    in.seekg(static_cast<std::streamoff>(at));
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!in) {
        throw std::runtime_error("short read of " + tensor.name);
    }
    return out;
}

}  // namespace strata::vk::gguf
