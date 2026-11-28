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

std::unique_ptr<File> File::open(const std::string& path) {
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
        if (tensor.bytes == 0) {
            continue;  // a type this reader does not know; read() refuses it
        }
        if (tensor.offset > size_ - data_offset_ || tensor.bytes > size_ - data_offset_ - tensor.offset) {
            throw std::runtime_error("GGUF tensor " + tensor.name + " runs past the end of the file");
        }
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

float File::meta_f32(const std::string& key, float fallback) const {
    const auto it = floats_.find(key);
    return it == floats_.end() ? fallback : it->second;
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
    std::ifstream in(path_, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path_);
    }
    const uint64_t at = data_offset_ + tensor.offset + offset;
    in.seekg(static_cast<std::streamoff>(at));
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!in) {
        throw std::runtime_error("short read of " + tensor.name);
    }
    return out;
}

}  // namespace strata::vk::gguf
