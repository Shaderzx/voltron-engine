#pragma once

#include "config.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace voltron {

static constexpr char VBIN_MAGIC[8] = {'V', 'T', 'R', 'N', '0', '0', '0', '1'};
static constexpr uint64_t VBIN_PAGE_ALIGN = 16384; // Apple Silicon 16 KiB page size

struct TensorEntry {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint64_t scales_offset = 0;
    uint64_t scales_bytes = 0;
    uint64_t biases_offset = 0;
    uint64_t biases_bytes = 0;
    uint64_t extra_offset = 0;   // e.g. q2 plane for Q6_G64
    uint64_t extra_bytes = 0;
    int group_size = 0;
};

struct MappedWeights {
    void* base_ptr = nullptr;
    size_t file_size = 0;
    size_t mapped_size = 0;      // rounded up to 16 KiB page boundary for Metal NoCopy
    int fd = -1;
    bool is_vbin = false;
    std::string quant_profile;
    ModelConfig config;
    std::unordered_map<std::string, TensorEntry> tensors;

    bool load(const std::string& path, std::string& err);
    void unload();
    const TensorEntry* find(const std::string& name) const;
    bool has(const std::string& name) const { return find(name) != nullptr; }

    MappedWeights() = default;
    ~MappedWeights() { unload(); }
    MappedWeights(const MappedWeights&) = delete;
    MappedWeights& operator=(const MappedWeights&) = delete;
};

} // namespace voltron
