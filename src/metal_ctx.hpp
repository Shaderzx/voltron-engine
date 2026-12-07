#pragma once

#include "config.hpp"
#include "vbin_format.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>

namespace voltron {

// Opaque handles wrapping Metal objects (so pure C++ .cpp files don't need Objective-C headers)
struct MetalBufferHandle {
    void* mtl_buffer = nullptr; // retained id<MTLBuffer> via CFBridgingRetain
    void* cpu_ptr = nullptr;    // non-null for Shared buffers
    size_t length = 0;
};

class MetalContext {
public:
    MetalContext() = default;
    ~MetalContext();
    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    bool init(const std::string& metallib_path, std::string& err);
    void shutdown();

    std::string device_name() const;
    size_t recommended_working_set_bytes() const;
    size_t current_allocated_bytes() const;
    bool supports_metal4() const;

    // Buffer creation (all tracked inside MTLResidencySet!)
    MetalBufferHandle alloc_private(size_t bytes);
    MetalBufferHandle alloc_shared(size_t bytes);
    MetalBufferHandle wrap_nocopy_shared(void* page_aligned_ptr, size_t page_aligned_bytes);
    void free_buffer(MetalBufferHandle& h);
    void commit_residency();

    // Pipeline lookup (cached by function name; backed by persistent MTLBinaryArchive)
    void* get_pipeline(const std::string& fn_name, std::string& err);
    void save_pipeline_cache();

    // Internal Obj-C handles (for .mm files)
    void* raw_device() const { return device_; }
    void* raw_queue() const { return queue_; }
    void* raw_residency_set() const { return residency_set_; }

private:
    void* device_ = nullptr;
    void* queue_ = nullptr;
    void* library_ = nullptr;
    void* residency_set_ = nullptr;
    void* binary_archive_ = nullptr;
    std::string archive_path_;
    bool archive_dirty_ = false;
    std::unordered_map<std::string, void*> pipelines_;
};

} // namespace voltron
