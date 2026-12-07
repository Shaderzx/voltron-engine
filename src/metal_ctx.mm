#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <sys/stat.h>

namespace voltron {

MetalContext::~MetalContext() {
    shutdown();
}

bool MetalContext::init(const std::string& metallib_path, std::string& err) {
    shutdown();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "Metal: no default GPU device available";
            return false;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            err = "Metal: failed to create command queue";
            return false;
        }
        NSString* pathStr = [NSString stringWithUTF8String:metallib_path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        NSError* nsErr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&nsErr];
        if (!lib) {
            err = "Metal: failed to load metallib '" + metallib_path + "': " +
                  (nsErr ? std::string([[nsErr localizedDescription] UTF8String]) : "unknown error");
            return false;
        }

        // Persistent MTLBinaryArchive keyed by metallib size + mtime + GPU name
        id<MTLBinaryArchive> archive = nil;
        archive_path_.clear();
        archive_dirty_ = false;
        struct stat st{};
        if (stat(metallib_path.c_str(), &st) == 0) {
            const char* home = std::getenv("HOME");
            if (home && *home) {
                std::filesystem::path cdir = std::filesystem::path(home) / ".cache" / "voltron-engine";
                std::error_code ec;
                std::filesystem::create_directories(cdir, ec);
                std::ostringstream key;
                key << "pso_" << st.st_size << "_" << st.st_mtimespec.tv_sec
                    << "_" << st.st_mtimespec.tv_nsec << ".metallib.archive";
                archive_path_ = (cdir / key.str()).string();

                MTLBinaryArchiveDescriptor* adesc = [MTLBinaryArchiveDescriptor new];
                NSURL* aurl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
                if (std::filesystem::exists(archive_path_)) {
                    adesc.url = aurl;
                    archive = [dev newBinaryArchiveWithDescriptor:adesc error:&nsErr];
                }
                if (!archive) {
                    adesc.url = nil;
                    archive = [dev newBinaryArchiveWithDescriptor:adesc error:&nsErr];
                }
            }
        }

        id<MTLResidencySet> rset = nil;
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 64;
            desc.label = @"voltron.residency";
            rset = [dev newResidencySetWithDescriptor:desc error:&nsErr];
            if (rset) {
                [q addResidencySet:rset];
                [rset commit];
                [rset requestResidency];
            }
        }

        device_         = (void*)CFBridgingRetain(dev);
        queue_          = (void*)CFBridgingRetain(q);
        library_        = (void*)CFBridgingRetain(lib);
        residency_set_  = rset ? (void*)CFBridgingRetain(rset) : nullptr;
        binary_archive_ = archive ? (void*)CFBridgingRetain(archive) : nullptr;
        return true;
    }
}

void MetalContext::save_pipeline_cache() {
    if (!binary_archive_ || !archive_dirty_ || archive_path_.empty()) return;
    @autoreleasepool {
        id<MTLBinaryArchive> archive = (__bridge id<MTLBinaryArchive>)binary_archive_;
        NSURL* aurl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
        NSError* nsErr = nil;
        if ([archive serializeToURL:aurl error:&nsErr]) {
            archive_dirty_ = false;
        }
    }
}

void MetalContext::shutdown() {
    save_pipeline_cache();
    @autoreleasepool {
        for (auto& kv : pipelines_) {
            if (kv.second) {
                CFBridgingRelease(kv.second);
            }
        }
        pipelines_.clear();

        if (binary_archive_) {
            CFBridgingRelease(binary_archive_);
            binary_archive_ = nullptr;
        }
        archive_path_.clear();
        archive_dirty_ = false;

        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
                [rset endResidency];
            }
            CFBridgingRelease(residency_set_);
            residency_set_ = nullptr;
        }
        if (library_) {
            CFBridgingRelease(library_);
            library_ = nullptr;
        }
        if (queue_) {
            CFBridgingRelease(queue_);
            queue_ = nullptr;
        }
        if (device_) {
            CFBridgingRelease(device_);
            device_ = nullptr;
        }
    }
}

std::string MetalContext::device_name() const {
    if (!device_) return "";
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        return std::string([[dev name] UTF8String]);
    }
}

size_t MetalContext::recommended_working_set_bytes() const {
    if (!device_) return 0;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return static_cast<size_t>([dev recommendedMaxWorkingSetSize]);
}

size_t MetalContext::current_allocated_bytes() const {
    if (!device_) return 0;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return static_cast<size_t>([dev currentAllocatedSize]);
}

bool MetalContext::supports_metal4() const {
    if (!device_) return false;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
    return [dev supportsFamily:MTLGPUFamilyApple10];
}

MetalBufferHandle MetalContext::alloc_private(size_t bytes) {
    MetalBufferHandle h;
    if (!device_) return h;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        size_t alloc_len = std::max<size_t>(bytes, 16);
        id<MTLBuffer> buf = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModePrivate];
        if (!buf) return h;
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
                [rset addAllocation:buf];
            }
        }
        h.mtl_buffer = (void*)CFBridgingRetain(buf);
        h.cpu_ptr = nullptr;
        h.length = alloc_len;
        return h;
    }
}

MetalBufferHandle MetalContext::alloc_shared(size_t bytes) {
    MetalBufferHandle h;
    if (!device_) return h;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        size_t alloc_len = std::max<size_t>(bytes, 16);
        id<MTLBuffer> buf = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!buf) return h;
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
                [rset addAllocation:buf];
            }
        }
        h.mtl_buffer = (void*)CFBridgingRetain(buf);
        h.cpu_ptr = [buf contents];
        h.length = alloc_len;
        return h;
    }
}

MetalBufferHandle MetalContext::wrap_nocopy_shared(void* page_aligned_ptr, size_t page_aligned_bytes) {
    MetalBufferHandle h;
    if (!device_ || !page_aligned_ptr || page_aligned_bytes == 0) return h;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                   length:page_aligned_bytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!buf) return h;
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
                [rset addAllocation:buf];
            }
        }
        h.mtl_buffer = (void*)CFBridgingRetain(buf);
        h.cpu_ptr = page_aligned_ptr;
        h.length = page_aligned_bytes;
        return h;
    }
}

void MetalContext::free_buffer(MetalBufferHandle& h) {
    if (!h.mtl_buffer) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)h.mtl_buffer;
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
                [rset removeAllocation:buf];
            }
        }
        CFBridgingRelease(h.mtl_buffer);
        h.mtl_buffer = nullptr;
        h.cpu_ptr = nullptr;
        h.length = 0;
    }
}

void MetalContext::commit_residency() {
    if (!residency_set_) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)residency_set_;
            [rset commit];
            [rset requestResidency];
        }
    }
}

void* MetalContext::get_pipeline(const std::string& fn_name, std::string& err) {
    auto it = pipelines_.find(fn_name);
    if (it != pipelines_.end()) return it->second;

    if (!device_ || !library_) {
        err = "MetalContext not initialized";
        return nullptr;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library_;
        NSString* name = [NSString stringWithUTF8String:fn_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            err = "Metal: shader function not found in metallib: " + fn_name;
            return nullptr;
        }
        NSError* nsErr = nil;
        id<MTLComputePipelineState> pso = nil;
        if (binary_archive_) {
            id<MTLBinaryArchive> archive = (__bridge id<MTLBinaryArchive>)binary_archive_;
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.binaryArchives = @[archive];
            // Try cache-only first (instant if hit!)
            pso = [dev newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil
                                                       error:nil];
            if (!pso) {
                pso = [dev newComputePipelineStateWithDescriptor:desc
                                                         options:MTLPipelineOptionNone
                                                      reflection:nil
                                                           error:&nsErr];
                if (pso) {
                    if ([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                        archive_dirty_ = true;
                    }
                }
            }
        } else {
            pso = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
        }
        if (!pso) {
            err = "Metal: failed to create pipeline '" + fn_name + "': " +
                  (nsErr ? std::string([[nsErr localizedDescription] UTF8String]) : "unknown error");
            return nullptr;
        }
        void* handle = (void*)CFBridgingRetain(pso);
        pipelines_.emplace(fn_name, handle);
        return handle;
    }
}

} // namespace voltron
