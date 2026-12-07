#include "vbin_format.hpp"
#include "json_min.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace voltron {
namespace {

using U64 = uint64_t;

bool fail(std::string& err, std::string message) {
    err = std::move(message);
    return false;
}

U64 le_u64(const unsigned char* data) {
    U64 value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= static_cast<U64>(data[i]) << (8 * i);
    return value;
}

U64 page_align(U64 size) {
    return (size + VBIN_PAGE_ALIGN - 1) & ~(VBIN_PAGE_ALIGN - 1);
}

bool read_u64(const JsonValue* v, U64& out) {
    if (!v || !v->is_int() || v->ival < 0) return false;
    out = static_cast<U64>(v->ival);
    return true;
}

bool read_int(const JsonValue* value, int& out) {
    if (!value || !value->is_int() ||
        value->ival < std::numeric_limits<int>::min() || value->ival > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(value->ival);
    return true;
}

bool in_range(U64 offset, U64 size, U64 end) {
    return offset <= end && size <= end - offset;
}

const JsonValue* field(const JsonValue* value, const std::string& key) {
    return value ? value->find(key) : nullptr;
}

void number(const JsonValue& src, const char* key, int& out) {
    read_int(src.find(key), out);
}

void number(const JsonValue& src, const char* key, float& out) {
    if (const auto* value = src.find(key)) out = static_cast<float>(value->as_double(out));
}

void flag(const JsonValue& src, const char* key, bool& out) {
    if (const auto* value = src.find(key)) out = value->as_bool(out);
}

bool parse_ngram_configs(const JsonValue* src, ModelConfig& model, std::string& err) {
    if (!src) return true;
    if (!src->is_array()) return fail(err, "ngram_configs must be an array");
    for (const auto& value : src->arr) {
        if (!value.is_object()) return fail(err, "invalid N-gram config");
        NgramLayerConfig cfg;
        cfg.hidden_size = model.hidden_size;
        cfg.vocab_size = model.vocab_size;
        cfg.eos_token_id = model.eos_token_id;
        cfg.pad_token_id = model.pad_token_id;
        cfg.layer_index = static_cast<int>(model.ngram_configs.size());
        number(value, "hidden_size", cfg.hidden_size);
        number(value, "vocab_size", cfg.vocab_size);
        number(value, "ngram_size", cfg.ngram_size);
        number(value, "heads_per_ngram", cfg.heads_per_ngram);
        number(value, "embed_dim", cfg.embed_dim);
        number(value, "base_bucket", cfg.base_bucket);
        number(value, "inject_layer", cfg.inject_layer);
        number(value, "conv_kernel", cfg.conv_kernel);
        number(value, "conv_dilation", cfg.conv_dilation);
        number(value, "layer_index", cfg.layer_index);
        number(value, "seed", cfg.seed);
        number(value, "eos_token_id", cfg.eos_token_id);
        number(value, "pad_token_id", cfg.pad_token_id);
        number(value, "norm_eps", cfg.norm_eps);
        flag(value, "use_domain_gate", cfg.use_domain_gate);

        const int64_t heads = (static_cast<int64_t>(cfg.ngram_size) - 1) * cfg.heads_per_ngram;
        if (cfg.ngram_size < 2 || cfg.heads_per_ngram < 1 ||
            heads > cfg.embed_dim || cfg.embed_dim % heads != 0 ||
            cfg.inject_layer < 0 || cfg.inject_layer >= model.num_hidden_layers ||
            cfg.layer_index != static_cast<int>(model.ngram_configs.size()) ||
            cfg.hidden_size != model.hidden_size || cfg.vocab_size != model.vocab_size ||
            cfg.base_bucket < 1 || cfg.conv_kernel < 1 || cfg.conv_dilation < 1 ||
            (static_cast<int64_t>(cfg.conv_kernel) - 1) * cfg.conv_dilation > std::numeric_limits<int>::max()) {
            return fail(err, "invalid N-gram layer dimensions or index");
        }
        model.ngram_configs.push_back(cfg);
    }
    return true;
}

void apply_rope(const JsonValue* src, float& theta, float& fraction) {
    if (!src || !src->is_object()) return;
    number(*src, "rope_theta", theta);
    number(*src, "partial_rotary_factor", fraction);
}

bool parse_model_config(const JsonValue* src, ModelConfig& cfg, std::string& err) {
    if (!src || !src->is_object()) return fail(err, "missing or invalid model_config");
    number(*src, "vocab_size", cfg.vocab_size);
    number(*src, "hidden_size", cfg.hidden_size);
    number(*src, "intermediate_size", cfg.intermediate_size);
    number(*src, "num_hidden_layers", cfg.num_hidden_layers);
    number(*src, "num_attention_heads", cfg.num_attention_heads);
    cfg.num_key_value_heads = cfg.num_attention_heads;
    number(*src, "num_key_value_heads", cfg.num_key_value_heads);
    if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 || cfg.hidden_size <= 0 ||
        cfg.num_hidden_layers <= 0 || cfg.intermediate_size <= 0 || cfg.vocab_size <= 0) {
        return fail(err, "invalid model dimensions");
    }
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    number(*src, "head_dim", cfg.head_dim);
    if (cfg.head_dim <= 0 || cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
        return fail(err, "invalid attention head dimensions");
    }
    number(*src, "conv_L_cache", cfg.conv_L_cache);
    number(*src, "sliding_window", cfg.sliding_window);
    number(*src, "max_position_embeddings", cfg.max_position_embeddings);
    number(*src, "rms_norm_eps", cfg.norm_eps);
    number(*src, "norm_eps", cfg.norm_eps);
    number(*src, "bos_token_id", cfg.bos_token_id);
    number(*src, "eos_token_id", cfg.eos_token_id);
    if (const auto* eos = src->find("eos_token_id"); eos && eos->is_array() && !eos->arr.empty()) {
        read_int(&eos->arr.front(), cfg.eos_token_id);
    }
    number(*src, "pad_token_id", cfg.pad_token_id);
    flag(*src, "conv_bias", cfg.conv_bias);
    flag(*src, "tie_word_embeddings", cfg.tie_word_embeddings);
    flag(*src, "use_sandwich_norm", cfg.use_sandwich_norm);

    number(*src, "rope_theta", cfg.full_rope_theta);
    number(*src, "partial_rotary_factor", cfg.full_partial_rotary_factor);
    const auto* rope = src->find("rope_parameters");
    apply_rope(rope, cfg.full_rope_theta, cfg.full_partial_rotary_factor);
    apply_rope(field(rope, "full_attention"), cfg.full_rope_theta, cfg.full_partial_rotary_factor);
    apply_rope(field(rope, "sliding_attention"), cfg.sliding_rope_theta, cfg.sliding_partial_rotary_factor);
    number(*src, "full_rope_theta", cfg.full_rope_theta);
    number(*src, "full_partial_rotary_factor", cfg.full_partial_rotary_factor);
    number(*src, "sliding_rope_theta", cfg.sliding_rope_theta);
    number(*src, "sliding_partial_rotary_factor", cfg.sliding_partial_rotary_factor);

    const auto* types = src->find("layer_types");
    if (!types || !types->is_array() || types->arr.size() != static_cast<size_t>(cfg.num_hidden_layers)) {
        return fail(err, "layer_types count does not match num_hidden_layers");
    }
    for (const auto& type : types->arr) {
        const auto& name = type.as_string();
        if (name == "conv" || name == "short_conv" || (type.is_int() && type.ival == 0)) {
            cfg.layer_types.push_back(LayerType::CONV);
        } else if (name == "sliding_attention" || (type.is_int() && type.ival == 1)) {
            cfg.layer_types.push_back(LayerType::SLIDING_ATTENTION);
        } else if (name == "full_attention" || name == "attention" || (type.is_int() && type.ival == 2)) {
            cfg.layer_types.push_back(LayerType::FULL_ATTENTION);
        } else {
            return fail(err, "unsupported layer type: " + type.dump());
        }
    }
    return true;
}

bool parse_dtype(std::string_view text, DType& dtype) {
    if (text == "BF16") text = "bf16";
    if (text == "F16") text = "fp16";
    if (text == "F32") text = "fp32";
    if (text == "I64") text = "i64";
    constexpr DType known[] = {
        DType::BF16, DType::FP16, DType::FP32, DType::I64,
        DType::Q8_G64, DType::Q4_G64, DType::Q4_G32, DType::Q6_G64, DType::INT8_ROW,
    };
    for (auto value : known) {
        if (text == dtype_name(value)) {
            dtype = value;
            return true;
        }
    }
    return false;
}

bool parse_shape(const JsonValue* src, std::vector<int64_t>& out, U64& elements) {
    if (!src || !src->is_array()) return false;
    elements = 1;
    for (const auto& dim : src->arr) {
        U64 size;
        if (!read_u64(&dim, size) || (size && elements > std::numeric_limits<U64>::max() / size)) {
            return false;
        }
        elements *= size;
        out.push_back(dim.ival);
    }
    return true;
}

bool validate_sizes(const TensorEntry& e, U64 elements) {
    U64 data = elements;
    U64 scales = 0;
    U64 biases = 0;
    U64 extra = 0;
    int group = 0;
    switch (e.dtype) {
        case DType::BF16:
        case DType::FP16:
        case DType::FP32:
        case DType::I64: {
            unsigned width = e.dtype == DType::I64 ? 8 : e.dtype == DType::FP32 ? 4 : 2;
            if (elements > std::numeric_limits<U64>::max() / width) return false;
            data = elements * width;
            break;
        }
        case DType::INT8_ROW:
            if (e.shape.size() != 2 || e.shape[1] <= 0) return false;
            scales = static_cast<U64>(e.shape[0]) * 2;
            break;
        case DType::Q8_G64:
        case DType::Q4_G64:
        case DType::Q4_G32:
        case DType::Q6_G64:
            group = e.dtype == DType::Q4_G32 ? 32 : 64;
            if (e.shape.size() != 2 || e.shape[1] <= 0 || e.shape[1] % group != 0) return false;
            scales = (elements / group) * 2;
            if (e.dtype != DType::Q8_G64) {
                data = elements / 2;
                biases = scales;
            }
            if (e.dtype == DType::Q6_G64) extra = elements / 4;
            break;
    }
    return e.data_bytes == data && e.scales_bytes == scales && e.biases_bytes == biases &&
           e.extra_bytes == extra && e.group_size == group;
}

using Ranges = std::vector<std::pair<U64, U64>>;

bool add_range(Ranges& ranges, U64 offset, U64 bytes, U64 begin, U64 end) {
    if (offset < begin || !in_range(offset, bytes, end)) return false;
    if (bytes) ranges.emplace_back(offset, offset + bytes);
    return true;
}

bool parse_vbin_plane(const JsonValue& src, const char* plane, U64& offset, U64& bytes,
                      U64 begin, U64 end, Ranges& ranges, bool required = false) {
    const std::string prefix(plane);
    const auto* start = src.find(prefix + "_offset");
    const auto* count = src.find(prefix + "_bytes");
    if (!start && !count) return !required;
    if (!read_u64(start, offset) || !read_u64(count, bytes)) return false;
    if (!required && bytes == 0 && offset == 0) return true;
    return offset % 256 == 0 && add_range(ranges, offset, bytes, begin, end);
}

bool parse_tensors(MappedWeights& map, const JsonValue& entries, U64 begin, std::string& err) {
    Ranges ranges;
    auto read_entry = [&](const std::string& name, const JsonValue& value) {
        TensorEntry e;
        e.name = name;
        const auto* dtype = value.find("dtype");
        U64 elements;
        bool valid = !name.empty() && dtype && parse_dtype(dtype->as_string(), e.dtype) &&
                     parse_shape(value.find("shape"), e.shape, elements);
        if (map.is_vbin && valid) {
            const auto* group = value.find("group_size");
            valid = (!group || read_int(group, e.group_size)) &&
                parse_vbin_plane(value, "data", e.data_offset, e.data_bytes, begin, map.file_size, ranges, true) &&
                parse_vbin_plane(value, "scales", e.scales_offset, e.scales_bytes, begin, map.file_size, ranges) &&
                parse_vbin_plane(value, "biases", e.biases_offset, e.biases_bytes, begin, map.file_size, ranges) &&
                parse_vbin_plane(value, "extra", e.extra_offset, e.extra_bytes, begin, map.file_size, ranges);
        } else if (valid) {
            const auto* offsets = value.find("data_offsets");
            U64 lo, hi;
            valid = e.dtype <= DType::I64 && offsets && offsets->is_array() && offsets->arr.size() == 2 &&
                    read_u64(&offsets->arr[0], lo) && read_u64(&offsets->arr[1], hi) &&
                    lo <= hi && hi <= map.file_size - begin;
            if (valid) {
                e.data_offset = begin + lo;
                e.data_bytes = hi - lo;
                valid = add_range(ranges, e.data_offset, e.data_bytes, begin, map.file_size);
            }
        }
        if (!valid || !validate_sizes(e, elements)) return fail(err, "invalid tensor entry: " + name);
        if (!map.tensors.emplace(name, std::move(e)).second) return fail(err, "duplicate tensor: " + name);
        return true;
    };

    if (entries.is_object()) {
        map.tensors.reserve(entries.obj.size());
        for (const auto& [name, value] : entries.obj) {
            if (!map.is_vbin && name == "__metadata__") continue;
            if (!read_entry(name, value)) return false;
        }
    } else if (map.is_vbin && entries.is_array()) {
        map.tensors.reserve(entries.arr.size());
        for (const auto& value : entries.arr) {
            const auto* name = value.find("name");
            if (!name || !read_entry(name->as_string(), value)) {
                if (err.empty()) err = "tensor entry missing name";
                return false;
            }
        }
    } else {
        return fail(err, "invalid tensor directory");
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i - 1].second > ranges[i].first) return fail(err, "overlapping tensor data");
    }
    return !map.tensors.empty() || fail(err, "missing tensor entries");
}

bool open_mapping(const std::filesystem::path& path, MappedWeights& map, std::string& err) {
    constexpr U64 max_size = std::numeric_limits<size_t>::max() - VBIN_PAGE_ALIGN + 1;
    map.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (map.fd < 0) return fail(err, "cannot open " + path.string() + ": " + std::strerror(errno));
    struct stat status {};
    if (::fstat(map.fd, &status) != 0) return fail(err, "cannot stat " + path.string() + ": " + std::strerror(errno));
    if (!S_ISREG(status.st_mode) || status.st_size < (map.is_vbin ? 16 : 8) ||
        static_cast<U64>(status.st_size) > max_size) {
        return fail(err, "invalid weight file size: " + path.string());
    }
    map.file_size = static_cast<size_t>(status.st_size);
    map.mapped_size = static_cast<size_t>(page_align(map.file_size));
    if (map.is_vbin && map.file_size != map.mapped_size) return fail(err, "VBIN size must be 16 KiB aligned");

    const long system_page = ::sysconf(_SC_PAGESIZE);
    const bool needs_padding = !map.is_vbin && system_page > 0 &&
                               map.mapped_size - map.file_size > static_cast<size_t>(system_page) -
                                   map.file_size % static_cast<size_t>(system_page);
    if (needs_padding) {
        // Reserve the entire range, including inaccessible file-tail pages, as zero-filled memory.
        void* area = ::mmap(nullptr, map.mapped_size, PROT_READ, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (area != MAP_FAILED) {
            void* file = ::mmap(area, map.file_size, PROT_READ, MAP_PRIVATE | MAP_FIXED, map.fd, 0);
            if (file != MAP_FAILED) {
                map.base_ptr = area;
                return true;
            }
            int error = errno;
            ::munmap(area, map.mapped_size);
            return fail(err, "cannot map " + path.string() + ": " + std::strerror(error));
        }
    } else {
        void* area = ::mmap(nullptr, map.mapped_size, PROT_READ, MAP_PRIVATE, map.fd, 0);
        if (area != MAP_FAILED) {
            map.base_ptr = area;
            return true;
        }
    }
    return fail(err, "cannot map " + path.string() + ": " + std::strerror(errno));
}

bool load_mapping(const std::string& path, MappedWeights& map, std::string& err) {
    const std::filesystem::path source(path);
    std::error_code status;
    const bool raw = std::filesystem::is_directory(source, status);
    map.is_vbin = !raw;

    if (!open_mapping(raw ? source / "model.safetensors" : source, map, err)) return false;
    const auto* bytes = static_cast<const unsigned char*>(map.base_ptr);
    if (!raw && std::memcmp(bytes, VBIN_MAGIC, sizeof(VBIN_MAGIC)) != 0) return fail(err, "invalid VBIN magic");
    const U64 prelude = raw ? 8 : 16;
    const U64 size = le_u64(bytes + (raw ? 0 : 8));
    // Safetensors caps its header at 100 MB. Apply the same bound to VBIN.
    if (!size || size > 100'000'000 || !in_range(prelude, size, map.file_size)) {
        return fail(err, "invalid weight header length");
    }
    JsonValue header;
    if (!json_parse(std::string(reinterpret_cast<const char*>(bytes + prelude), size), header, err)) return false;
    if (!header.is_object()) return fail(err, "weight header must be a JSON object");
    const U64 header_end = prelude + size;
    if (raw) {
        JsonValue config;
        map.quant_profile = "bf16";
        return json_parse_file((source / "config.json").string(), config, err) &&
               parse_model_config(&config, map.config, err) &&
               parse_tensors(map, header, header_end, err);
    }
    const auto* profile = header.find("quant_profile");
    const auto* tensors = header.find("tensors");
    if (!profile || !profile->is_string() || profile->sval.empty() || !tensors) {
        return fail(err, "VBIN header requires quant_profile and tensors");
    }
    map.quant_profile = profile->sval;
    const auto* model = header.find("model_config");
    return parse_model_config(model, map.config, err) &&
           parse_ngram_configs(header.find("ngram_configs"), map.config, err) &&
           parse_tensors(map, *tensors, page_align(header_end), err);
}

} // namespace

bool MappedWeights::load(const std::string& path, std::string& err) {
    err.clear();
    MappedWeights loaded;
    if (!load_mapping(path, loaded, err)) {
        err = path + ": " + err;
        return false;
    }
    std::swap(base_ptr, loaded.base_ptr);
    std::swap(file_size, loaded.file_size);
    std::swap(mapped_size, loaded.mapped_size);
    std::swap(fd, loaded.fd);
    std::swap(is_vbin, loaded.is_vbin);
    config = std::move(loaded.config);
    quant_profile = std::move(loaded.quant_profile);
    tensors = std::move(loaded.tensors);
    return true;
}

void MappedWeights::unload() {
    if (base_ptr) ::munmap(base_ptr, mapped_size);
    if (fd >= 0) ::close(fd);
    base_ptr = nullptr;
    fd = -1;
    file_size = 0;
    mapped_size = 0;
    is_vbin = false;
    quant_profile.clear();
    tensors.clear();
    config = ModelConfig{};
}

const TensorEntry* MappedWeights::find(const std::string& name) const {
    auto entry = tensors.find(name);
    return entry == tensors.end() ? nullptr : &entry->second;
}

} // namespace voltron
