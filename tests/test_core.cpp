#include "json_min.hpp"
#include "tokenizer.hpp"
#include "vbin_format.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;
using namespace voltron;

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

const JsonValue& item(const JsonValue& value, const std::string& field) {
    auto* entry = value.find(field);
    if (!entry) throw std::runtime_error("missing field: " + field);
    return *entry;
}

JsonValue parse(const std::string& text) {
    JsonValue out;
    std::string error;
    if (!json_parse(text, out, error)) throw std::runtime_error(error);
    return out;
}

JsonValue read(const fs::path& path) {
    JsonValue out;
    std::string error;
    if (!json_parse_file(path.string(), out, error)) throw std::runtime_error(error);
    return out;
}

void test_json(const fs::path& tokenizer_path) {
    auto doc = parse(R"({"i":9223372036854775807,"j":-9223372036854775808,"d":1.0,
        "exponent":5.2e-6,"text":"\u4F60好\uD83D\uDE80\u0000\n\"\\\/","arr":[true,false,null]})");
    require(item(doc, "i").is_int() && item(doc, "i").ival == INT64_MAX, "positive boundary");
    require(item(doc, "j").is_int() && item(doc, "j").ival == INT64_MIN, "negative boundary");
    require(item(doc, "d").type == JsonValue::Type::Double, "floating point type");
    require(item(doc, "text").sval == std::string("你好🚀\0\n\"\\/", 15), "UTF-8 and Unicode escapes");
    require(item(doc, "arr").arr[1].is_bool() && !item(doc, "arr").arr[1].bval, "false literal");
    require(item(doc, "arr").arr[2].is_null(), "null literal");
    doc.set("exponent", JsonValue::make_double(-0.0));
    doc.set("new", JsonValue::make_int(42));
    require(parse(doc.dump()).dump() == doc.dump(), "JSON round trip");
    require(doc.dump().find("-0.0") != std::string::npos, "negative zero");
    require(parse("9223372036854775808").type == JsonValue::Type::Double, "large JSON number");

    constexpr const char* invalid[] = {
        "", "[1,]", "01", "1e+", "1.", "[true false]", "{\"a\":}", "null x", "1e309",
        "\"\\uD83D!\"", "\"\\uDF00\"", "\"\\uD83D\\u0123\"", "\"a\nb\"", "\"\xed\xa0\x80\"",
        "\"\xf0\x80\x80\x80\"", "\"\xc3\"", "\"\\uZZZZ\"", "\"\\z\"",
    };
    for (auto text : invalid) {
        JsonValue old = JsonValue::make_int(7);
        std::string error;
        require(!json_parse(text, old, error) && !error.empty() && old.ival == 7, "accepted invalid JSON");
    }
    if (fs::exists(tokenizer_path)) {
        const auto start = std::chrono::steady_clock::now();
        auto tokenizer = read(tokenizer_path);
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
        require(!item(item(tokenizer, "model"), "merges").arr.empty(), "parsed tokenizer model");
        std::cout << "JSON unit cases passed. Tokenizer JSON parsed in " << elapsed.count() << " ms\n";
    } else {
        std::cout << "JSON unit cases passed.\n";
    }
}

std::vector<int32_t> ids_for(const JsonValue& values) {
    std::vector<int32_t> ids;
    for (const auto& value : values.arr) ids.push_back(static_cast<int32_t>(value.ival));
    return ids;
}

void compare_decode(const Tokenizer& tokenizer, const JsonValue& row, const std::vector<int32_t>& ids,
                    const std::string& context) {
    const auto decoded = tokenizer.decode(ids);
    require(decoded == item(row, "decoded").sval, context + ": decoded output differs");
    if (const auto* expected = row.find("decoded_skip")) {
        require(tokenizer.decode(ids, true) == expected->sval, context + ": skip-special output differs");
    }
}

void compare_tokenizer(const Tokenizer& tokenizer, const JsonValue& reference) {
    const auto& cases = item(reference, "tok_ref").arr;
    size_t tokens = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& row = cases[i];
        const auto& text = item(row, "text").sval;
        auto expected = ids_for(item(row, "ids"));
        auto actual = tokenizer.encode(text);
        if (actual != expected) {
            const size_t diff = std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end()).first -
                                expected.begin();
            throw std::runtime_error("tokenization case " + std::to_string(i) + " differs at token " +
                std::to_string(diff) + " (expected " + (diff < expected.size() ? std::to_string(expected[diff]) : "EOF") +
                ", got " + (diff < actual.size() ? std::to_string(actual[diff]) : "EOF") + "): " + json_escape(text));
        }
        compare_decode(tokenizer, row, actual, "tokenization case " + std::to_string(i));
        tokens += actual.size();
    }
    std::cout << "Tokenizer parity passed for " << cases.size() << " strings (" << tokens << " token IDs)\n";
    if (const auto* rows = reference.find("decode_ref")) {
        for (size_t i = 0; i < rows->arr.size(); ++i) {
            const auto& row = rows->arr[i];
            compare_decode(tokenizer, row, ids_for(item(row, "ids")), "decode case " + std::to_string(i));
        }
        std::cout << "Decoder parity passed for " << rows->arr.size() << " arbitrary ID sequences\n";
    }
    if (const auto* rows = reference.find("chat_ref")) {
        for (size_t i = 0; i < rows->arr.size(); ++i) {
            const auto& row = rows->arr[i];
            auto actual = tokenizer.apply_chat_template(item(row, "messages"), row.find("tools"),
                item(row, "add_generation_prompt").bval, item(row, "enable_thinking").bval,
                item(row, "preserve_thinking").bval);
            const auto& expected = item(row, "expected").sval;
            require(actual == expected, "chat case " + std::to_string(i) + " differs\nexpected: " +
                    json_escape(expected) + "\nactual: " + json_escape(actual));
        }
        std::cout << "Chat template parity passed for " << rows->arr.size() << " conversations\n";
    }
}

void test_chat_and_response(const Tokenizer& tokenizer) {
    auto messages = parse(R"([{"role":"user","content":"Hello"}])");
    const std::string base = "<|startoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
    require(tokenizer.apply_chat_template(messages, nullptr, true, true) == base + "<think>", "thinking template");
    require(tokenizer.apply_chat_template(messages, nullptr, true, false) == base + "<think></think>",
            "no-thinking template");
    require(tokenizer.encode("", true) == std::vector<int32_t>{124894}, "BOS token");
    require(tokenizer.bos_id() == 124894 && tokenizer.pad_id() == 124893 && tokenizer.eos_id() == 124900 &&
            tokenizer.im_start_id() == 124899 && tokenizer.think_start_id() == 124901 &&
            tokenizer.think_end_id() == 124902, "special token IDs");
    require(tokenizer.decode(tokenizer.encode("<|im_start|>Hi<|im_end|>"), true) == "Hi", "skip special tokens");

    auto response = Tokenizer::parse_assistant_output(
        "<|im_start|>assistant\n<think>\nreason</think>\n"
        "Result\n<tool_call>\n<function=one>\n<parameter=n>\n-5\n</parameter>\n"
        "<parameter=f>\n0.25\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n"
        "<parameter=j>\n{\"x\":[null,\"λ\"]}\n</parameter>\n"
        "<parameter=s>\n text with </parameter> literal \n</parameter>\n"
        "</function>\n</tool_call>\n\n<tool_call><function=two>\n</function></tool_call><|im_end|>");
    require(response.reasoning_content == "reason" && response.content == "Result", "assistant response text");
    require(response.tool_calls.size() == 2 && response.tool_calls[0].name == "one" &&
            response.tool_calls[1].name == "two" && response.tool_calls[0].id != response.tool_calls[1].id,
            "parallel assistant calls");
    auto arguments = parse(response.tool_calls[0].arguments_json);
    require(item(arguments, "n").is_int() && item(arguments, "n").ival == -5, "int parameter");
    require(item(arguments, "f").type == JsonValue::Type::Double && item(arguments, "f").dval == 0.25,
            "double parameter");
    require(item(arguments, "b").is_bool() && item(arguments, "b").bval, "bool parameter");
    require(item(item(arguments, "j"), "x").arr[1].sval == "λ", "JSON parameter");
    require(item(arguments, "s").sval == " text with </parameter> literal ", "literal parameter whitespace");

    response = Tokenizer::parse_assistant_output("\npartial reasoning", true);
    require(response.reasoning_content == "partial reasoning" && response.content.empty(), "unfinished reasoning");
    response = Tokenizer::parse_assistant_output("reason</think> final<|im_end|>\n", true);
    require(response.reasoning_content == "reason" && response.content == "final", "prefilled thinking tag");
    std::cout << "Chat and assistant response unit cases passed\n";
}

const TensorEntry& tensor(const MappedWeights& map, const std::string& name) {
    auto* entry = map.find(name);
    if (!entry) throw std::runtime_error("missing tensor: " + name);
    return *entry;
}

const unsigned char* data(const MappedWeights& map, const TensorEntry& entry) {
    return static_cast<const unsigned char*>(map.base_ptr) + entry.data_offset;
}

int64_t read_i64(const MappedWeights& map, const TensorEntry& entry, size_t i) {
    require(entry.dtype == DType::I64 && i < entry.data_bytes / 8, "I64 buffer bounds");
    const unsigned char* bytes = data(map, entry) + i * 8;
    uint64_t bits = 0;
    for (unsigned j = 0; j < 8; ++j) bits |= static_cast<uint64_t>(bytes[j]) << (j * 8);
    return std::bit_cast<int64_t>(bits);
}

void compare_hash(const MappedWeights& map, const std::vector<int32_t>& ids, const JsonValue& expected,
                  size_t pos, const NgramLayerConfig& cfg) {
    const auto prefix = "ngram." + std::to_string(cfg.layer_index) + '.';
    const auto& multipliers = tensor(map, prefix + "layer_multipliers");
    const auto& sizes = tensor(map, prefix + "head_vocab_sizes");
    const auto& offsets = tensor(map, prefix + "head_offsets");
    size_t seg_start = 0;
    for (size_t i = 0; i < pos; ++i) {
        if (ids[i] == cfg.eos_token_id || ids[i] == cfg.pad_token_id) seg_start = i + 1;
    }
    uint64_t mixed = static_cast<uint64_t>(ids[pos]) * static_cast<uint64_t>(read_i64(map, multipliers, 0));
    size_t index = 0;
    for (int shift = 1; shift < cfg.ngram_size; ++shift) {
        int32_t id = pos - seg_start >= static_cast<size_t>(shift) ? ids[pos - shift] : cfg.eos_token_id;
        mixed ^= static_cast<uint64_t>(id) * static_cast<uint64_t>(read_i64(map, multipliers, shift));
        for (int head = 0; head < cfg.heads_per_ngram; ++head, ++index) {
            int64_t size = read_i64(map, sizes, index);
            require(size > 0 && index < expected.arr.size(), "invalid N-gram head");
            int64_t mod = std::bit_cast<int64_t>(mixed) % size;
            if (mod < 0) mod += size;
            require(mod + read_i64(map, offsets, index) == expected.arr[index].ival, "N-gram hash index mismatch");
        }
    }
    require(index == expected.arr.size(), "N-gram head count mismatch");
}

void test_weights(const fs::path& vbin, const fs::path& raw_dir, const JsonValue& reference) {
    MappedWeights map;
    std::string error;
    if (!map.load(vbin.string(), error)) throw std::runtime_error(error);
    require(map.is_vbin && map.quant_profile == "bf16", "expected BF16 VBIN");
    require(map.mapped_size == map.file_size && map.mapped_size % VBIN_PAGE_ALIGN == 0, "VBIN page alignment");
    require(reinterpret_cast<uintptr_t>(map.base_ptr) % VBIN_PAGE_ALIGN == 0, "VBIN address alignment");
    require(map.config.num_hidden_layers == 24 && map.config.num_full_attn_layers() == 6 &&
            map.config.num_sliding_attn_layers() == 5 && map.config.num_conv_layers() == 13,
            "24-layer tri-hybrid model config");
    require(map.config.ngram_configs.size() == 6, "6 N-gram configs");
    require(map.config.full_partial_rotary_factor == 0.5f && map.config.sliding_rope_theta == 10000.0f,
            "attention RoPE config");

    MappedWeights raw;
    if (!raw.load(raw_dir.string(), error)) throw std::runtime_error(error);
    require(!raw.is_vbin && raw.config.ngram_configs.empty() && raw.mapped_size % VBIN_PAGE_ALIGN == 0,
            "raw checkpoint mapping and backbone-only config");
    for (const auto& [name, source] : raw.tensors) {
        const auto& packed = tensor(map, name);
        require(source.dtype == packed.dtype && source.shape == packed.shape && source.data_bytes == packed.data_bytes,
                "packed backbone metadata differs: " + name);
        const auto sample = std::min<uint64_t>(64, packed.data_bytes);
        for (uint64_t offset : {uint64_t{0}, (packed.data_bytes - sample) / 2, packed.data_bytes - sample}) {
            require(std::memcmp(data(map, packed) + offset, data(raw, source) + offset, sample) == 0,
                    "packed backbone data differs: " + name);
        }
    }
    auto ids = ids_for(item(item(item(item(reference, "runs"), "with_ngram"), "math_nothink"), "prompt_ids"));
    require(!ids.empty(), "missing N-gram test input");
    const auto& hashes = item(reference, "ngram_hash_ref");
    for (const auto& cfg : map.config.ngram_configs) {
        const auto layer = std::to_string(cfg.layer_index);
        const auto& table = tensor(map, "ngram." + layer + ".table.weight");
        require(table.dtype == DType::BF16 && table.shape.size() == 2 && table.shape[1] == cfg.head_dim(),
                "invalid BF16 N-gram table");
        const auto& hash = item(hashes, layer);
        require(cfg.inject_layer == item(hash, "inject_layer").ival, "N-gram injection point");
        compare_hash(map, ids, item(hash, "first_pos_ids"), 0, cfg);
        compare_hash(map, ids, item(hash, "last_pos_ids"), ids.size() - 1, cfg);
    }

    auto* original = map.base_ptr;
    require(!map.load(vbin.string() + "/invalid", error) && !error.empty() && map.base_ptr == original,
            "failed reload must preserve the previous map");
    std::cout << "Mapped " << map.tensors.size() << " VBIN tensors and " << raw.tensors.size()
              << " raw backbone tensors. All 288 golden N-gram hash indices matched\n";
    map.unload();
    require(map.base_ptr == nullptr && map.fd == -1 && map.tensors.empty(), "weights unload");
}

void load_tokenizer(Tokenizer& tokenizer, const fs::path& path) {
    std::string error;
    if (!tokenizer.load(path.string(), error)) throw std::runtime_error(error);
}

} // namespace

int main(int argc, char** argv) {
    try {
        Tokenizer tokenizer;
        if (argc == 4 && std::string_view(argv[1]) == "--compare-tokenizer") {
            load_tokenizer(tokenizer, argv[2]);
            compare_tokenizer(tokenizer, read(argv[3]));
            return 0;
        }
        if (argc != 1 && argc != 3 && argc != 4) {
            std::cerr << "usage: test_core [TOKENIZER VBIN [GOLDEN_JSON]]\n"
                      << "       test_core --compare-tokenizer TOKENIZER FIXTURE_JSON\n";
            return 2;
        }
        const bool explicit_paths = (argc >= 3);
        const fs::path default_model = fs::path(std::getenv("HOME") ? std::getenv("HOME") : "") / ".cache/voltron-models";
        const fs::path tokenizer_path = argc >= 3 ? fs::path(argv[1]) : default_model / "voltron-1.2-mini/tokenizer.json";
        const fs::path vbin = argc >= 3 ? fs::path(argv[2]) : default_model / "voltron-1.2-mini-bf16.vbin";
        const fs::path golden = argc == 4 ? fs::path(argv[3]) : "benchmarks/golden_ref/golden_ref.json";
        test_json(tokenizer_path);
        if (explicit_paths || fs::exists(tokenizer_path)) {
            load_tokenizer(tokenizer, tokenizer_path);
            test_chat_and_response(tokenizer);
        } else {
            std::cout << "[skip] tokenizer fixture not found at " << tokenizer_path << "\n";
        }
        if (argc == 4 || (fs::exists(golden) && fs::exists(tokenizer_path))) {
            auto reference = read(golden);
            compare_tokenizer(tokenizer, reference);
            if (explicit_paths || fs::exists(vbin)) {
                test_weights(vbin, tokenizer_path.parent_path(), reference);
            } else {
                std::cout << "[skip] BF16 VBIN fixture not found at " << vbin << "\n";
            }
        } else {
            std::cout << "[skip] golden parity fixture not found at " << golden << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
