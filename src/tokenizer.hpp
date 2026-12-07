#pragma once

#include "json_min.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace voltron {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // valid JSON string for OpenAI tool_calls[].function.arguments
};

struct ParsedAssistantResponse {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

class Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path, std::string& err);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id) const;
    std::string token_raw_bytes(int32_t id) const;
    bool is_special_token(int32_t id) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }

    // Exact LFM3 / Voltron ChatML + <tools> + <think> template renderer matching chat_template.jinja
    std::string apply_chat_template(
        const JsonValue& messages,
        const JsonValue* tools,
        bool add_generation_prompt,
        bool enable_thinking,
        bool preserve_thinking = false) const;

    // Exact response splitter separating <think>...</think> and <tool_call><function=...>...</tool_call>
    static ParsedAssistantResponse parse_assistant_output(
        const std::string& raw_text,
        bool started_inside_think = false);

private:
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_bytes_;
    std::vector<bool> is_special_;

    // Added tokens matched verbatim before regex+BPE (longest first)
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };
    std::vector<AddedToken> added_tokens_;

    // BPE merge ranks: key = ((uint64_t)id_a << 32) | (uint32_t)id_b -> rank
    std::unordered_map<uint64_t, uint32_t> merge_ranks_;
    std::unordered_map<uint64_t, int32_t> merge_result_;

    // GPT-2 ByteLevel byte <-> UTF-8 char mappings
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t bos_id_ = 124894;
    int32_t eos_id_ = 124900;
    int32_t pad_id_ = 124893;
    int32_t im_start_id_ = 124899;
    int32_t im_end_id_ = 124900;
    int32_t think_start_id_ = 124901;
    int32_t think_end_id_ = 124902;

    void init_byte_level_tables();
    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<int32_t>& out) const;
};

} // namespace voltron
