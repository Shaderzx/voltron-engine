#include "json_min.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <string_view>

namespace voltron {
namespace {

bool digit(char c) {
    return c >= '0' && c <= '9';
}

int hex_digit(char c) {
    if (digit(c)) return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

class Parser {
public:
    Parser(std::string_view input, std::string& error)
        : begin_(input.data()), pos_(begin_), end_(begin_ + input.size()), error_(error) {}

    bool parse(JsonValue& out) {
        JsonValue value;
        if (!parse_value(value, 0)) return false;
        skip_space();
        if (pos_ != end_) return fail("trailing data");
        out = std::move(value);
        return true;
    }

private:
    const char* begin_;
    const char* pos_;
    const char* end_;
    std::string& error_;

    bool fail(const char* message) {
        error_ = "JSON byte " + std::to_string(pos_ - begin_) + ": " + message;
        return false;
    }

    char peek() const { return pos_ == end_ ? '\0' : *pos_; }

    void skip_space() {
        while (pos_ != end_) {
            char c = *pos_;
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
            ++pos_;
        }
    }

    bool consume(char c) {
        if (pos_ == end_ || *pos_ != c) return false;
        ++pos_;
        return true;
    }

    bool literal(std::string_view text) {
        if (!std::string_view(pos_, end_ - pos_).starts_with(text)) return fail("invalid literal");
        pos_ += text.size();
        return true;
    }

    bool parse_value(JsonValue& out, unsigned depth) {
        if (depth > 512) return fail("nesting limit exceeded");
        skip_space();
        switch (peek()) {
            case '"':
                out.type = JsonValue::Type::String;
                return parse_string(out.sval);
            case '[': return parse_array(out, depth);
            case '{': return parse_object(out, depth);
            case 'n': return literal("null");
            case 't':
                out = JsonValue::make_bool(true);
                return literal("true");
            case 'f':
                out = JsonValue::make_bool(false);
                return literal("false");
            default:
                if (peek() == '-' || digit(peek())) return parse_number(out);
                return fail("expected value");
        }
    }

    bool parse_array(JsonValue& out, unsigned depth) {
        ++pos_;
        out.type = JsonValue::Type::Array;
        skip_space();
        if (consume(']')) return true;
        do {
            out.arr.emplace_back();
            if (!parse_value(out.arr.back(), depth + 1)) return false;
            skip_space();
            if (consume(']')) return true;
        } while (consume(','));
        return fail("expected ',' or ']'");
    }

    bool parse_object(JsonValue& out, unsigned depth) {
        ++pos_;
        out.type = JsonValue::Type::Object;
        skip_space();
        if (consume('}')) return true;
        do {
            auto& [key, value] = out.obj.emplace_back();
            skip_space();
            if (!parse_string(key)) return false;
            skip_space();
            if (!consume(':')) return fail("expected ':'");
            if (!parse_value(value, depth + 1)) return false;
            skip_space();
            if (consume('}')) return true;
        } while (consume(','));
        return fail("expected ',' or '}'");
    }

    bool parse_number(JsonValue& out) {
        const char* start = pos_;
        consume('-');
        if (!digit(peek())) return fail("expected digit");
        if (!consume('0')) {
            do {
                ++pos_;
            } while (digit(peek()));
        }
        bool real = consume('.');
        if (real) {
            if (!digit(peek())) return fail("expected fractional digit");
            while (digit(peek())) ++pos_;
        }
        if (consume('e') || consume('E')) {
            real = true;
            if (!consume('+')) consume('-');
            if (!digit(peek())) return fail("expected exponent digit");
            while (digit(peek())) ++pos_;
        }
        if (!real) {
            int64_t value;
            if (std::from_chars(start, pos_, value).ec == std::errc{}) {
                out = JsonValue::make_int(value);
                return true;
            }
        }
        double value;
        if (std::from_chars(start, pos_, value).ec != std::errc{}) return fail("number is out of range");
        out = JsonValue::make_double(value);
        return true;
    }

    bool read_hex(uint32_t& codepoint) {
        codepoint = 0;
        for (int i = 0; i < 4; ++i) {
            int unit = hex_digit(peek());
            if (unit < 0) return fail("invalid Unicode escape");
            ++pos_;
            codepoint = (codepoint << 4) | static_cast<uint32_t>(unit);
        }
        return true;
    }

    bool unicode_escape(std::string& out) {
        uint32_t cp;
        if (!read_hex(cp)) return false;
        if (cp >= 0xd800 && cp <= 0xdbff) {
            if (!consume('\\') || !consume('u')) return fail("missing low surrogate");
            uint32_t low;
            if (!read_hex(low)) return false;
            if (low < 0xdc00 || low > 0xdfff) return fail("invalid low surrogate");
            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
        } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            return fail("unpaired low surrogate");
        }
        append_utf8(out, cp);
        return true;
    }

    bool skip_utf8(unsigned char lead) {
        int length = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        if (lead < 0xc2 || lead > 0xf4 || end_ - pos_ < length) return fail("invalid UTF-8");
        auto second = static_cast<unsigned char>(pos_[1]);
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) {
            return fail("invalid UTF-8");
        }
        for (int i = 1; i < length; ++i) {
            if ((static_cast<unsigned char>(pos_[i]) & 0xc0) != 0x80) return fail("invalid UTF-8");
        }
        pos_ += length;
        return true;
    }

    bool parse_string(std::string& out) {
        if (!consume('"')) return fail("expected string");
        const char* start = pos_;
        while (pos_ != end_) {
            auto c = static_cast<unsigned char>(*pos_);
            if (c == '"') {
                out.append(start, pos_ - start);
                ++pos_;
                return true;
            }
            if (c == '\\') {
                out.append(start, pos_ - start);
                ++pos_;
                if (pos_ == end_) return fail("unterminated escape");
                switch (*pos_++) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (!unicode_escape(out)) return false;
                        break;
                    default: return fail("invalid escape");
                }
                start = pos_;
            } else if (c < 0x20) {
                return fail("unescaped control character");
            } else if (c < 0x80) {
                ++pos_;
            } else if (!skip_utf8(c)) {
                return false;
            }
        }
        return fail("unterminated string");
    }
};

void append_escaped(std::string& out, std::string_view s) {
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 15]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
}

void append_string(std::string& out, std::string_view s) {
    out.push_back('"');
    append_escaped(out, s);
    out.push_back('"');
}

void append_json(std::string& out, const JsonValue& value) {
    using Type = JsonValue::Type;
    switch (value.type) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += value.bval ? "true" : "false"; break;
        case Type::Int: {
            char buf[32];
            auto result = std::to_chars(buf, buf + sizeof(buf), value.ival);
            out.append(buf, result.ptr);
            break;
        }
        case Type::Double: {
            if (!std::isfinite(value.dval)) {
                out += "null";
                break;
            }
            char buf[64];
            auto result = std::to_chars(buf, buf + sizeof(buf), value.dval, std::chars_format::general);
            std::string_view repr(buf, result.ptr - buf);
            out += repr;
            if (repr.find_first_of(".eE") == std::string_view::npos) out += ".0";
            break;
        }
        case Type::String: append_string(out, value.sval); break;
        case Type::Array: {
            out.push_back('[');
            bool first = true;
            for (const auto& item : value.arr) {
                if (!first) out.push_back(',');
                first = false;
                append_json(out, item);
            }
            out.push_back(']');
            break;
        }
        case Type::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& [key, item] : value.obj) {
                if (!first) out.push_back(',');
                first = false;
                append_string(out, key);
                out.push_back(':');
                append_json(out, item);
            }
            out.push_back('}');
            break;
        }
    }
}

} // namespace

const JsonValue* JsonValue::find(const std::string& key) const {
    for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
        if (it->first == key) return &it->second;
    }
    return nullptr;
}

JsonValue* JsonValue::find_mut(const std::string& key) {
    for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
        if (it->first == key) return &it->second;
    }
    return nullptr;
}

void JsonValue::set(const std::string& key, JsonValue value) {
    if (!is_object()) *this = make_object();
    if (auto* existing = find_mut(key)) *existing = std::move(value);
    else obj.emplace_back(key, std::move(value));
}

std::string JsonValue::dump() const {
    std::string result;
    append_json(result, *this);
    return result;
}

bool json_parse(const std::string& src, JsonValue& out, std::string& err) {
    err.clear();
    return Parser(src, err).parse(out);
}

bool json_parse_file(const std::string& path, JsonValue& out, std::string& err) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "Cannot open " + path;
        return false;
    }
    auto size = file.tellg();
    if (size < 0 || size > std::numeric_limits<std::streamsize>::max()) {
        err = "Cannot measure " + path;
        return false;
    }
    std::string data(static_cast<size_t>(size), '\0');
    if (!file.seekg(0) || !file.read(data.data(), static_cast<std::streamsize>(data.size()))) {
        err = "Cannot read " + path;
        return false;
    }
    if (!json_parse(data, out, err)) {
        err = path + ": " + err;
        return false;
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    append_escaped(out, s);
    return out;
}

} // namespace voltron
