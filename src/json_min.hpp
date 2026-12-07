#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace voltron {

struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    double as_double(double def = 0.0) const {
        if (type == Type::Double) return dval;
        if (type == Type::Int) return static_cast<double>(ival);
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return ival;
        if (type == Type::Double) return static_cast<int64_t>(dval);
        return def;
    }
    bool as_bool(bool def = false) const { return type == Type::Bool ? bval : def; }
    const std::string& as_string() const { return sval; }

    const JsonValue* find(const std::string& key) const;
    JsonValue* find_mut(const std::string& key);
    bool has(const std::string& key) const { return find(key) != nullptr; }

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) { JsonValue v; v.type = Type::Bool; v.bval = b; return v; }
    static JsonValue make_int(int64_t i) { JsonValue v; v.type = Type::Int; v.ival = i; return v; }
    static JsonValue make_double(double d) { JsonValue v; v.type = Type::Double; v.dval = d; return v; }
    static JsonValue make_string(std::string s) { JsonValue v; v.type = Type::String; v.sval = std::move(s); return v; }
    static JsonValue make_array() { JsonValue v; v.type = Type::Array; return v; }
    static JsonValue make_object() { JsonValue v; v.type = Type::Object; return v; }

    void set(const std::string& key, JsonValue val);
    void push(JsonValue val) { arr.push_back(std::move(val)); }

    std::string dump() const;
};

bool json_parse(const std::string& src, JsonValue& out, std::string& err);
bool json_parse_file(const std::string& path, JsonValue& out, std::string& err);
std::string json_escape(const std::string& s);

} // namespace voltron
