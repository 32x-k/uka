#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Minimal strict JSON reader used by the Muse Glimmer packed SafeTensors
// header/index validation path.
//
// It is fail-closed by construction: duplicate object keys, trailing content,
// excessive nesting, non-finite numbers, leading zeros, and raw control
// characters in strings are rejected instead of being silently normalised the
// way a permissive parser would. Only the subset needed by the canonical
// Muse Glimmer metadata is implemented, but that subset is complete (all RFC
// 8259 escapes, including surrogate pairs).
namespace uka::glimmer {

struct JsonValue {
    enum class Type : uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };

    // The recursive members need JsonValue to be complete, so every special
    // member is declared here and defined in glimmer_json.cpp. Keeping them out
    // of line is what makes `std::vector<...JsonValue...>` a legal member.
    JsonValue();
    JsonValue(const JsonValue& other);
    JsonValue(JsonValue&& other) noexcept;
    JsonValue& operator=(const JsonValue& other);
    JsonValue& operator=(JsonValue&& other) noexcept;
    ~JsonValue();

    Type type = Type::kNull;
    bool boolean = false;
    bool is_integer = false;
    int64_t integer = 0;
    double number = 0.0;
    std::string string;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    bool is_null() const { return type == Type::kNull; }
    bool is_bool() const { return type == Type::kBool; }
    bool is_number() const { return type == Type::kNumber; }
    bool is_string() const { return type == Type::kString; }
    bool is_array() const { return type == Type::kArray; }
    bool is_object() const { return type == Type::kObject; }

    // Object member lookup. Returns nullptr when absent or when *this is not an
    // object. Keys are unique by construction, so the first hit is the only hit.
    const JsonValue* find(std::string_view key) const;
};

struct JsonLimits {
    size_t max_depth = 64;
    size_t max_values = 8u << 20;
    size_t max_string_bytes = 1u << 20;
};

// Parses exactly one JSON value spanning `text`. On failure returns false and
// fills `error`; `out` is left unspecified.
bool parse_json(std::string_view text, JsonValue& out, std::string& error,
                const JsonLimits& limits = JsonLimits{});

} // namespace uka::glimmer
