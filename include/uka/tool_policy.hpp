#pragma once
#include "uka/server_json.hpp"
#include <set>

namespace uka {
// Request controls apply only to the next generation, never to past calls.
struct ToolPolicy {
    JsonVal selected;
    bool required = false;
    bool disabled = false;
    bool parallel = true;
    std::string forced;

    const JsonVal* tools() const { return selected.arr.empty() ? nullptr : &selected; }

    static const JsonVal& function(const JsonVal& item) {
        auto fn = item.get("function");
        return fn ? *fn : item;
    }

    static bool empty_arguments(const JsonVal* args) {
        return !args || args->type == JsonVal::Null ||
               (args->type == JsonVal::String && args->sval.find_first_not_of(" \t\n\r") == std::string::npos);
    }

    bool accepts(const std::string& name, size_t previous) const {
        if (disabled || (!parallel && previous)) return false;
        if (!forced.empty()) return name == forced;
        // Preserve markup parsing on legacy requests without any declarations.
        return !tools() || std::ranges::any_of(selected.arr, [&](const auto& t) {
            return function(t).get("name")->sval == name;
        });
    }

    std::string instruction() const {
        std::string text;
        if (required) text = forced.empty() ? "You must call a provided function."
            : "You must call the function \"" + json_escape(forced) + "\".";
        if (!parallel && tools()) text += (text.empty() ? "" : " ") + std::string("Call at most one function.");
        return text;
    }

    bool parse(const JsonVal& root, std::string& error, bool ordered_args = false) {
        *this = {};
        error.clear();
        selected.type = JsonVal::Array;
        auto fail = [&](const char* why) { error = why; return false; };
        for (auto key : {"tool_choice", "tools", "parallel_tool_calls"})
            if (std::count(root.obj_keys.begin(), root.obj_keys.end(), key) > 1)
                return fail("duplicate tool control");
        if (auto p = root.get_non_null("parallel_tool_calls")) {
            if (p->type != JsonVal::Bool) return fail("parallel_tool_calls must be boolean");
            parallel = p->bval;
        }
        if (auto c = root.get_non_null("tool_choice")) {
            if (c->type == JsonVal::String) {
                disabled = c->sval == "none";
                required = c->sval == "required";
                if (!disabled && !required && c->sval != "auto") return fail("invalid tool_choice");
            } else {
                auto type = c->get("type"), fn = c->get("function");
                auto name = fn ? fn->get("name") : nullptr;
                if (!type || type->sval != "function" || !name || name->sval.empty())
                    return fail("tool_choice requires a function.name");
                forced = name->sval;
                required = true;
            }
        }
        if (disabled && parallel && root.get_non_null("parallel_tool_calls"))
            return fail("parallel_tool_calls=true conflicts with tool_choice=none");
        std::set<std::string> names;
        if (auto list = root.get("tools"); list && list->type != JsonVal::Null) {
            if (list->type != JsonVal::Array) return fail("tools must be an array");
            for (const auto& t : list->arr) {
                const auto& fn = function(t);
                auto type = t.get("type"), name = fn.get("name"), params = fn.get("parameters");
                auto desc = fn.get("description"), strict = fn.get_non_null("strict");
                if ((type && type->sval != "function") || !name ||
                    name->sval.find_first_not_of(" \t\n\r") == std::string::npos || !names.insert(name->sval).second)
                    return fail("expected a unique function name for each tool");
                if ((params && params->type != JsonVal::Object) ||
                    (desc && desc->type != JsonVal::String) || (strict && strict->type != JsonVal::Bool))
                    return fail("invalid function parameters, description or strict flag");
                if (!disabled && (forced.empty() || name->sval == forced)) selected.arr.push_back(t);
            }
        }
        if (required && !tools()) return fail("tool_choice requires a declared matching function");
        if (auto messages = root.get("messages")) {
            for (const auto& msg : messages->arr) {
                auto calls = msg.get("tool_calls");
                if (!calls || calls->type == JsonVal::Null) continue;
                if (calls->type != JsonVal::Array || !msg.get("role") || msg.get("role")->sval != "assistant")
                    return fail("tool_calls must be an assistant array");
                for (const auto& call : calls->arr) {
                    const auto& fn = function(call);
                    auto name = fn.get("name"), args = fn.get("arguments");
                    auto type = call.get("type");
                    if ((type && type->sval != "function") || !name || name->sval.empty())
                        return fail("expected a named function call");
                    if (empty_arguments(args)) continue;
                    JsonVal parsed;
                    if (args->type == JsonVal::String) {
                        if (!parse_json_document(args->sval, parsed)) return fail("invalid tool arguments JSON");
                        args = &parsed;
                    }
                    if (ordered_args && args->type == JsonVal::Array &&
                        std::ranges::all_of(args->arr, [](const auto& arg) { return arg.type == JsonVal::Object; }))
                        continue;
                    if (args->type != JsonVal::Object) return fail("tool arguments must be a JSON object");
                }
            }
        }
        return true;
    }
};
} // namespace uka
