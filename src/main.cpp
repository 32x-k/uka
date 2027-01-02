#include "uka/sampling_options.hpp"
#include "uka/engine.hpp"
#include "uka/native_mtp.hpp"
#include "uka/hot_profile.hpp"
#include "uka/server.hpp"
#include "uka/qwen_chat.hpp"
#include "uka/tree_evict_lut.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <unistd.h>

#ifdef UKA_NATIVE_PROCESS
extern "C" void uka_native_perf_reset();
extern "C" void uka_native_perf_dump(int generated_tokens);
#endif

namespace {

bool read_text_file(const std::filesystem::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

bool template_directory_uses_native_xml_tools(const std::filesystem::path& dir) {
    std::string text;
    if (read_text_file(dir / "chat_template.jinja", text) &&
        uka::chat_template_uses_native_xml_tools(text)) {
        return true;
    }
    if (!read_text_file(dir / "tokenizer_config.json", text)) return false;
    uka::JsonVal config;
    if (uka::parse_json_document(text, config)) {
        const uka::JsonVal* chat_template = config.get("chat_template");
        if (chat_template && chat_template->type == uka::JsonVal::String) {
            return uka::chat_template_uses_native_xml_tools(chat_template->sval);
        }
        return false;
    }
    return uka::chat_template_uses_native_xml_tools(text);
}

uka::ToolCallPromptFormat resolve_tool_call_prompt_format(const std::string& model_dir,
                                                          const std::string& exl3_dir,
                                                          const std::string* embedded_chat_template) {
    if (const char* override_format = std::getenv("UKA_TOOL_CALL_FORMAT")) {
        const std::string_view value(override_format);
        if (value == "xml" || value == "native" || value == "native-xml") {
            return uka::ToolCallPromptFormat::NativeXml;
        }
        if (value == "json" || value == "legacy" || value == "legacy-json") {
            return uka::ToolCallPromptFormat::LegacyJson;
        }
    }

    std::vector<std::filesystem::path> candidates;
    if (!exl3_dir.empty()) candidates.emplace_back(exl3_dir);
    const std::filesystem::path model_path(model_dir);
    std::error_code ec;
    if (std::filesystem::is_directory(model_path, ec)) {
        candidates.push_back(model_path);
    } else if (model_path.has_parent_path()) {
        candidates.push_back(model_path.parent_path());
    }
    for (const auto& candidate : candidates) {
        if (template_directory_uses_native_xml_tools(candidate)) return uka::ToolCallPromptFormat::NativeXml;
    }
    if (embedded_chat_template && uka::chat_template_uses_native_xml_tools(*embedded_chat_template)) {
        return uka::ToolCallPromptFormat::NativeXml;
    }
    return uka::ToolCallPromptFormat::LegacyJson;
}

}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option != "--pclq-cache" && option != "--pclq-bf16" && option != "--pclq-fixed")
            continue;
#ifdef UKA_NATIVE_PROCESS
        std::string_view backend = "native";
#else
        std::string_view backend = "hip";
#endif
        for (int j = 1; j + 1 < argc; ++j)
            if (std::string_view(argv[j]) == "--backend") backend = argv[j + 1];
        const char* worker = "uka-glimmer-run";
        if (backend == "native") worker = "uka-glimmer-run-native";
        else if (backend == "aql") worker = "uka-glimmer-run-aql";
        else if (backend != "hip") {
            std::fprintf(stderr, "[uka] expected --backend hip|native|aql for Glimmer\n");
            return 2;
        }
        // Replace the process before either runtime opens the GPU.
        const auto runner = std::filesystem::canonical("/proc/self/exe").parent_path() / worker;
        execv(runner.c_str(), argv);
        std::fprintf(stderr, "[uka] cannot launch %s: %s\n", runner.c_str(), std::strerror(errno));
        return 1;
    }
#ifndef UKA_NATIVE_PROCESS
    // Split the process before any GPU runtime initialization. libamdhip64 may
    // be dynamically linked into this launcher, but exec replaces it with a
    // HIP-free image before a ROCm context or KFD VM is created.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--backend" &&
            std::string_view(argv[i + 1]) == "native") {
            const std::filesystem::path native_path =
                std::filesystem::path(argv[0]).parent_path() / "uka-native";
            execv(native_path.c_str(), argv);
            std::fprintf(stderr, "[uka] failed to execute %s: %s\n",
                         native_path.c_str(), std::strerror(errno));
            return 1;
        }
    }
#endif
    const char* model_env = std::getenv("UKA_MODEL_DIR");
    const char* home_env = std::getenv("HOME");
    std::string model_dir = model_env && model_env[0]
        ? model_env
        : (home_env && home_env[0]
               ? std::string(home_env) + "/models/UD-Q4_K_XL"
               : "models/UD-Q4_K_XL");
    std::string exl3_dir;
    bool hot_explicit = false;
    std::string prompt = "日本の神話における稲荷神について簡潔に説明してください。";
    std::string prompt_file;
    std::string controls;
    int max_tokens = 64;
    int max_seq = 4096;
    int hot_experts = 165;
    int bench_prefill = 0;
    std::string mtp_path;
    bool mtp_embedded_auto = false;
    int mtp_drafts = 3;
    std::string dflash2_dir;
    int dflash2_drafts = 7;
    const char* suffix_env = std::getenv("UKA_SUFFIX_DRAFT");
    bool suffix_draft = suffix_env && std::string_view(suffix_env) == "1";
    bool dflash2_cjk64k = true;
    bool dflash2_vocab_explicit = false;
    bool calibrate_tree_evict = false;
    int tree_nodes = 0; // >0: DForkTree speculative decoding with N total nodes
    std::string native_head_path;
    std::string ple_path;
    std::string twx_path;
    bool max_seq_explicit = false;
    std::string mmproj_path;
    std::string image_path;
    bool kv_int8 = false;
    bool hot_uniform = false;
    std::string hot_profile_path;
    bool no_save_profile = false;
    bool reset_profile = false;
    std::string save_profile_path;   // --save-profile PATH (explicit sink)
    std::string expert_trace_path;
    bool ban_zh = false;
    bool ban_zh_hard = false;
    bool ban_zh_jis2013 = false;
    uka::SamplingParams sampling{};
    std::string serve_addr;
    std::string token_ids_out;
    std::string tf_eval_path;
    std::string tf_mode;
    int tf_width = 8;
    std::string dfly2_dir;
    std::string dfly2_load_dir;
    const char* max_batch_env = std::getenv("UKA_HTTP_MAX_BATCH");
    int max_batch_size = max_batch_env ? std::atoi(max_batch_env) : 1;
    uka::TranslateConfig translate_cfg = uka::translate_config_from_env();
    std::string backend;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--native-head-gguf") {
            if (++i >= argc || !*argv[i] || std::string_view(argv[i]).starts_with("--")) {
                std::fprintf(stderr, "--native-head-gguf requires a GGUF path\n");
                return 1;
            }
            native_head_path = argv[i];
        }
        else if (a == "--ple") {
            if (++i >= argc || !*argv[i]) { std::fprintf(stderr, "--ple requires a PLE Q8_0 GGUF file\n"); return 1; }
            ple_path = argv[i];
        }
        else if (a == "--twx") {
            if (++i >= argc || !*argv[i]) { std::fprintf(stderr, "--twx requires a TWX1 file\n"); return 1; }
            twx_path = argv[i];
        }
        else if (a == "--exl3") {
            if (++i >= argc || !*argv[i]) { std::fprintf(stderr, "--exl3 requires a checkpoint directory\n"); return 1; }
            exl3_dir = argv[i];
        }
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "--reasoning-effort" || a == "--enable-thinking" || a == "--preserve-thinking") && i + 1 < argc) {
            std::string key = a.substr(2), value = argv[++i];
            std::replace(key.begin(), key.end(), '-', '_');
            if (key != "reasoning_effort" && value != "true" && value != "false") {
                std::fprintf(stderr, "%s expects true or false\n", a.c_str());
                return 2;
            }
            controls+=",\""+key+"\":"+(key=="reasoning_effort" ? "\""+uka::json_escape(value)+"\"" : value);
        }
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) { max_seq = std::atoi(argv[++i]); max_seq_explicit = true; }
        else if (a == "--hot-experts" && i + 1 < argc) { hot_experts = std::atoi(argv[++i]); hot_explicit = true; }
        else if (a == "--hot-uniform") hot_uniform = true;
        else if (a == "--hot-profile" && i + 1 < argc) hot_profile_path = argv[++i];
        else if (a == "--no-save-profile") no_save_profile = true;
        else if (a == "--save-profile" && i + 1 < argc) save_profile_path = argv[++i];
        else if (a == "--reset-profile") reset_profile = true;
        else if (a == "--expert-trace" && i + 1 < argc) expert_trace_path = argv[++i];
        else if (a == "--calibrate-tree-evict") calibrate_tree_evict = true;
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill = std::atoi(argv[++i]);
        else if (a == "--mtp") {
            // Bare --mtp uses the target GGUF's embedded NextN tail.  A following
            // non-option path preserves the original standalone-drafter form.
            if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--")) mtp_path = argv[++i];
            else mtp_embedded_auto = true;
        }
        else if ((a == "--mtp-drafts" || a == "--spec-draft") && i + 1 < argc) mtp_drafts = std::atoi(argv[++i]);
        else if (a == "--suffix-draft") suffix_draft = true;
        else if (a == "--dflash2" && i + 1 < argc) dflash2_dir = argv[++i];
        else if (a == "--dflash2-drafts" && i + 1 < argc) dflash2_drafts = std::atoi(argv[++i]);
        else if (a == "--dflash2-vocab" && i + 1 < argc) {
            std::string v = argv[++i];
            dflash2_cjk64k = (v != "full");
            dflash2_vocab_explicit = true;
        }
        else if (a == "--photon-max-tree-nodes" && i + 1 < argc) setenv("UKA_PHOTON_MAX_TREE_NODES", argv[++i], 1);
        else if (a == "--photon-gate-min-score" && i + 1 < argc) setenv("UKA_PHOTON_GATE_MIN_SCORE", argv[++i], 1);
        else if (a == "--photon-ret-tokens" && i + 1 < argc) setenv("UKA_PHOTON_RET_TOKENS", argv[++i], 1);
        else if (a == "--tree-spec") {
            // Optional node count: --tree-spec 8|12|16 (default UKA_TREE_NODES or 8)
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') tree_nodes = std::atoi(argv[++i]);
            else tree_nodes = -1;
        }
        else if (a == "--tree-nodes" && i + 1 < argc) tree_nodes = std::atoi(argv[++i]);
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--kv-int8") kv_int8 = true;
        else if (a == "--kv-offload-8060s") setenv("UKA_KV_OFFLOAD_8060S", "1", 1);
        else if (a == "--ban-zh") ban_zh = true;
        else if (a == "--ban-zh-hard") { ban_zh = true; ban_zh_hard = true; }
        else if (a == "--ban-zh-jis2013") { ban_zh = true; ban_zh_jis2013 = true; }
        else if (uka::sampling::option(a)) {
            if (i + 1 >= argc || !uka::sampling::set_option(sampling, a, argv[++i])) {
                std::fprintf(stderr, "invalid sampling option\n");
                return 2;
            }
        }
        else if (a == "--draft-temp" && i + 1 < argc) sampling.draft_temperature = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--serve" && i + 1 < argc) serve_addr = argv[++i];
        else if (a == "--max-batch-size" && i + 1 < argc) max_batch_size = std::atoi(argv[++i]);
        else if (a == "--translate-url" && i + 1 < argc) translate_cfg.url = argv[++i];
        else if (a == "--translate-model" && i + 1 < argc) translate_cfg.model = argv[++i];
        else if (a == "--translate-endpoint" && i + 1 < argc) translate_cfg.endpoint = argv[++i];
        else if (a == "--translate-think") translate_cfg.translate_think = true;
        else if (a == "--translate-timeout-ms" && i + 1 < argc) translate_cfg.timeout_ms = std::atoi(argv[++i]);
        else if (a == "--token-ids-out" && i + 1 < argc) token_ids_out = argv[++i];
        else if (a == "--tf-eval" && i + 1 < argc) tf_eval_path = argv[++i];
        else if (a == "--tf-mode" && i + 1 < argc) tf_mode = argv[++i];
        else if (a == "--tf-width" && i + 1 < argc) tf_width = std::atoi(argv[++i]);
        else if (a == "--export-dfly2" && i + 1 < argc) dfly2_dir = argv[++i];
        else if (a == "--dfly2" && i + 1 < argc) dfly2_load_dir = argv[++i];
    }

#ifdef UKA_NATIVE_PROCESS
    if (!backend.empty() && backend != "native") {
        std::fprintf(stderr, "--backend %s is unavailable in the native executable\n", backend.c_str());
        return 1;
    }
    setenv("UKA_GGUF_PF_ORDERED", "1", 0);
#else
    if (!backend.empty() && backend != "hip" && backend != "native") {
        std::fprintf(stderr, "--backend must be 'hip' or 'native'\n");
        return 1;
    }
#endif
    if (!controls.empty() && !serve_addr.empty()) {
        std::fprintf(stderr, "Set reasoning controls on individual chat requests when using --serve.\n");
        return 2;
    }
    if (!prompt_file.empty()) {
        std::ifstream in(prompt_file, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "--prompt-file open failed: %s\n", prompt_file.c_str());
            return 1;
        }
        prompt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    if (max_batch_size < 1 || max_batch_size > 4) {
        std::fprintf(stderr, "--max-batch-size / UKA_HTTP_MAX_BATCH must be in the range 1..4\n");
        return 1;
    }
    if (!sampling.valid()) {
        std::fprintf(stderr, "invalid sampling parameters\n");
        return 2;
    }
    // A server may still receive greedy requests. A sampled CLI run has
    // no need to reserve memory for a draft model or initialize its graphs.
    if (serve_addr.empty() && !sampling.legacy_greedy()) {
        mtp_path.clear();
        mtp_embedded_auto = false;
        dflash2_dir.clear();
        dfly2_load_dir.clear();
        suffix_draft = false;
        tree_nodes = 0;
    }
    if (calibrate_tree_evict) {
        if (bench_prefill == 0) bench_prefill = 8192;
        if (tree_nodes == 0) tree_nodes = 8;
    }
    if (!exl3_dir.empty()) {
        if (!hot_explicit) hot_experts = 400;
        if (!mtp_path.empty() || mtp_embedded_auto) {
            std::fprintf(stderr, "EXL3 does not support --mtp\n");
            return 1;
        }
    }
    if (!hot_profile_path.empty() &&
        setenv("UKA_HOT_PROFILE", hot_profile_path.c_str(), 1) != 0) {
        std::perror("setting --hot-profile");
        return 1;
    }
    if (reset_profile) {
        // Only the learned-counts sink may be deleted — never the placement
        // input (frozen fixture or a UKA_HOT_PROFILE target).
        const char* pp = std::getenv("UKA_HOT_PROFILE");
        const std::string learned = !save_profile_path.empty()
            ? save_profile_path : uka::kLearnedProfilePath;
        const std::string target = uka::reset_profile_target(
            learned, (pp && pp[0]) ? pp : nullptr,
            std::filesystem::current_path().string());
        if (target.empty()) {
            std::fprintf(stderr,
                         "[uka] --reset-profile refused: %s is the active "
                         "placement profile\n", learned.c_str());
            return 1;
        }
        if (std::filesystem::remove(target))
            std::fprintf(stderr, "[uka] Reset learned hot-expert profile %s\n",
                         target.c_str());
        else
            std::fprintf(stderr, "[uka] Learned hot-expert profile %s absent\n",
                         target.c_str());
    }

    // qwen4exp small-expert variants (notably 40-layer/256-expert Qwen4-35B-A3B)
    // are sized for all-expert R9700 residency. Probe only GGUF metadata here;
    // explicit --hot-experts always wins and the 125B defaults are unchanged.
    const bool mix_model = std::filesystem::path(model_dir).extension() == ".mix";
    if (mix_model && !max_seq_explicit) max_seq = 4096;
    if (mix_model && mtp_embedded_auto) {
        std::fprintf(stderr, "MIX1 has no embedded NextN tail; pass --mtp <nextn.gguf>\n");
        return 1;
    }
    if (!mix_model && !hot_explicit && exl3_dir.empty()) {
        uka::GgufModel probe;
        std::string probe_err;
        if (probe.open(model_dir, probe_err)) {
            const auto& pcfg = probe.config();
            if (pcfg.expert_count <= 256 && hot_experts < static_cast<int>(pcfg.expert_count)) {
                hot_experts = static_cast<int>(pcfg.expert_count);
                std::fprintf(stderr, "[uka] Auto all-expert residency: hot_experts/layer=%u\n", pcfg.expert_count);
            }
        }
    }

    uint64_t mtp_weight_bytes = 0;
    // Reject incompatible standalone drafts before initializing the target GPU.
    // The drafter repeats the audit on the mapping it actually uploads.
    if (!mtp_path.empty()) {
        uka::GgufModel draft;
        std::string error;
        if (!draft.open(mtp_path, error)) {
            std::fprintf(stderr, "MTP probe failed: %s\n", error.c_str());
            return 1;
        }
        if (mix_model) mtp_weight_bytes = uka::mix_mtp_weight_bytes(draft);
        if (!uka::has_nextn_projection(draft)) {
            uka::GgufModel target;
            if (mix_model || !exl3_dir.empty() || !target.open(model_dir, error) ||
                !target.find("token_embd.weight") ||
                target.find("token_embd.weight")->type != uka::TensorType::Q8_0 ||
                !uka::audit_standalone_mtp(draft, target.config(), error)) {
                std::fprintf(stderr, "Standalone MTP: %s\n",
                             error.empty() ? "requires Q8_0 target embeddings" : error.c_str());
                return 1;
            }
        }
    }

    uka::UkaEngine engine;
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!engine.load(model_dir, max_seq, hot_experts, err, kv_int8, hot_uniform, exl3_dir, native_head_path, ple_path, twx_path, mtp_weight_bytes)) {
        std::fprintf(stderr, "[uka] Load failed: %s\n", err.c_str());
        return 1;
    }
    // Learned counts default to the mutable sink; --save-profile PATH
    // redirects them (the only way saving may touch a placement input —
    // it is explicit by construction). --bench-prefill suppresses saving
    // unless a sink was explicitly named; --no-save-profile always wins;
    // --hot-uniform's in-engine save_profile_=false is preserved.
    if (!save_profile_path.empty())
        engine.set_save_profile_path(save_profile_path);
    if (bench_prefill > 0 || no_save_profile)
        engine.set_save_profile(!save_profile_path.empty() && !no_save_profile);
    if (!expert_trace_path.empty()) {
        if (!engine.open_expert_trace(expert_trace_path, err)) {
            std::fprintf(stderr, "[uka] Expert trace failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (ban_zh) {
        if (!engine.configure_zh_filter(ban_zh_hard, ban_zh_jis2013, err)) {
            std::fprintf(stderr, "[uka] Chinese filter failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (!dflash2_dir.empty()) {
        const bool tree_requested = tree_nodes != 0 || std::getenv("UKA_TREE_SPEC") ||
            (std::getenv("UKA_TREE_EVICT") && uka::tree_evict_requested());
        if (!dflash2_vocab_explicit && tree_requested) dflash2_cjk64k = false;
        if (!engine.load_dflash2(dflash2_dir, dflash2_drafts, err, dflash2_cjk64k)) {
            std::fprintf(stderr, "[uka] DFlash2 load failed: %s\n", err.c_str());
            return 1;
        }
        if (tree_nodes != 0) {
            if (tree_nodes < 0) {
                const char* tn = std::getenv("UKA_TREE_NODES");
                tree_nodes = tn ? std::atoi(tn) : 8;
            }
            if (!engine.set_tree_spec(tree_nodes, err)) {
                std::fprintf(stderr, "[uka] Tree spec failed: %s\n", err.c_str());
                return 1;
            }
        }
    } else if (!mtp_path.empty() || mtp_embedded_auto) {
        if (mtp_embedded_auto) mtp_path = model_dir;
        if (!engine.load_mtp(mtp_path, mtp_drafts, err)) {
            std::fprintf(stderr, "[uka] MTP load failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (!dfly2_dir.empty() && !engine.enable_dfly2_export(dfly2_dir, err)) {
        std::fprintf(stderr, "[uka] DFly2 export setup failed: %s\n", err.c_str());
        return 1;
    }
    if (!dfly2_load_dir.empty() && !engine.load_dfly2(dfly2_load_dir, err)) {
        std::fprintf(stderr, "[uka] DFly2 drafter load failed: %s\n", err.c_str());
        return 1;
    }
    if (suffix_draft && !engine.enable_suffix_draft(err)) {
        std::fprintf(stderr, "[uka] Suffix draft setup failed: %s\n", err.c_str());
        return 1;
    }
    if (!mmproj_path.empty()) {
        if (!engine.load_vision(mmproj_path, err)) {
            std::fprintf(stderr, "[uka] Vision mmproj load failed: %s\n", err.c_str());
            return 1;
        }
    }
    if (!engine.warm_prefill_scratch(err)) {
        std::fprintf(stderr, "[uka] Prefill scratch alloc failed: %s\n", err.c_str());
        return 1;
    }
    if (!serve_addr.empty()) {
        std::string identity_err;
        if (!engine.prepare_prefix_cache_identity(identity_err)) {
            std::fprintf(stderr, "[uka] Prefix checkpoint identity unavailable: %s\n", identity_err.c_str());
        }
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    std::fprintf(stderr, "[uka] Loaded in %.2f s\n", load_s);
    const bool lt_on = std::getenv("UKA_LOAD_TIMING") != nullptr;
    if (lt_on) {
        std::fprintf(stderr, "[loadt] engine_load     %9.3f s\n", load_s);
        std::fflush(stderr);
    }
    if (!engine.set_sampling(sampling)) return 2;

    if (!serve_addr.empty()) {
        engine.init_prefix_disk();
        uka::ServerConfig scfg{};
        const size_t colon = serve_addr.rfind(':');
        if (colon != std::string::npos) {
            scfg.host = serve_addr.substr(0, colon);
            scfg.port = std::atoi(serve_addr.c_str() + colon + 1);
        } else {
            scfg.port = std::atoi(serve_addr.c_str());
        }
        scfg.default_sampling = sampling;
        scfg.default_max_tokens = std::max(max_tokens, 512);
        scfg.max_batch_size = max_batch_size;
        scfg.tool_call_format = resolve_tool_call_prompt_format(model_dir, exl3_dir, engine.model_chat_template());
        scfg.model_id = uka::reasoning::qwen(engine.config().block_count, engine.config().expert_count).id;
        scfg.translate = translate_cfg;
        return uka::run_http_server(engine, scfg);
    }

    // Format with Qwen chat template (with optional --image multimodal injection!)
    std::vector<int32_t> prompt_ids;
    std::vector<uka::VisionInjection> vis_injs;
    if (bench_prefill > 0 && image_path.empty()) {
        if (!controls.empty()) { std::fprintf(stderr,"reasoning options require chat mode\n"); return 2; }
        auto head = engine.tokenizer().encode("<|im_start|>user\n");
        auto body = engine.tokenizer().encode(prompt + " ");
        auto tail = engine.tokenizer().encode("<|im_end|>\n<|im_start|>assistant\n");
        prompt_ids.reserve(bench_prefill);
        prompt_ids.insert(prompt_ids.end(), head.begin(), head.end());
        const size_t target_body = (static_cast<size_t>(bench_prefill) > head.size() + tail.size())
            ? (static_cast<size_t>(bench_prefill) - head.size() - tail.size()) : 0;
        while (prompt_ids.size() < head.size() + target_body) {
            for (int32_t id : body) {
                if (prompt_ids.size() >= head.size() + target_body) break;
                prompt_ids.push_back(id);
            }
        }
        prompt_ids.insert(prompt_ids.end(), tail.begin(), tail.end());
    } else {
        uka::JsonVal root;
        const std::string content = image_path.empty() ? "\""+uka::json_escape(prompt)+"\"" :
            "[{\"type\":\"image_url\",\"image_url\":\"local\"},{\"type\":\"text\",\"text\":\""+uka::json_escape(prompt)+"\"}]";
        const auto& caps = uka::reasoning::qwen(engine.config().block_count, engine.config().expert_count);
        uka::qwen_chat::Parts parts;
        uka::reasoning::Settings settings;
        if (!uka::parse_json_document("{\"messages\":[{\"role\":\"user\",\"content\":"+content+"}]"+controls+"}",root) ||
            !uka::qwen_chat::prepare(caps,root,parts,settings,err)) {
            std::fprintf(stderr,"Invalid chat request: %s\n",err.c_str());
            return 2;
        }
        for (const auto& part : parts) {
            if (!part.image_url) {
                auto ids = engine.tokenizer().encode(part.text,part.recognize_thinking_tags,!part.ordinary);
                prompt_ids.insert(prompt_ids.end(),ids.begin(),ids.end());
                continue;
            }
            if (!engine.has_vision()) {
                std::fprintf(stderr, "[uka] --image requires --mmproj <path>\n");
                return 1;
            }
            uka::VisionInjection inj{};
            if (!engine.vision().encode_image_file(image_path, inj.embeds, inj.n_tokens, engine.runtime().primary_stream(), err)) {
                std::fprintf(stderr, "[uka] Image encode failed: %s\n", err.c_str());
                return 1;
            }
            prompt_ids.push_back(uka::VisionEncoder::kVisionStartId);
            inj.start_pos = static_cast<int>(prompt_ids.size());
            prompt_ids.insert(prompt_ids.end(), inj.n_tokens, uka::VisionEncoder::kImagePadId);
            prompt_ids.push_back(uka::VisionEncoder::kVisionEndId);
            vis_injs.push_back(std::move(inj));
        }
    }
    std::fprintf(stderr, "[uka] Prompt tokens: %zu\n", prompt_ids.size());

    if (!tf_eval_path.empty()) {
        std::ifstream tf_in(tf_eval_path);
        std::vector<int32_t> forced;
        int32_t id;
        while (tf_in >> id) forced.push_back(id);
        if (forced.size() < 3) { std::fprintf(stderr, "[uka] --tf-eval needs at least 3 token ids\n"); return 1; }
        uka::UkaEngine::TeacherForcedMetrics tm;
        if (!engine.teacher_forced_metrics(prompt_ids, forced, tf_mode == "tree", tf_width, 64, tm, err)) {
            std::fprintf(stderr, "[uka] TF eval error: %s\n", err.c_str());
            return 1;
        }
        std::printf("TF_EVAL mode=%s width=%d rows=%d top1=%d/%d (%.4f%%) max_abs=%.9g mean_abs=%.9g\n",
                    tf_mode == "tree" ? "tree" : "linear", tf_width, tm.rows, tm.top1_agree, tm.rows,
                    tm.rows ? 100.0 * tm.top1_agree / tm.rows : 0.0, tm.max_abs, tm.mean_abs);
        return 0;
    }

    if (calibrate_tree_evict) {
        if (!engine.calibrate_tree_evict(prompt_ids, err)) {
            std::fprintf(stderr, "[uka] Tree calibration error: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    // Report completed chunks without introducing any extra GPU waits.
    if (engine.kv_offloaded() && prompt_ids.size() >= 16384) {
        engine.set_prefill_progress_callback([next = 16384](int done, int total) mutable {
            if (done < next && done != total) return;
            std::fprintf(stderr, "[uka] Prefill progress: %d/%d tokens\n", done, total);
            next = done + 16384;
        });
    }

    // Batched Prefill
    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (!engine.prefill_tokens(prompt_ids, next_tok, err, vis_injs.empty() ? nullptr : &vis_injs)) {
        std::fprintf(stderr, "[uka] Prefill error: %s\n", err.c_str());
        return 1;
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_s = std::chrono::duration<double>(t_pf1 - t_pf0).count();
    if (lt_on) {
        std::fprintf(stderr, "[loadt] first_token     %9.3f s\n",
                     std::chrono::duration<double>(t_pf1 - t_load0).count());
        std::fflush(stderr);
    }

    FILE* token_ids_file = nullptr;
    bool token_ids_ok = true;
    if (!token_ids_out.empty()) {
        token_ids_file = std::fopen(token_ids_out.c_str(), "w");
        if (!token_ids_file) {
            std::fprintf(stderr, "[uka] Token ID output open failed: %s\n", token_ids_out.c_str());
            return 1;
        }
    }
    const auto record_token_id = [&](int32_t tok) {
        if (token_ids_file && std::fprintf(token_ids_file, "%d\n", tok) < 0)
            token_ids_ok = false;
    };

    // Decode (standard or MTP Speculative Decoding!)
#ifdef UKA_NATIVE_PROCESS
    uka_native_perf_reset();
#endif
    auto t_dec0 = std::chrono::steady_clock::now();
    int generated = 0;
    int total_drafts = 0, total_accepted = 0, spec_steps = 0;
    const bool evict_stats = engine.tree_evict_enabled();
    const auto evict_nodes = uka::tree_evict_nodes(engine.tree_evict_policy());
    std::array<int, uka::kTreeEvict35BNodes.back() + 1> evict_rounds{};
    if (engine.has_speculator()) {
        while (generated < max_tokens) {
            if (next_tok == engine.tokenizer().eos_id()) break;
            std::string piece = engine.tokenizer().decode(next_tok);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            record_token_id(next_tok);
            ++generated;
            if (generated >= max_tokens) break;

            std::vector<int32_t> batch_out;
            int nd = 0, na = 0;
            if (!engine.speculative_step(next_tok, batch_out, nd, na, err)) {
                std::fprintf(stderr, "\n[uka] Speculative decode error: %s\n", err.c_str());
                return 1;
            }
            total_drafts += nd;
            total_accepted += na;
            ++spec_steps;
            const int selected_nodes = engine.tree_last_nodes();
            if (evict_stats && selected_nodes > 0 && size_t(selected_nodes) < evict_rounds.size()) {
                ++evict_rounds[selected_nodes];
            }

            // Emit all accepted draft tokens (batch_out[0 .. size-2]); last token becomes next_tok!
            bool hit_eos = false;
            for (size_t j = 0; j + 1 < batch_out.size() && generated < max_tokens; ++j) {
                if (batch_out[j] == engine.tokenizer().eos_id()) { hit_eos = true; break; }
                std::string p2 = engine.tokenizer().decode(batch_out[j]);
                std::fwrite(p2.data(), 1, p2.size(), stdout);
                std::fflush(stdout);
                record_token_id(batch_out[j]);
                ++generated;
            }
            if (hit_eos) break;
            next_tok = batch_out.back();
        }
    } else {
        for (int step = 0; step < max_tokens; ++step) {
            if (next_tok == engine.tokenizer().eos_id()) break;
            std::string piece = engine.tokenizer().decode(next_tok);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            record_token_id(next_tok);
            ++generated;

            if (step + 1 < max_tokens) {
                int32_t cur = next_tok;
                if (!engine.forward_token(cur, next_tok, err)) {
                    std::fprintf(stderr, "\n[uka] Decode error: %s\n", err.c_str());
                    return 1;
                }
            }
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
#ifdef UKA_NATIVE_PROCESS
    uka_native_perf_dump(generated);
#endif
    if (const std::string hcp = engine.hcp_summary(); !hcp.empty())
        std::fprintf(stderr, "[uka-hcp] %s\n", hcp.c_str());

    if (token_ids_file && std::fclose(token_ids_file) != 0) token_ids_ok = false;
    if (!token_ids_ok) {
        std::fprintf(stderr, "[uka] Token ID output write failed: %s\n", token_ids_out.c_str());
        return 1;
    }

    std::printf("\n\n=== Uka Stats ===\n");
    std::printf("Prefill: %zu tok in %.3f s (%.2f tok/s)\n",
                prompt_ids.size(), pf_s, prompt_ids.size() / std::max(1e-6, pf_s));
    std::printf("Decode : %d tok in %.3f s (%.2f tok/s)\n",
                generated, dec_s, generated / std::max(1e-6, dec_s));
    if (evict_stats) {
        std::printf("EVICT rounds:");
        const char* separator = " ";
        for (int n : evict_nodes) {
            std::printf("%sN=%d %d", separator, n, evict_rounds[n]);
            separator = ", ";
        }
        std::printf("\n");
    }
    if (spec_steps > 0) {
        const char* tag = engine.has_dflash2() ? "DFlash2" : "MTP    ";
        if (suffix_draft && engine.has_dflash2()) tag = "Suffix/DFlash2";
        else if (suffix_draft && mtp_path.empty()) tag = "Suffix";
        if (engine.tree_spec_enabled()) tag = "DForkTree";
        std::printf("%s: %d steps, accepted %d/%d drafts (%.1f%%), avg %.2f tok/step\n",
                    tag, spec_steps, total_accepted, total_drafts,
                    100.0 * total_accepted / std::max(1, total_drafts),
                    double(total_accepted + spec_steps) / spec_steps);
        if (const auto* pol = engine.mtp_policy()) {
            const auto& st = pol->stats();
            std::printf("MTP policy: %lld plain + %lld spec rounds (gate p>=%.2f), spec accepted %lld/%lld (%.1f%%), "
                        "spec avg %.2f tok/round\n",
                        static_cast<long long>(st.plain_rounds), static_cast<long long>(st.spec_rounds),
                        pol->threshold(), static_cast<long long>(st.accepted),
                        static_cast<long long>(st.drafts), 100.0 * st.accepted / std::max<int64_t>(1, st.drafts),
                        double(st.accepted + st.spec_rounds) / std::max<int64_t>(1, st.spec_rounds));
        }
        if (engine.tree_spec_enabled())
            std::printf("DForkTree off-spine: %d/%d accepted draft tokens reached via non-first-child forks (%.1f%%)\n",
                        engine.tree_offspine_accepted(), total_accepted,
                        100.0 * engine.tree_offspine_accepted() / std::max(1, total_accepted));
    }
    return 0;
}
