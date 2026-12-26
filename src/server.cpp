#include "uka/structured_output.hpp"
#include "uka/sampling_options.hpp"
#include "uka/server.hpp"
#include "uka/qwen_chat.hpp"
#include "uka/server_format.hpp"
#include "uka/server_json.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace uka {

namespace {

constexpr int kMaxConcurrentConnections = 32;
constexpr int kSocketReceiveTimeoutSec = 30;

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body.size());
    if (n > 0) send_all(fd, hdr, static_cast<size_t>(n));
    send_str(fd, body);
}

void send_rejection_and_close(int fd, int status, const char* status_text, const std::string& body) {
    send_http_json(fd, status, status_text, body);
    ::shutdown(fd, SHUT_WR);

    char discard[4096];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (std::chrono::steady_clock::now() < deadline) {
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 10);
        if (pr < 0) break;
        if (pr == 0) continue;
        if (::recv(fd, discard, sizeof(discard), 0) <= 0) break;
    }
    ::close(fd);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                // Parse Content-Length (case-insensitive)
                std::string hdrs = raw.substr(0, hdr_end);
                std::string low = hdrs;
                for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                size_t cl_pos = low.find("content-length:");
                if (cl_pos != std::string::npos) {
                    const char* p = hdrs.c_str() + cl_pos + 15;
                    while (*p == ' ' || *p == '\t') ++p;
                    content_len = static_cast<size_t>(std::strtoull(p, nullptr, 10));
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) {
            break;
        }
        if (raw.size() > 64ULL * 1024 * 1024) return false; // 64 MiB safety cap
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);
    req.body = raw.substr(hdr_end + 4, content_len);
    return true;
}

std::vector<uint8_t> decode_base64(const std::string& in) {
    static constexpr int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = kLut[c];
        if (d < 0) continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

size_t inline_image_base64_payload_pos(const std::string& url) {
    static constexpr char kPrefix[] = "data:image/";
    constexpr size_t prefix_len = sizeof(kPrefix) - 1;
    if (url.rfind(kPrefix, 0) != 0) return std::string::npos;
    const size_t marker = url.find(";base64,", prefix_len);
    if (marker == std::string::npos) return std::string::npos;
    return marker + 8;
}

volatile sig_atomic_t g_stop_server = 0;
volatile sig_atomic_t g_stop_signal = 0;

void handle_stop_signal(int signo) {
    g_stop_signal = signo;
    g_stop_server = 1;
}

struct InferenceJob {
    int fd = -1;
    uint64_t seq = 0;
    bool chat = true;
    JsonVal root;

    int max_tokens = 0;
    SamplingParams sp{};
    ToolPolicy policy;
    std::unique_ptr<structured::Grammar> grammar;
    bool grammar_failed = false;
    bool has_tools = false;
    bool stream = false;
    bool return_token_ids = false;
    bool stream_include_usage = false;
    std::vector<std::string> stops;
    std::string ckpt_key;

    std::vector<int32_t> prompt_ids;
    std::vector<VisionInjection> vis_injs;
    int prompt_tokens = 0;
    int fixed_prefix_tokens = 0;
    // Token positions right after each rendered `<|im_start|>assistant\n`
    // header (history and generation prompt), in increasing order.
    std::vector<int> branch_points;
    int32_t next_tok = 0;
    int cache_hit = 0;
    int cache_first_diff_pos = -1;
    std::string cache_miss_reason = "cold";
    double pf_ms = 0.0;
    std::chrono::steady_clock::time_point decode_start{};
    int generated = 0;
    int spec_steps = 0;
    int spec_drafts = 0;
    int spec_accepted = 0;
    std::vector<int32_t> generated_ids;
    std::string full_text;
    size_t streamed_bytes = 0;
    std::string finish_reason = "length";
    std::atomic<bool> client_alive{true};
    std::atomic<bool> stream_header_sent{false};
    std::atomic<bool> stream_data_started{false};
    std::atomic<bool> terminal{false};
    std::atomic<bool> canceled{false};
    std::atomic<bool> scheduler_accounted{false};
    int slot = -1;
    bool translation_active = false;
    std::unique_ptr<StreamingTranslator> output_translator;
    ChatMarkupParser output_parser;
    reasoning::Settings reasoning_settings;
    std::optional<qwen_chat::Qwen4Output> qwen4_output;
    std::string pending_content_utf8;
    std::string pending_reasoning_utf8;
    size_t streamed_tool_calls = 0;

    std::mutex write_mu;
    std::chrono::steady_clock::time_point last_stream_write{};
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

using JobPtr = std::shared_ptr<InferenceJob>;

void mark_done(const JobPtr& job) {
    {
        std::lock_guard<std::mutex> lock(job->mu);
        job->done = true;
    }
    job->cv.notify_all();
}

int sse_keepalive_interval_ms() {
    static const int interval = [] {
        const char* raw = std::getenv("UKA_SSE_KEEPALIVE_MS");
        if (!raw || !*raw) return 10000;
        char* end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value < 0 || value > 3600000) return 10000;
        return static_cast<int>(value);
    }();
    return interval;
}

int prefill_log_interval_ms() {
    static const int interval = [] {
        const char* raw = std::getenv("UKA_PREFILL_LOG_INTERVAL_MS");
        if (!raw || !*raw) raw = std::getenv("UKA_PREFILL_PROGRESS_INTERVAL_MS");
        if (!raw || !*raw) return 5000;
        char* end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value < 0 || value > 3600000) return 5000;
        return static_cast<int>(value);
    }();
    return interval;
}

bool socket_client_disconnected(int fd) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    const int pr = ::poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    if ((pfd.revents & POLLIN) != 0) {
        char byte;
        const ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
    }
    return false;
}

void mark_stream_disconnected(const JobPtr& job, bool terminal = false) {
    job->client_alive = false;
    job->canceled = true;
    if (terminal) job->terminal = true;
}

bool send_sse_header(const JobPtr& job) {
    if (!job->stream || job->stream_header_sent) return true;
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (job->stream_header_sent) return true;
    const char* sse_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    if (!send_all(job->fd, sse_hdr, std::strlen(sse_hdr))) {
        mark_stream_disconnected(job, true);
        return false;
    }
    job->stream_header_sent = true;
    job->last_stream_write = std::chrono::steady_clock::now();
    return true;
}

bool send_sse_payload(const JobPtr& job, const std::string& payload) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (!send_str(job->fd, payload)) {
        mark_stream_disconnected(job);
        return false;
    }
    job->stream_data_started = true;
    job->last_stream_write = std::chrono::steady_clock::now();
    return true;
}

void cancel_stream_job(const JobPtr& job) {
    mark_stream_disconnected(job, true);
}

void maybe_send_stream_keepalive(const JobPtr& job) {
    if (!job->stream || !job->stream_header_sent || job->stream_data_started || !job->client_alive) return;
    if (socket_client_disconnected(job->fd)) {
        cancel_stream_job(job);
        return;
    }
    const int interval_ms = sse_keepalive_interval_ms();
    if (interval_ms <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (!job->stream_header_sent || job->stream_data_started || !job->client_alive) return;
    if (now - job->last_stream_write < std::chrono::milliseconds(interval_ms)) return;
    static constexpr char keepalive[] = ": keepalive\n\n";
    if (!send_all(job->fd, keepalive, sizeof(keepalive) - 1)) {
        cancel_stream_job(job);
        return;
    }
    job->last_stream_write = std::chrono::steady_clock::now();
}

bool parse_options(InferenceJob& job, const ServerConfig& cfg, std::string_view body, std::string& err) {
    const JsonVal& root = job.root;
    job.max_tokens = cfg.default_max_tokens;
    if (const JsonVal* v = root.get("max_tokens"); v && v->type == JsonVal::Number && v->nval > 0) {
        job.max_tokens = static_cast<int>(v->nval);
    } else if (const JsonVal* v2 = root.get("max_completion_tokens"); v2 && v2->type == JsonVal::Number && v2->nval > 0) {
        job.max_tokens = static_cast<int>(v2->nval);
    }

    job.sp = cfg.default_sampling;
    if (!structured::parse(root, job.grammar, err, body)) return false;
    if (job.grammar) {
        job.sp.grammar = job.grammar.get();
        job.reasoning_settings.effort = "off";
    }
    job.has_tools = job.chat && job.policy.tools();
    if (!sampling::read_json(root, job.sp)) {
        err = "invalid sampling parameters";
        return false;
    }

    if (const JsonVal* v = root.get("stream"); v && v->type == JsonVal::Bool) {
        job.stream = v->bval;
    }
    if (const JsonVal* v = root.get("return_token_ids"); v && v->type == JsonVal::Bool) {
        job.return_token_ids = v->bval;
    }
    const JsonVal* stream_options = root.get("stream_options");
    const JsonVal* include_usage = stream_options ? stream_options->get("include_usage") : nullptr;
    job.stream_include_usage = include_usage && include_usage->type == JsonVal::Bool && include_usage->bval;

    if (const JsonVal* v = root.get("stop")) {
        if (v->type == JsonVal::String && !v->sval.empty()) job.stops.push_back(v->sval);
        else if (v->type == JsonVal::Array) {
            for (const auto& sv : v->arr) {
                if (sv.type == JsonVal::String && !sv.sval.empty()) job.stops.push_back(sv.sval);
            }
        }
    }
    if (const JsonVal* v = root.get("checkpoint_key"); v && v->type == JsonVal::String) {
        job.ckpt_key = v->sval;
    }
    if (job.max_tokens <= 0) {
        err = "max_tokens must be positive";
        return false;
    }
    return true;
}

enum class RuntimeCacheClearStatus { cleared, busy, timeout, failed };

struct RuntimeCacheClearReport {
    PrefixCacheRuntimeStats before;
    PrefixCacheRuntimeStats after;
    bool ok = true;
    std::string error;
};

class EngineScheduler {
public:
    EngineScheduler(UkaEngine& engine, const ServerConfig& cfg)
        : engine_(engine), cfg_(cfg), max_batch_(std::clamp(cfg.max_batch_size, 1, int(kPlainBatchSlots))) {}

    ~EngineScheduler() {
        stop();
    }

    void start() {
        worker_ = std::thread([this] { run(); });
    }

    void request_stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        cache_clear_cv_.notify_all();
        cancel_tracked_jobs();
        cv_.notify_all();
    }

    void stop() {
        request_stop();
        if (worker_.joinable()) worker_.join();
    }

    bool stop_for(std::chrono::milliseconds timeout) {
        request_stop();
        bool finished = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            finished = worker_done_cv_.wait_for(lock, timeout, [&] { return worker_done_; });
        }
        if (finished && worker_.joinable()) worker_.join();
        return finished;
    }

    void submit(const JobPtr& job) {
        job->scheduler_accounted.store(true);
        jobs_in_system_.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(tracked_mu_);
            tracked_jobs_.insert(job);
        }
        bool reject = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) reject = true;
            else pending_.push_back(job);
        }
        if (reject) {
            discard_job(job);
            return;
        }
        cv_.notify_one();
    }

    RuntimeCacheClearStatus clear_runtime_cache(RuntimeCacheClearReport& report) {
        std::unique_lock<std::mutex> lock(mu_);
        if (stopped_) return RuntimeCacheClearStatus::failed;
        if (jobs_in_system_.load() != 0 || cache_clear_active_) return RuntimeCacheClearStatus::busy;
        cache_clear_active_ = true;
        cache_clear_done_ = false;
        cv_.notify_one();
        const bool finished = cache_clear_cv_.wait_for(lock, std::chrono::seconds(30), [&] {
            return stopped_ || cache_clear_done_;
        });
        if (stopped_) return RuntimeCacheClearStatus::failed;
        if (!finished) return RuntimeCacheClearStatus::timeout;
        report = cache_clear_report_;
        return report.ok ? RuntimeCacheClearStatus::cleared : RuntimeCacheClearStatus::failed;
    }

private:
    UkaEngine& engine_;
    std::unique_ptr<ToolCallLogitGuard> tool_guard_;
    const ServerConfig& cfg_;
    int max_batch_ = 1;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable worker_done_cv_;
    std::deque<JobPtr> pending_;
    bool stopped_ = false;
    bool worker_done_ = false;
    std::mutex tracked_mu_;
    std::unordered_set<JobPtr> tracked_jobs_;
    std::atomic<int> jobs_in_system_{0};
    bool cache_clear_active_ = false;
    bool cache_clear_done_ = false;
    RuntimeCacheClearReport cache_clear_report_{};
    std::condition_variable cache_clear_cv_;
    JobPtr single_;
    std::array<JobPtr, kPlainBatchSlots> batch_{};
    bool batch_mode_ = false;
    bool batch_disabled_ = false;

    bool batch_capable() const {
        return max_batch_ > 1 && !batch_disabled_ && engine_.plain_batch_capable();
    }

    static bool greedy_compatible(const InferenceJob& job) {
        return job.sp.plain_argmax();
    }

    bool batch_compatible(const InferenceJob& job) const {
        return !job.has_tools && batch_capable() && greedy_compatible(job);
    }

    JobPtr pop_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        if (cache_clear_active_ || pending_.empty()) return nullptr;
        JobPtr job = pending_.front();
        pending_.pop_front();
        return job;
    }

    bool have_batchable_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& job : pending_) {
            if (batch_compatible(*job)) return true;
        }
        return false;
    }

    JobPtr pop_batchable_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        if (cache_clear_active_) return nullptr;
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (batch_compatible(**it)) {
                JobPtr job = *it;
                pending_.erase(it);
                return job;
            }
        }
        return nullptr;
    }

    int active_batch_count() const {
        int count = 0;
        for (const auto& job : batch_) count += job ? 1 : 0;
        return count;
    }

    int free_batch_slot() const {
        for (int i = 0; i < max_batch_; ++i) {
            if (!batch_[size_t(i)]) return i;
        }
        return -1;
    }

    bool client_disconnected(const InferenceJob& job) const {
        return socket_client_disconnected(job.fd);
    }

    void cancel_job(const JobPtr& job) {
        cancel_stream_job(job);
    }

    void release_job(const JobPtr& job) {
        {
            std::lock_guard<std::mutex> lock(tracked_mu_);
            tracked_jobs_.erase(job);
        }
        if (job->scheduler_accounted.exchange(false)) jobs_in_system_.fetch_sub(1);
    }

    void discard_job(const JobPtr& job) {
        cancel_stream_job(job);
        mark_done(job);
        release_job(job);
    }

    void cancel_tracked_jobs() {
        std::vector<JobPtr> jobs;
        {
            std::lock_guard<std::mutex> lock(tracked_mu_);
            jobs.reserve(tracked_jobs_.size());
            for (const auto& job : tracked_jobs_) jobs.push_back(job);
        }
        for (const auto& job : jobs) cancel_stream_job(job);
    }

    bool cache_clear_requested() {
        std::lock_guard<std::mutex> lock(mu_);
        return cache_clear_active_;
    }

    void service_cache_clear() {
        RuntimeCacheClearReport report;
        report.before = engine_.cache_runtime_stats();
        report.ok = engine_.clear_runtime_cache(report.error);
        report.after = engine_.cache_runtime_stats();
        {
            std::lock_guard<std::mutex> lock(mu_);
            cache_clear_report_ = report;
            cache_clear_active_ = false;
            cache_clear_done_ = true;
        }
        cache_clear_cv_.notify_all();
    }

    static bool prefix_checkpoint_feature_enabled() {
        static const bool enabled = []() {
            const char* legacy = std::getenv("UKA_CKPT_AUTOSAVE");
            const char* feature = std::getenv("UKA_PREFIX_CHECKPOINT");
            return (legacy && legacy[0] == '1') || (feature && feature[0] == '1');
        }();
        return enabled;
    }

    static bool post_decode_checkpoint_enabled() {
        if (!prefix_checkpoint_feature_enabled()) return false;
        static const bool disabled = []() {
            const char* value = std::getenv("UKA_PREFIX_CHECKPOINT_POST_DECODE");
            if (!value) value = std::getenv("UKA_PREFIX_CHECKPOINT_DECODE");
            return value && value[0] == '0';
        }();
        return !disabled;
    }

    void maybe_save_post_decode_checkpoint(const JobPtr& job) {
        if (!post_decode_checkpoint_enabled() || job->canceled || !job->client_alive ||
            job->slot >= 0 || job->generated <= 0) {
            return;
        }
        // Length/stop truncation can leave the final emitted token uncommitted;
        // require at least one committed decode token so a max_tokens=1 response
        // does not spend a checkpoint slot duplicating the post-prefill state.
        if (engine_.cur_pos() <= job->prompt_tokens) return;
        static std::atomic<bool> identity_unavailable_logged{false};
        if (!engine_.checkpoint_identity_ready()) {
            if (!identity_unavailable_logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[uka-server] post-decode checkpoint saves skipped: identity unavailable\n");
            }
            return;
        }
        std::string ck_err;
        if (!engine_.save_checkpoint("", ck_err, job->next_tok, !job->vis_injs.empty(),
                                     true, false, true)) {
            std::fprintf(stderr, "[uka-server] post-decode checkpoint save failed: %s\n", ck_err.c_str());
        }
    }

    bool prepare_prompt(const JobPtr& job, std::string& err) {
        const JsonVal& root = job->root;
        job->prompt_ids.clear();
        job->vis_injs.clear();
        job->fixed_prefix_tokens = 0;
        job->branch_points.clear();
        if (job->chat) {
            std::vector<PromptRenderPart> parts;
            const auto& settings = job->reasoning_settings;
            const auto& model = engine_.config();
            const auto& caps = reasoning::qwen(model.block_count, model.expert_count);
            if (!qwen_chat::render(caps, root, parts, settings, err, &job->policy)) return false;
            if (caps.id == reasoning::qwen4.id && !job->translation_active && !job->grammar) {
                const auto& tok = engine_.tokenizer();
                auto close = tok.encode("</think>", true);
                auto open_call = tok.encode("<tool_call>", true);
                auto close_call = tok.encode("</tool_call>", true);
                if (close.size() != 1 || open_call.size() != 1 || close_call.size() != 1) {
                    err = "missing Qwen4 control tokens";
                    return false;
                }
                job->qwen4_output.emplace(settings.enabled(), close[0], open_call[0], close_call[0]);
            } else if (job->reasoning_settings.enabled()) job->output_parser.begin_reasoning();

            std::string vis_err;
            auto append_text = [&](const std::string& s, bool recognize_thinking_tags = false, bool ordinary = false) {
                if (s.empty()) return size_t(0);
                auto ids = engine_.tokenizer().encode(s, recognize_thinking_tags, !ordinary);
                job->prompt_ids.insert(job->prompt_ids.end(), ids.begin(), ids.end());
                return ids.size();
            };
            bool fixed_prefix_open = true;
            for (const PromptRenderPart& part : parts) {
                if (!part.fixed_prefix) fixed_prefix_open = false;
                if (!part.image_url) {
                    const size_t added = append_text(part.text, part.recognize_thinking_tags, part.ordinary);
                    if (fixed_prefix_open) job->fixed_prefix_tokens += static_cast<int>(added);
                    if (part.branch_point && added > 0)
                        job->branch_points.push_back(static_cast<int>(job->prompt_ids.size()));
                    continue;
                }
                const std::string& u = part.text;
                const size_t payload_pos = inline_image_base64_payload_pos(u);
                if (payload_pos == std::string::npos) {
                    vis_err = "image_url must be an inline base64 data URI (data:image/...;base64,...)";
                    break;
                }
                if (!engine_.has_vision()) {
                    vis_err = "Image input requires server started with --mmproj <path>";
                    break;
                }
                VisionInjection inj{};
                auto raw = decode_base64(u.substr(payload_pos));
                const bool ok = engine_.vision().encode_image_bytes(
                    raw.data(), raw.size(), inj.embeds, inj.n_tokens,
                    engine_.runtime().primary_stream(), vis_err);
                if (!ok || inj.n_tokens <= 0) {
                    if (vis_err.empty()) vis_err = "Image encoding failed";
                    break;
                }
                job->prompt_ids.push_back(VisionEncoder::kVisionStartId);
                inj.start_pos = static_cast<int>(job->prompt_ids.size());
                job->prompt_ids.insert(job->prompt_ids.end(), inj.n_tokens, VisionEncoder::kImagePadId);
                job->prompt_ids.push_back(VisionEncoder::kVisionEndId);
                job->vis_injs.push_back(std::move(inj));
            }
            if (!vis_err.empty()) {
                err = vis_err;
                return false;
            }
        } else {
            const JsonVal* prompt = root.get("prompt");
            if (!prompt || prompt->type != JsonVal::String) {
                err = "Missing string prompt";
                return false;
            }
            job->prompt_ids = engine_.tokenizer().encode(prompt->sval);
        }

        job->prompt_tokens = static_cast<int>(job->prompt_ids.size());
        if (job->prompt_tokens == 0) {
            err = "Empty prompt";
            return false;
        }
        if (job->prompt_tokens >= engine_.max_seq()) {
            err = "Prompt exceeds max_seq";
            return false;
        }
        job->max_tokens = std::min(job->max_tokens, engine_.max_seq() - job->prompt_tokens);
        return true;
    }

    bool prefill_job(const JobPtr& job, std::string& err) {
        // Only the serial worker touches the guard. Build the vocabulary
        // index once, and never carry parser state across requests.
        if (job->has_tools) {
            if (!tool_guard_) {
                const auto& tok = engine_.tokenizer();
                std::vector<std::string> pieces(tok.vocab_size());
                for (size_t i = 0; i < pieces.size(); ++i) pieces[i] = tok.decode(int32_t(i));
                tool_guard_ = std::make_unique<ToolCallLogitGuard>();
                tool_guard_->init_from_pieces(pieces);
            }
            tool_guard_->reset();
            if (job->chat && job->reasoning_settings.enabled()) tool_guard_->observe_piece("<think>");
            job->sp.tool_guard = tool_guard_.get();
        }
        if (job->grammar) {
            const auto& tok = engine_.tokenizer();
            job->grammar->bind(tok.vocab_size(), tok.eos_id(), [&](int32_t id) { return tok.decode(id); });
        }
        engine_.set_sampling(job->sp);
        const auto t_pf0 = std::chrono::steady_clock::now();
        struct PrefillLogState {
            bool start_logged = false;
            std::chrono::steady_clock::time_point last_log{};
        };
        auto log_state = std::make_shared<PrefillLogState>();
        const int interval_ms = prefill_log_interval_ms();
        engine_.set_prefill_progress_callback(
            [job, log_state, t_pf0, interval_ms](int processed, int total) {
                const auto now = std::chrono::steady_clock::now();
                if (!log_state->start_logged) {
                    log_state->start_logged = true;
                    log_state->last_log = t_pf0;
                    std::fprintf(stderr,
                                 "[uka-server] #%llu POST %s start | prompt=%d (cache_hit=%d) | new_prefill=%d\n",
                                 static_cast<unsigned long long>(job->seq),
                                 job->chat ? "/v1/chat/completions" : "/v1/completions",
                                 job->prompt_tokens, job->cache_hit, total);
                    std::fflush(stderr);
                }
                if (interval_ms <= 0 || processed <= 0 || total <= 0) return;
                if (now - log_state->last_log < std::chrono::milliseconds(interval_ms)) return;
                log_state->last_log = now;
                const double elapsed_s = std::chrono::duration<double>(now - t_pf0).count();
                const double tok_s = elapsed_s > 0.0 ? processed / elapsed_s : 0.0;
                std::fprintf(stderr,
                             "[uka-server] #%llu prefill progress | prefill=%d/%d tokens | elapsed=%.1fs | rate=%.2f tok/s\n",
                             static_cast<unsigned long long>(job->seq), processed, total, elapsed_s, tok_s);
                std::fflush(stderr);
            });
        struct PrefillCallbackReset {
            UkaEngine& engine;
            ~PrefillCallbackReset() { engine.set_prefill_progress_callback({}); }
        } callback_reset{engine_};

        PrefixCacheObservation cache_observation;
        if (!engine_.prefill_tokens_cached(job->prompt_ids, job->next_tok, job->cache_hit, err,
                                           job->vis_injs.empty() ? nullptr : &job->vis_injs,
                                           &cache_observation, job->fixed_prefix_tokens,
                                           job->branch_points.empty() ? nullptr : &job->branch_points)) {
            return false;
        }
        job->cache_first_diff_pos = cache_observation.first_diff_pos;
        job->cache_miss_reason = cache_observation.miss_reason;
        if (!log_state->start_logged) {
            std::fprintf(stderr,
                         "[uka-server] #%llu POST %s start | prompt=%d (cache_hit=%d) | new_prefill=%d | first_diff=%d (%s)\n",
                         static_cast<unsigned long long>(job->seq),
                         job->chat ? "/v1/chat/completions" : "/v1/completions",
                         job->prompt_tokens, job->cache_hit,
                         std::max(0, job->prompt_tokens - job->cache_hit),
                         job->cache_first_diff_pos, job->cache_miss_reason.c_str());
            std::fflush(stderr);
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        job->pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        // Explicit ("checkpoint_key") or env-gated RAM snapshot of the
        // post-prefill state. UKA_PREFIX_CHECKPOINT=1 is the feature-level
        // opt-in; UKA_CKPT_AUTOSAVE=1 remains as the narrower legacy alias.
        static const bool ckpt_autosave = []() {
            const char* e = std::getenv("UKA_CKPT_AUTOSAVE");
            const char* p = std::getenv("UKA_PREFIX_CHECKPOINT");
            return (e && e[0] == '1') || (p && p[0] == '1');
        }();
        // The empty thinking-off block is not part of the next turn.
        // Its exact hint is unusable with a guard, even on a grid boundary.
        const bool transient_suffix = job->has_tools && !job->branch_points.empty() &&
            job->branch_points.back() < job->prompt_tokens;
        if (!job->ckpt_key.empty() || (ckpt_autosave && !transient_suffix)) {
            static std::atomic<bool> identity_unavailable_logged{false};
            if (!engine_.checkpoint_identity_ready()) {
                if (!identity_unavailable_logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "[uka-server] checkpoint saves skipped: identity unavailable\n");
                }
            } else {
                std::string ck_err;
                // Only a checkpoint at an actual branch boundary can be
                // reused unaligned. A prefilled think suffix may diverge from
                // the next turn when the client omits reasoning history.
                const bool branch_end = engine_.prefill_branch_points_supported() &&
                    !job->branch_points.empty() && job->branch_points.back() == job->prompt_tokens;
                if (!engine_.save_checkpoint(job->ckpt_key, ck_err, job->next_tok, !job->vis_injs.empty(),
                                             true, branch_end)) {
                    std::fprintf(stderr, "[uka-server] checkpoint save failed: %s\n", ck_err.c_str());
                }
            }
        }
        job->decode_start = std::chrono::steady_clock::now();
        return true;
    }

    bool prepare_and_prefill(const JobPtr& job) {
        std::string err;
        if (!prepare_prompt(job, err)) {
            fail_job(job, err, 400, "Bad Request");
            return false;
        }
        if (!send_sse_header(job)) {
            mark_done(job);
            release_job(job);
            return false;
        }
        if (!prefill_job(job, err)) {
            fail_job(job, err);
            return false;
        }
        return true;
    }

    bool send_stream_header(const JobPtr& job) {
        return send_sse_header(job);
    }

    void fail_job(const JobPtr& job, const std::string& err, int status = 500, const char* status_text = "Internal Server Error") {
        if (!job->stream_header_sent) {
            send_http_json(job->fd, status, status_text,
                           "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
        } else if (job->stream && job->client_alive) {
            if (send_sse_payload(job, "data: {\"error\":{\"message\":\"" + json_escape(err) + "\"}}\n\n")) {
                send_sse_payload(job, "data: [DONE]\n\n");
            }
        }
        job->terminal = true;
        mark_done(job);
        release_job(job);
    }

    bool send_text_delta(const JobPtr& job, const std::string& text, bool reasoning, bool translate = true) {
        std::string outbound = text;
        if (!reasoning && translate && job->output_translator) outbound = job->output_translator->feed(text);
        std::string& pending = reasoning ? job->pending_reasoning_utf8 : job->pending_content_utf8;
        pending += outbound;
        const size_t ready = utf8_complete_prefix_len(pending);
        if (ready == 0) return true;
        std::string chunk_txt = pending.substr(0, ready);
        pending.erase(0, ready);
        const std::string sse = make_stream_chunk(job, chunk_txt, false, reasoning);
        return send_sse_payload(job, sse);
    }

    bool flush_text_delta(const JobPtr& job, bool reasoning) {
        std::string& pending = reasoning ? job->pending_reasoning_utf8 : job->pending_content_utf8;
        if (pending.empty()) return true;
        const std::string sse = make_stream_chunk(job, pending, false, reasoning);
        pending.clear();
        return send_sse_payload(job, sse);
    }

    bool send_tool_deltas(const JobPtr& job, const ParsedToolCall& tool) {
        const std::string first = make_tool_stream_chunk(job, tool, true);
        const std::string second = make_tool_stream_chunk(job, tool, false);
        if (!send_sse_payload(job, first) || (!tool.arguments.empty() && !send_sse_payload(job, second))) {
            return false;
        }
        ++job->streamed_tool_calls;
        return true;
    }

    bool emit_output_event(const JobPtr& job, const ChatOutputEvent& event) {
        if (event.type == ChatOutputEvent::Content) return send_text_delta(job, event.text, false);
        if (event.type == ChatOutputEvent::Reasoning) return send_text_delta(job, event.text, true);
        if (!job->policy.accepts(event.tool.name, job->streamed_tool_calls)) return true;
        auto tool = event.tool;
        tool.index = job->streamed_tool_calls;
        return send_tool_deltas(job, tool);
    }

    bool emit_output_events(const JobPtr& job, const std::vector<ChatOutputEvent>& events) {
        for (const ChatOutputEvent& event : events) {
            if (!emit_output_event(job, event)) return false;
        }
        return true;
    }

    bool stream_until(const JobPtr& job, size_t end) {
        if (!job->stream || end <= job->streamed_bytes) return true;
        if (job->qwen4_output) {
            std::vector<ChatOutputEvent> events;
            job->qwen4_output->drain(job->full_text, end, job->policy.tools(), events);
            job->streamed_bytes = end;
            return emit_output_events(job, events);
        }
        const auto visible = job->full_text.substr(job->streamed_bytes, end - job->streamed_bytes);
        job->streamed_bytes = end;
        if (job->grammar || !job->chat || job->output_translator) return send_text_delta(job, visible, false);
        std::vector<ChatOutputEvent> events;
        job->output_parser.feed(visible, events);
        return emit_output_events(job, events);
    }

    bool emit_piece(const JobPtr& job, const std::string& piece) {
        auto& text = job->full_text;
        const auto previous = text.size();
        text += piece;
        if (job->qwen4_output)
            job->qwen4_output->observe(job->generated_ids.back(), previous, text.size());
        const auto boundary = reasoning::stop_boundary(text, previous, job->stops);
        if (boundary.stopped) {
            text.resize(boundary.visible);
            job->finish_reason = "stop";
            return false;
        }
        return stream_until(job, boundary.visible);
    }

    std::string timings_json(const JobPtr& job, double dec_ms) const {
        const double tok_s = (dec_ms > 0.0) ? (job->generated * 1000.0 / dec_ms) : 0.0;
        const int hit = std::clamp(job->cache_hit, 0, job->prompt_tokens);
        const int new_prefill = job->prompt_tokens - hit;
        const double hit_rate = job->prompt_tokens > 0
            ? static_cast<double>(hit) / static_cast<double>(job->prompt_tokens) : 0.0;
        const std::string first_diff = job->cache_first_diff_pos >= 0
            ? std::to_string(job->cache_first_diff_pos) : std::string("null");
        char head[256];
        std::snprintf(head, sizeof(head),
                      "{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.2f,\"cache_hit_tokens\":%d,\"new_prefill_tokens\":%d,\"cache_hit_rate\":%.6f,",
                      job->pf_ms, dec_ms, tok_s, hit, new_prefill, hit_rate);
        char tail[160];
        std::snprintf(tail, sizeof(tail), ",\"spec_steps\":%d,\"spec_drafts\":%d,\"spec_accepted\":%d}",
                      job->spec_steps, job->spec_drafts, job->spec_accepted);
        return std::string(head) +
            "\"cache_miss_reason\":\"" + json_escape(job->cache_miss_reason) + "\"," +
            "\"cache_first_diff_pos\":" + first_diff + tail;
    }

    std::string make_stream_chunk(const JobPtr& job, const std::string& text, bool final, bool reasoning = false) const {
        const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string out = "data: {\"id\":\"" + completion_id(job) +
            "\",\"object\":\"" + std::string(job->chat ? "chat.completion.chunk" : "text_completion.chunk") +
            "\",\"created\":" + std::to_string(created_ts) +
            ",\"model\":\"" + json_escape(cfg_.model_id) + "\",\"choices\":[{\"index\":0,";
        if (job->chat) {
            if (final) out += "\"delta\":{}";
            else if (reasoning) out += "\"delta\":{\"reasoning_content\":\"" + json_escape(text) + "\"}";
            else out += "\"delta\":{\"content\":\"" + json_escape(text) + "\"}";
        } else {
            out += "\"text\":\"" + json_escape(final ? std::string() : text) + "\"";
        }
        out += ",\"finish_reason\":";
        if (final) out += "\"" + job->finish_reason + "\"";
        else out += "null";
        out += "}]";
        if (final) {
            const double dec_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - job->decode_start).count();
            out += ",\"timings\":" + timings_json(job, dec_ms);
            if (job->stream_include_usage) out += ",\"usage\":" + usage_json(job);
            if (job->return_token_ids) {
                out += ",\"token_ids\":[";
                for (size_t i = 0; i < job->generated_ids.size(); ++i) {
                    if (i) out += ',';
                    out += std::to_string(job->generated_ids[i]);
                }
                out += ']';
            }
        }
        out += "}\n\n";
        return out;
    }

    std::string tool_call_id(const JobPtr& job, const ParsedToolCall& tool) const {
        return "call_uka-" + std::to_string(job->seq) + "_" + std::to_string(tool.index);
    }

    std::string tool_call_object_json(const JobPtr& job, const ParsedToolCall& tool, bool streaming_index) const {
        std::string out = "{";
        if (streaming_index) out += "\"index\":" + std::to_string(tool.index) + ",";
        out += "\"id\":\"" + json_escape(tool_call_id(job, tool)) +
            "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tool.name) +
            "\",\"arguments\":\"" + json_escape(tool.arguments) + "\"}}";
        return out;
    }

    std::string make_tool_stream_chunk(const JobPtr& job, const ParsedToolCall& tool, bool metadata) const {
        const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string out = "data: {\"id\":\"" + completion_id(job) +
            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
            ",\"model\":\"" + json_escape(cfg_.model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{";
        out += "\"index\":" + std::to_string(tool.index);
        if (metadata) {
            out += ",\"id\":\"" + json_escape(tool_call_id(job, tool)) +
                "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tool.name) +
                "\",\"arguments\":\"\"}";
        } else {
            out += ",\"function\":{\"arguments\":\"" + json_escape(tool.arguments) + "\"}";
        }
        out += "}]},\"finish_reason\":null}]}\n\n";
        return out;
    }

    std::string completion_id(const JobPtr& job) const {
        return std::string(job->chat ? "chatcmpl-uka-" : "cmpl-uka-") + std::to_string(job->seq);
    }

    std::string usage_json(const JobPtr& job) const {
        const int cached_tokens = std::clamp(job->cache_hit, 0, job->prompt_tokens);
        return "{\"prompt_tokens\":" + std::to_string(job->prompt_tokens) +
               ",\"completion_tokens\":" + std::to_string(job->generated) +
               ",\"total_tokens\":" + std::to_string(job->prompt_tokens + job->generated) +
               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}";
    }

    void finish_job(const JobPtr& job) {
        if (!job->canceled && job->client_alive && send_stream_header(job)) {
            if (job->stream) {
                stream_until(job, job->full_text.size());
                if (job->chat && !job->output_translator) {
                    std::vector<ChatOutputEvent> events;
                    job->output_parser.finish(events);
                    emit_output_events(job, events);
                }
                if (job->output_translator) {
                    send_text_delta(job, job->output_translator->finish(), false, false);
                }
                flush_text_delta(job, false);
                flush_text_delta(job, true);
                if (job->policy.required && !job->streamed_tool_calls) {
                    fail_job(job, "model did not produce the required tool call");
                    return;
                }
                if (job->streamed_tool_calls > 0) job->finish_reason = "tool_calls";
                std::string done_chunk = make_stream_chunk(job, "", true) + "data: [DONE]\n\n";
                send_sse_payload(job, done_chunk);
            } else if (!job->stream_header_sent) {
                const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                const double dec_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - job->decode_start).count();
                const std::string timings = timings_json(job, dec_ms);
                std::string token_ids_json;
                if (job->return_token_ids) {
                    token_ids_json = ",\"token_ids\":[";
                    for (size_t i = 0; i < job->generated_ids.size(); ++i) {
                        if (i) token_ids_json += ',';
                        token_ids_json += std::to_string(job->generated_ids[i]);
                    }
                    token_ids_json += ']';
                }
                std::string response_text = job->full_text;
                if (job->translation_active) {
                    Translator translator(cfg_.translate);
                    std::string translated;
                    std::string tr_err;
                    if (translator.translate_markup(job->full_text, TranslationDirection::EnglishToJapanese,
                                                    translated, tr_err)) {
                        response_text = translated;
                    } else {
                        std::fprintf(stderr, "[uka-translate] output translation failed: %s; returning source text\n",
                                     tr_err.c_str());
                    }
                }
                std::string resp;
                if (job->chat) {
                    ParsedChatOutput parsed;
                    if (job->grammar || job->translation_active) parsed.content = response_text;
                    else if (job->qwen4_output) parsed = job->qwen4_output->finish(response_text, job->policy.tools());
                    else parsed = parse_chat_output(response_text, job->policy.tools(), job->reasoning_settings.enabled());
                    std::erase_if(parsed.tool_calls, [&](const auto& call) {
                        return !job->policy.accepts(call.name, 0);
                    });
                    if (!job->policy.parallel && parsed.tool_calls.size() > 1) parsed.tool_calls.resize(1);
                    for (size_t i = 0; i < parsed.tool_calls.size(); ++i) parsed.tool_calls[i].index = i;
                    if (job->policy.required && parsed.tool_calls.empty()) {
                        fail_job(job, "model did not produce the required tool call");
                        return;
                    }
                    std::string finish_reason = job->finish_reason;
                    if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";
                    std::string message = "{\"role\":\"assistant\",\"content\":";
                    if (parsed.content.empty() && !parsed.tool_calls.empty()) message += "null";
                    else message += "\"" + json_escape(parsed.content) + "\"";
                    if (!parsed.reasoning_content.empty()) {
                        message += ",\"reasoning_content\":\"" + json_escape(parsed.reasoning_content) + "\"";
                    }
                    if (!parsed.tool_calls.empty()) {
                        message += ",\"tool_calls\":[";
                        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                            if (i) message += ',';
                            message += tool_call_object_json(job, parsed.tool_calls[i], false);
                        }
                        message += ']';
                    }
                    message += '}';
                    resp = "{\"id\":\"" + completion_id(job) +
                        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
                        ",\"model\":\"" + json_escape(cfg_.model_id) +
                        "\",\"choices\":[{\"index\":0,\"message\":" + message +
                        ",\"finish_reason\":\"" + finish_reason +
                        "\"}],\"usage\":" + usage_json(job) + ",\"timings\":" + timings + token_ids_json + "}";
                } else {
                    resp = "{\"id\":\"" + completion_id(job) +
                        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                        ",\"model\":\"" + json_escape(cfg_.model_id) +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(response_text) +
                        "\",\"finish_reason\":\"" + job->finish_reason +
                        "\"}],\"usage\":" + usage_json(job) + ",\"timings\":" + timings + token_ids_json + "}";
                }
                send_http_json(job->fd, 200, "OK", resp);
            }
        }

        maybe_save_post_decode_checkpoint(job);
        const double dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job->decode_start).count();
        const double tok_s = (dec_ms > 0.0) ? (job->generated * 1000.0 / dec_ms) : 0.0;
        std::fprintf(stderr, "[uka-server] #%llu POST %s | prompt=%d (cache_hit=%d) | gen=%d | pf=%.0fms | dec=%.2f tok/s | stream=%d%s\n",
                     static_cast<unsigned long long>(job->seq), job->chat ? "/v1/chat/completions" : "/v1/completions",
                     job->prompt_tokens, job->cache_hit, job->generated, job->pf_ms, tok_s, job->stream ? 1 : 0,
                     job->canceled ? " | canceled=1" : "");
        std::fflush(stderr);
        mark_done(job);
        release_job(job);
    }

    bool emit_current_token(const JobPtr& job) {
        if (job->grammar && !job->grammar->accept(job->next_tok)) {
            job->terminal = true;
            job->grammar_failed = true;
            return false;
        }
        if (job->next_tok == engine_.tokenizer().eos_id()) {
            job->finish_reason = "stop";
            job->terminal = true;
            return false;
        }
        ++job->generated;
        job->generated_ids.push_back(job->next_tok);
        const auto piece = engine_.tokenizer().decode(job->next_tok);
        if (job->has_tools) tool_guard_->observe_piece(piece);
        const bool keep_going = emit_piece(job, piece);
        if (!keep_going || job->generated >= job->max_tokens) {
            job->terminal = true;
            return false;
        }
        return true;
    }

    void single_decode_step(const JobPtr& job) {
        std::string err;
        // Each accepted token can change the mask for the very next token.
        if (engine_.has_speculator() && !job->has_tools && !job->grammar) {
            if (!emit_current_token(job)) return;
            std::vector<int32_t> batch_out;
            int nd = 0, na = 0;
            if (!engine_.speculative_step(job->next_tok, batch_out, nd, na, err)) {
                job->terminal = true;
                return;
            }
            ++job->spec_steps;
            job->spec_drafts += nd;
            job->spec_accepted += na;
            for (size_t j = 0; j + 1 < batch_out.size() && job->generated < job->max_tokens; ++j) {
                if (batch_out[j] == engine_.tokenizer().eos_id()) {
                    job->finish_reason = "stop";
                    job->terminal = true;
                    break;
                }
                ++job->generated;
                job->generated_ids.push_back(batch_out[j]);
                if (!emit_piece(job, engine_.tokenizer().decode(batch_out[j]))) {
                    job->terminal = true;
                    break;
                }
            }
            if (job->generated >= job->max_tokens) job->terminal = true;
            if (!job->terminal) job->next_tok = batch_out.back();
            return;
        }

        if (!emit_current_token(job)) return;
        const int32_t cur = job->next_tok;
        if (!engine_.forward_token(cur, job->next_tok, err)) {
            job->grammar_failed = bool(job->grammar);
            job->terminal = true;
        }
    }

    bool seed_current_job(const JobPtr& job, int slot) {
        std::string err;
        if (!engine_.seed_batch_slot(size_t(slot), err)) {
            std::fprintf(stderr, "[uka-server] batch seed failed on slot %d: %s; falling back to serialized decode\n",
                         slot, err.c_str());
            batch_disabled_ = true;
            return false;
        }
        job->slot = slot;
        batch_[size_t(slot)] = job;
        return true;
    }

    bool transition_single_to_batch() {
        if (!single_ || !batch_compatible(*single_)) return false;
        const int slot = free_batch_slot();
        if (slot < 0) return false;
        if (!seed_current_job(single_, slot)) return false;
        single_.reset();
        batch_mode_ = true;
        SamplingParams greedy{};
        greedy.temperature = 0.0f;
        engine_.set_sampling(greedy);
        admit_batch_jobs();
        return true;
    }

    void admit_batch_jobs() {
        while (batch_mode_ && free_batch_slot() >= 0) {
            JobPtr job = pop_batchable_pending();
            if (!job) return;
            if (!prepare_and_prefill(job)) continue;
            const int slot = free_batch_slot();
            if (slot < 0 || !engine_.plain_batch_capable() || !greedy_compatible(*job) || !job->vis_injs.empty()) {
                single_ = job;
                return;
            }
            if (!seed_current_job(job, slot)) {
                single_ = job;
                return;
            }
            send_stream_header(job);
        }
    }

    void batch_decode_round() {
        admit_batch_jobs();
        std::vector<BatchReq> requests;
        for (auto& slot_job : batch_) {
            if (!slot_job) continue;
            if (client_disconnected(*slot_job)) cancel_job(slot_job);
            if (!slot_job->terminal) emit_current_token(slot_job);
            if (slot_job->terminal) {
                finish_job(slot_job);
                batch_[size_t(slot_job->slot)].reset();
                continue;
            }
            if (slot_job->generated < slot_job->max_tokens) {
                requests.push_back({size_t(slot_job->slot), slot_job->next_tok});
            }
        }
        if (requests.empty()) return;
        std::vector<int32_t> predictions;
        std::string err;
        if (!engine_.forward_batch_plain(requests, predictions, err)) {
            std::fprintf(stderr, "[uka-server] batch decode failed: %s\n", err.c_str());
            for (const auto& req : requests) {
                auto& job = batch_[req.slot];
                if (job) {
                    job->terminal = true;
                    finish_job(job);
                    job.reset();
                }
            }
            batch_disabled_ = true;
            return;
        }
        for (size_t row = 0; row < requests.size(); ++row) {
            auto& job = batch_[requests[row].slot];
            if (job) job->next_tok = predictions[row];
        }
    }

    void finish_single_if_terminal() {
        if (single_ && single_->terminal) {
            if (single_->grammar_failed) fail_job(single_, "structured decoding failed");
            else finish_job(single_);
            single_.reset();
        }
    }

    bool shutdown_requested() {
        std::lock_guard<std::mutex> lock(mu_);
        return stopped_;
    }

    void drain_for_shutdown() {
        if (single_) {
            cancel_job(single_);
            finish_job(single_);
            single_.reset();
        }
        for (auto& job : batch_) {
            if (!job) continue;
            cancel_job(job);
            finish_job(job);
            job.reset();
        }
        batch_mode_ = false;

        std::deque<JobPtr> pending;
        {
            std::lock_guard<std::mutex> lock(mu_);
            pending.swap(pending_);
        }
        for (const auto& job : pending) discard_job(job);
    }

    void run() {
        while (!shutdown_requested()) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                if (!single_ && !batch_mode_ && pending_.empty() && !cache_clear_active_) {
                    cv_.wait_for(lock, std::chrono::milliseconds(50));
                    continue;
                }
            }

            if (!single_ && !batch_mode_ && cache_clear_requested()) {
                service_cache_clear();
                continue;
            }

            if (!single_ && !batch_mode_) {
                JobPtr job = pop_pending();
                if (!job) continue;
                if (job->canceled) {
                    discard_job(job);
                    continue;
                }
                if (!prepare_and_prefill(job)) continue;
                if (shutdown_requested()) {
                    discard_job(job);
                    continue;
                }
                if (batch_compatible(*job) && have_batchable_pending()) {
                    const int slot = free_batch_slot();
                    if (slot >= 0 && seed_current_job(job, slot)) {
                        batch_mode_ = true;
                        send_stream_header(job);
                        admit_batch_jobs();
                        continue;
                    }
                }
                single_ = job;
                send_stream_header(job);
                continue;
            }

            if (single_) {
                if (client_disconnected(*single_)) cancel_job(single_);
                if (!single_->terminal && batch_compatible(*single_) && have_batchable_pending() &&
                    transition_single_to_batch()) {
                    continue;
                }
                if (!single_->terminal) single_decode_step(single_);
                finish_single_if_terminal();
                continue;
            }

            if (batch_mode_) {
                batch_decode_round();
                if (active_batch_count() == 0) {
                    batch_mode_ = false;
                    for (auto& job : batch_) job.reset();
                }
                continue;
            }
        }

        drain_for_shutdown();
        {
            std::lock_guard<std::mutex> lock(mu_);
            worker_done_ = true;
        }
        worker_done_cv_.notify_all();
    }
};


bool translate_input_text(Translator& translator, std::string& text) {
    if (!text_has_japanese(text)) return false;
    std::string translated;
    std::string err;
    bool used = false;
    if (!translator.translate_markup(text, TranslationDirection::JapaneseToEnglish,
                                     translated, err, &used)) {
        std::fprintf(stderr, "[uka-translate] input translation failed: %s; using original prompt\n",
                     err.c_str());
        return false;
    }
    if (!used) return false;
    text = translated;
    return true;
}

void prepare_input_translation(InferenceJob& job, const ServerConfig& cfg) {
    if (!cfg.translate.enabled()) return;
    Translator translator(cfg.translate);
    bool any_translated = false;

    if (job.chat) {
        JsonVal* messages = job.root.get_mut("messages");
        if (messages && messages->type == JsonVal::Array) {
            for (JsonVal& message : messages->arr) {
                const JsonVal* role = message.get("role");
                if (!role || role->type != JsonVal::String || role->sval != "user") continue;
                JsonVal* content = message.get_mut("content");
                if (!content) continue;
                if (content->type == JsonVal::String) {
                    any_translated = translate_input_text(translator, content->sval) || any_translated;
                } else if (content->type == JsonVal::Array) {
                    for (JsonVal& part : content->arr) {
                        const JsonVal* type = part.get("type");
                        if (type && type->type == JsonVal::String && type->sval == "image_url") continue;
                        JsonVal* text = part.get_mut("text");
                        if (text && text->type == JsonVal::String) {
                            any_translated = translate_input_text(translator, text->sval) || any_translated;
                        }
                    }
                }
            }
        }
    } else {
        JsonVal* prompt = job.root.get_mut("prompt");
        if (prompt && prompt->type == JsonVal::String) {
            any_translated = translate_input_text(translator, prompt->sval);
        }
    }

    job.translation_active = any_translated;
    if (any_translated) job.output_translator = std::make_unique<StreamingTranslator>(cfg.translate);
}

std::string runtime_cache_stats_json(const PrefixCacheRuntimeStats& stats) {
    return std::string("{\"live\":{\"tokens\":") + std::to_string(stats.live_tokens) +
        ",\"kv_tokens\":" + std::to_string(stats.live_tokens) +
        ",\"gdn_tokens\":" + std::to_string(stats.live_tokens) +
        "},\"ram_checkpoint_store\":{\"slots\":" + std::to_string(stats.ram_slots) +
        ",\"bytes\":" + std::to_string(stats.ram_bytes) +
        ",\"max_slots\":" + std::to_string(stats.ram_max_slots) +
        ",\"max_bytes\":" + std::to_string(stats.ram_max_bytes) +
        ",\"hits\":" + std::to_string(stats.ram_hits) +
        ",\"protected_slots\":" + std::to_string(stats.ram_protected_slots) +
        "},\"nvme_checkpoint_disk\":{\"enabled\":" + (stats.disk_enabled ? "true" : "false") +
        ",\"entries\":" + std::to_string(stats.disk_entries) +
        ",\"bytes\":" + std::to_string(stats.disk_bytes) +
        ",\"budget_bytes\":" + std::to_string(stats.disk_budget_bytes) + "}}";
}

std::string runtime_cache_json(const UkaEngine& engine) {
    return runtime_cache_stats_json(engine.cache_runtime_stats());
}

std::string runtime_cache_clear_json(const RuntimeCacheClearReport& report) {
    const uint64_t bytes = uint64_t(report.before.ram_bytes) + report.before.disk_bytes;
    const uint64_t slots = uint64_t(report.before.ram_slots) + report.before.disk_entries;
    return std::string("{\"status\":\"cleared\",\"released\":{") +
        "\"bytes\":" + std::to_string(bytes) +
        ",\"slots\":" + std::to_string(slots) +
        ",\"live_tokens\":" + std::to_string(report.before.live_tokens) +
        ",\"ram_slots\":" + std::to_string(report.before.ram_slots) +
        ",\"ram_bytes\":" + std::to_string(report.before.ram_bytes) +
        ",\"disk_entries\":" + std::to_string(report.before.disk_entries) +
        ",\"disk_bytes\":" + std::to_string(report.before.disk_bytes) +
        "},\"remaining\":" + runtime_cache_stats_json(report.after) + "}";
}

void handle_connection(int cfd, EngineScheduler& scheduler, const ServerConfig& cfg, UkaEngine& engine, std::atomic<uint64_t>& req_seq) {
    HttpRequest req;
    if (!read_http_request(cfd, req)) {
        return;
    }

    if (req.method == "OPTIONS") {
        const char* resp =
            "HTTP/1.1 204 No Content\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, resp, std::strlen(resp));
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        send_http_json(cfd, 200, "OK", "{\"status\":\"ok\"}");
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        const double bpw = engine.model_bpw();
        char bpw_json[32] = "null";
        if (bpw > 0.0) std::snprintf(bpw_json, sizeof(bpw_json), "%.6g", bpw);
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                           "\",\"object\":\"model\",\"owned_by\":\"uka\",\"context_length\":" +
                           std::to_string(engine.max_seq()) + ",\"backend\":\"" + engine.backend_name() +
                           "\",\"bpw\":" + bpw_json + "," +
                           reasoning::metadata(reasoning::qwen(engine.config().block_count, engine.config().expert_count)) + "}]}";
        send_http_json(cfd, 200, "OK", body);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/runtime/cache") {
        send_http_json(cfd, 200, "OK", runtime_cache_json(engine));
        return;
    }

    if (req.method == "DELETE" && req.path == "/v1/runtime/cache") {
        RuntimeCacheClearReport report;
        const RuntimeCacheClearStatus status = scheduler.clear_runtime_cache(report);
        if (status == RuntimeCacheClearStatus::cleared) {
            send_http_json(cfd, 200, "OK", runtime_cache_clear_json(report));
        } else if (status == RuntimeCacheClearStatus::busy) {
            send_http_json(cfd, 409, "Conflict",
                           "{\"error\":{\"message\":\"runtime cache clear refused while inference jobs are in flight\"}}");
        } else if (status == RuntimeCacheClearStatus::failed) {
            send_http_json(cfd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"" + json_escape(report.error) + "\"}}");
        } else {
            send_http_json(cfd, 503, "Service Unavailable",
                           "{\"error\":{\"message\":\"runtime cache clear timed out waiting for the scheduler\"}}");
        }
        return;
    }

    const bool chat = req.path == "/v1/chat/completions";
    const bool completion = req.path == "/v1/completions";
    if (req.method != "POST" || (!chat && !completion)) {
        send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        return;
    }

    auto job = std::make_shared<InferenceJob>();
    job->fd = cfd;
    job->seq = ++req_seq;
    job->chat = chat;
    if (!parse_json_document(req.body, job->root) || job->root.type != JsonVal::Object) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
        return;
    }
    std::string opt_err;
    // A streaming response cannot change status once SSE headers are sent.
    const auto& caps = reasoning::qwen(engine.config().block_count, engine.config().expert_count);
    if ((chat && (!reasoning::prepare(caps, job->root, job->reasoning_settings, opt_err) ||
                  !job->policy.parse(job->root, opt_err, caps.id == reasoning::qwen4.id))) ||
        !parse_options(*job, cfg, req.body, opt_err)) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(opt_err) + "\"}}");
        return;
    }
    // Media errors must retain HTTP 400 even for streaming requests. Keep
    // early keepalives for plain text; defer multipart headers to the worker.
    const auto* messages = chat ? job->root.get("messages") : nullptr;
    const bool multipart = messages && std::ranges::any_of(messages->arr, [](const JsonVal& m) {
        const auto* content = m.get("content");
        return content && (content->type == JsonVal::Array || content->type == JsonVal::Object);
    });
    if (!multipart && !send_sse_header(job)) {
        return;
    }
    job->output_parser.set_tools(job->policy.tools());
    if (!job->grammar) prepare_input_translation(*job, cfg);
    scheduler.submit(job);
    const int keepalive_ms = sse_keepalive_interval_ms();
    const auto wait_slice = std::chrono::milliseconds(keepalive_ms > 0 ? std::min(keepalive_ms, 250) : 250);
    std::unique_lock<std::mutex> lock(job->mu);
    while (!job->done) {
        if (job->cv.wait_for(lock, wait_slice, [&] { return job->done; })) break;
        lock.unlock();
        maybe_send_stream_keepalive(job);
        lock.lock();
    }
}

} // namespace

int run_http_server(UkaEngine& engine, const ServerConfig& cfg) {
    g_stop_server = 0;
    g_stop_signal = 0;
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_stop_signal);
    ::signal(SIGTERM, handle_stop_signal);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::fprintf(stderr, "[uka-server] socket() failed\n");
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "[uka-server] invalid bind host '%s' (expected a numeric IPv4 address)\n", cfg.host.c_str());
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "[uka-server] bind(%s:%d) failed\n", cfg.host.c_str(), cfg.port);
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::fprintf(stderr, "[uka-server] listen() failed\n");
        ::close(srv_fd);
        return 1;
    }

    const int max_batch = std::clamp(cfg.max_batch_size, 1, int(kPlainBatchSlots));
    std::fprintf(stderr, "[uka-server] Listening on http://%s:%d (model=%s, max_seq=%d, prefix_cache=ON, max_batch=%d)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_id.c_str(), engine.max_seq(), max_batch);
    std::fflush(stderr);

    EngineScheduler scheduler(engine, cfg);
    scheduler.start();
    std::atomic<uint64_t> req_seq{0};
    struct Connection {
        int fd = -1;
        std::thread worker;
    };
    std::array<Connection, kMaxConcurrentConnections> connections;
    // Serialize close with shutdown so a reused fd can never be targeted.
    std::mutex connections_mu;
    std::condition_variable connection_done;

    while (!g_stop_server) {
        pollfd pfd{};
        pfd.fd = srv_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0 || g_stop_server) continue;

        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (cfd < 0) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        timeval recv_timeout{};
        recv_timeout.tv_sec = kSocketReceiveTimeoutSec;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &recv_timeout, sizeof(recv_timeout));

        std::unique_lock lock(connections_mu);
        auto slot = std::find_if(connections.begin(), connections.end(),
                                 [](const Connection& c) { return c.fd < 0; });
        if (slot == connections.end()) {
            lock.unlock();
            send_rejection_and_close(cfd, 503, "Service Unavailable",
                                     "{\"error\":{\"message\":\"Too many concurrent connections\"}}");
            continue;
        }
        if (slot->worker.joinable()) slot->worker.join();
        slot->fd = cfd;
        slot->worker = std::thread([&, slot, cfd] {
            handle_connection(cfd, scheduler, cfg, engine, req_seq);
            std::lock_guard done(connections_mu);
            ::close(cfd);
            slot->fd = -1;
            connection_done.notify_one();
        });
    }

    ::close(srv_fd);
    {
        std::lock_guard lock(connections_mu);
        for (auto& c : connections)
            if (c.fd >= 0) ::shutdown(c.fd, SHUT_RDWR);
    }
    const int stop_signal = g_stop_signal;
    const bool fast_shutdown = stop_signal == SIGTERM;
    bool scheduler_stopped = true;
    if (fast_shutdown) {
        // Preserve the SIGTERM deadline even if translation or prefill is
        // still running. Only the _exit path may leave a live worker.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        scheduler_stopped = scheduler.stop_for(std::chrono::seconds(2));
        std::unique_lock lock(connections_mu);
        connection_done.wait_until(lock, deadline, [&] {
            return std::all_of(connections.begin(), connections.end(),
                               [](const Connection& c) { return c.fd < 0; });
        });
        for (auto& c : connections)
            if (c.fd < 0 && c.worker.joinable()) c.worker.join();
    } else {
        scheduler.stop();
        for (auto& c : connections)
            if (c.worker.joinable()) c.worker.join();
    }

    std::fprintf(stderr, "[uka-server] Shutdown complete (signal=%s, scheduler=%s)\n",
                 stop_signal == SIGTERM ? "SIGTERM" : stop_signal == SIGINT ? "SIGINT" : "unknown",
                 scheduler_stopped ? "stopped" : "still-draining");
    std::fflush(stderr);
    if (fast_shutdown) {
        std::fflush(nullptr);
        ::_exit(0);
    }
    return 0;
}

} // namespace uka
