#pragma once

#include "config.hpp"
#include "engine.hpp"
#include "spec_decode.hpp"
#include "tokenizer.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace voltron {

struct GenerationTokenEvent {
    int32_t token_id = 0;
    std::string text_piece;
    float logprob = 0.0f;
    bool finished = false;
    std::string finish_reason; // "stop", "length", ""
};

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    std::string finish_reason;
    std::vector<int32_t> generated_ids;
    std::vector<float> generated_logprobs;
};

struct GenerationRequest {
    uint64_t req_id = 0;
    std::vector<int32_t> prompt_tokens;
    SamplingParams params;
    bool allow_spec_decode = false;
    bool use_prefix_cache = true;
    std::function<void(const GenerationTokenEvent&)> on_token;

    // Completion synchronization
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool cancelled = false;
    std::string error;
    GenerationStats stats;
};

class ContinuousScheduler {
public:
    ContinuousScheduler(VoltronEngine& engine, const Tokenizer& tokenizer);
    ~ContinuousScheduler();

    void start();
    void stop();

    // Submit a request and block until completion (calls on_token synchronously per emitted token for SSE streaming)
    GenerationStats run_sync(std::shared_ptr<GenerationRequest> req);

    // Enqueue async request
    void submit(std::shared_ptr<GenerationRequest> req);

private:
    struct ActiveSeq {
        std::shared_ptr<GenerationRequest> req;
        SeqState state;
        int prefill_cursor = 0;
        int generated_count = 0;
        int thinking_tokens = 0;
        bool in_thinking = false;
        bool prefill_done = false;
        double start_time_s = 0.0;
        double first_token_time_s = 0.0;
        std::vector<int32_t> pending_decode_token; // 1 token to feed next decode step
    };

    VoltronEngine& engine_;
    const Tokenizer& tokenizer_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_req_id_{1};

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::queue<std::shared_ptr<GenerationRequest>> pending_;

    void loop();
    void finish_seq(ActiveSeq& active, const std::string& reason);
    bool check_loop_guard(const std::vector<int32_t>& ids) const;
};

} // namespace voltron
