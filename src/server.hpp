#pragma once

#include "scheduler.hpp"
#include "tokenizer.hpp"
#include <atomic>
#include <string>

namespace voltron {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "voltron-1.2-mini";
    int default_thinking_budget = 0;
    int default_thinking_reserve = 0;
    bool default_loop_guard = false;
    bool default_enable_thinking = true;
};

class OpenAIServer {
public:
    OpenAIServer(VoltronEngine& engine, const Tokenizer& tokenizer, ContinuousScheduler& scheduler, ServerConfig cfg);
    ~OpenAIServer();

    bool run(std::string& err); // blocks until stop()
    void stop();

private:
    VoltronEngine& engine_;
    const Tokenizer& tokenizer_;
    ContinuousScheduler& scheduler_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    std::atomic<bool> stop_{false};

    void handle_client(int client_fd);
    void handle_models(int fd);
    void handle_chat_completions(int fd, const std::string& body);
    void handle_completions(int fd, const std::string& body);
    void handle_health(int fd);
};

} // namespace voltron
