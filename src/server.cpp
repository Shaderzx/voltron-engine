#include "server.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <netdb.h>
#include <poll.h>
#include <set>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace voltron {
namespace {
using J = JsonValue;
auto str(const std::string& s) { return J::make_string(s); }
auto num(int64_t n) { return J::make_int(n); }
auto real(double n) { return std::isfinite(n) ? J::make_double(n) : J{}; }
J obj(std::initializer_list<std::pair<std::string,J>> fields) {
    J v = J::make_object();
    for (auto& [k,x] : fields) v.set(k,x);
    return v;
}
J one(J x) { J a=J::make_array(); a.push(std::move(x)); return a; }
struct BadRequest : std::runtime_error { using std::runtime_error::runtime_error; };
struct Disconnected : std::runtime_error { Disconnected() : std::runtime_error("client disconnected") {} };
void write_all(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
#ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        auto n = send(fd, s.data()+off, s.size()-off, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Disconnected();
        off += size_t(n);
    }
}
void response(int fd, const std::string& status, J value) {
    auto body=value.dump();
    write_all(fd, "HTTP/1.1 "+status+"\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "+
              std::to_string(body.size())+"\r\n\r\n"+body);
}
J error_json(const std::string& msg, const char* type) {
    return obj({{"error", obj({{"message",str(msg)},{"type",str(type)}})}});
}
bool boolean(const J& v, const char* key, bool fallback) {
    auto* f=v.find(key);
    if (!f || f->is_null()) return fallback;
    if (!f->is_bool()) throw BadRequest(std::string(key)+" must be boolean");
    return f->bval;
}
int integer(const J& v, const char* key, int fallback, int low=0) {
    auto* f=v.find(key);
    if (!f || f->is_null()) return fallback;
    if (!f->is_int() || f->ival < low || f->ival > std::numeric_limits<int>::max())
        throw BadRequest(std::string(key)+" is outside its integer range");
    return int(f->ival);
}
float decimal(const J& v, const char* key, float fallback, double low, double high) {
    auto* f=v.find(key);
    if (!f || f->is_null()) return fallback;
    double n=f->as_double();
    if (!f->is_number() || !std::isfinite(n) || n < low || n > high)
        throw BadRequest(std::string(key)+" is outside its numeric range");
    return float(n);
}
J usage(const GenerationStats& s) {
    return obj({{"prompt_tokens",num(s.prompt_tokens)},{"completion_tokens",num(s.completion_tokens)},
                {"total_tokens",num(int64_t(s.prompt_tokens)+s.completion_tokens)},
                {"prompt_tokens_details",obj({{"cached_tokens",num(s.cached_tokens)}})}});
}
J timing(const GenerationStats& s) {
    return obj({{"cache_n",num(s.cached_tokens)},{"prompt_ms",real(s.prefill_ms)},
                {"predicted_ms",real(s.decode_ms)},{"ttft_ms",real(s.ttft_ms)},{"total_ms",real(s.total_ms)},
                {"predicted_per_second",real(s.decode_ms > 0 ? 1000.*std::max(0,s.completion_tokens-1)/s.decode_ms : 0)},
                {"spec_drafted",num(s.spec_drafted)},{"spec_accepted",num(s.spec_accepted)}});
}
// Decode complete UTF-8 scalar values. Keep a split scalar for the next BPE token.
std::string utf8(std::string& buffer, bool final) {
    std::string out;
    size_t i=0;
    while (i<buffer.size()) {
        auto c=uint8_t(buffer[i]);
        int n=c<128 ? 1 : c>=0xc2 && c<=0xdf ? 2 : c>=0xe0 && c<=0xef ? 3 : c>=0xf0 && c<=0xf4 ? 4 : 0;
        if (n && i+n>buffer.size() && !final) break;
        bool valid=n && i+n<=buffer.size();
        for (int j=1; valid && j<n; ++j) {
            auto d=uint8_t(buffer[i+j]);
            valid=d>=0x80 && d<=0xbf;
            if (j==1 && ((c==0xe0 && d<0xa0)||(c==0xed && d>=0xa0)||
                         (c==0xf0 && d<0x90)||(c==0xf4 && d>=0x90))) valid=false;
        }
        if (valid) { out.append(buffer,i,n); i+=n; }
        else { out+="\xef\xbf\xbd"; ++i; }
    }
    buffer.erase(0,i);
    return out;
}
J log_entry(const GenerationTokenEvent& ev, const Tokenizer& tok) {
    std::string bytes = tok.token_raw_bytes(ev.token_id);
    J b=J::make_array();
    for (unsigned char c : bytes) b.push(num(c));
    return obj({{"token",str(utf8(bytes,true))},{"logprob",real(ev.logprob)},{"bytes",std::move(b)},
                {"top_logprobs",J::make_array()}});
}
J raw_logs() {
    return obj({{"tokens",J::make_array()},{"token_logprobs",J::make_array()},
                {"top_logprobs",J::make_array()},{"text_offset",J::make_array()}});
}
void raw_log(J& logs, const J& entry, int64_t offset) {
    logs.find_mut("tokens")->push(*entry.find("token"));
    logs.find_mut("token_logprobs")->push(*entry.find("logprob"));
    logs.find_mut("top_logprobs")->push(J{});
    logs.find_mut("text_offset")->push(num(offset));
}
J calls_json(const ParsedAssistantResponse& parsed, bool indexed) {
    J calls=J::make_array();
    for (const auto& c : parsed.tool_calls) {
        auto item=obj({{"id",str(c.id)},{"type",str("function")},
                       {"function",obj({{"name",str(c.name)},{"arguments",str(c.arguments_json)}})}});
        if (indexed) item.set("index",num(calls.arr.size()));
        calls.push(std::move(item));
    }
    return calls;
}

// The scheduler thread performs stop matching before it can dispatch another GPU step.
// Socket I/O takes place on the client thread, so slow readers never stall the batch.
struct Mailbox {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<GenerationTokenEvent> events, held;
    std::string pending;
    std::vector<std::string> stops;
    bool stopped=false;

    void push(const GenerationTokenEvent& e, GenerationRequest& r) {
        std::lock_guard lock(mu);
        if (!stopped) {
            if (!e.finished) {
                held.push_back(e);
                pending+=e.text_piece;
            }
            size_t safe=pending.size(), match=std::string::npos;
            for (const auto& s : stops) {
                match=std::min(match,pending.find(s));
                if (!e.finished) {
                    size_t n=std::min(s.size()-1,pending.size());
                    while (n && pending.compare(pending.size()-n,n,s,0,n)!=0) --n;
                    safe=std::min(safe,pending.size()-n);
                }
            }
            if (match!=std::string::npos) {
                safe=match; stopped=true;
                std::lock_guard request_lock(r.mu);
                r.cancelled=true;
            }
            size_t released=0;
            while (!held.empty()) {
                auto& front=held.front();
                if (released+front.text_piece.size()>safe) {
                    if (stopped && safe>released) {
                        front.text_piece.resize(safe-released);
                        events.push_back(std::move(front));
                    }
                    break;
                }
                released+=front.text_piece.size();
                events.push_back(std::move(front)); held.pop_front();
            }
            pending.erase(0,released);
            if (stopped) { held.clear(); pending.clear(); }
        }
        if (e.finished) events.push_back(e);
        cv.notify_one();
    }
};

// Retain incomplete markers between deltas. Tool payloads are parsed by the
// tokenizer and emitted as structured calls once the generation has completed.
class ChatDeltas {
    enum Mode { Content, Reasoning, Tool } mode_;
    std::string pending_, tool_text_, whitespace_;
    bool started_ = false;

    template<class Send> void emit_text(std::string_view text, Send& send) {
        constexpr std::string_view spaces = " \t\r\n\f\v";
        const auto first = text.find_first_not_of(spaces);
        if (first == text.npos) {
            if (started_) whitespace_ += text;
            return;
        }
        const auto last = text.find_last_not_of(spaces);
        const auto start = started_ ? 0 : first;
        whitespace_.append(text.substr(start, last-start+1));
        send(mode_==Reasoning ? "reasoning_content" : "content", whitespace_);
        whitespace_.assign(text.substr(last+1));
        started_ = true;
    }

    template<class Send> void finish_tool(Send& send) {
        mode_ = Content;
        if (Tokenizer::parse_assistant_output(tool_text_, false).tool_calls.empty())
            emit_text(tool_text_, send);
        else {
            started_ = false;
            whitespace_.clear();
        }
        tool_text_.clear();
    }
public:
    explicit ChatDeltas(bool think) : mode_(think ? Reasoning : Content) {}
    template<class Send> void consume(const std::string& text, bool final, Send send) {
        pending_+=text;
        while (!pending_.empty()) {
            const std::array<std::string_view,3> tags={"<think>","</think>","<tool_call>"};
            size_t best=pending_.size(), hold=0;
            std::string_view marker;
            auto inspect=[&](std::string_view tag) {
                auto at=pending_.find(tag);
                if (at<best) { best=at; marker=tag; }
                if (!final) for (size_t n=1; n<tag.size() && n<=pending_.size(); ++n)
                    if (pending_.ends_with(tag.substr(0,n))) hold=std::max(hold,n);
            };
            if (mode_==Tool) inspect("</tool_call>");
            else if (mode_==Reasoning) inspect("</think>");
            else for (auto tag : tags) inspect(tag);
            size_t n=marker.empty() ? pending_.size()-hold : best;
            const auto part = std::string_view(pending_).substr(0,n);
            if (mode_==Tool) tool_text_+=part;
            else emit_text(part,send);
            pending_.erase(0,n+marker.size());
            if (marker.empty()) break;
            if (marker=="<tool_call>") {
                mode_=Tool;
                tool_text_=marker;
            } else if (mode_==Tool) {
                tool_text_+=marker;
                finish_tool(send);
            } else {
                mode_=marker=="<think>" ? Reasoning : Content;
                started_=false;
                whitespace_.clear();
            }
        }
        if (final && mode_==Tool) finish_tool(send);
    }
};
bool disconnected(int fd) {
    pollfd p{fd,POLLIN,0};
    if (poll(&p,1,0)<=0) return false;
    if (p.revents & (POLLERR|POLLNVAL|POLLHUP)) return true;
    char c;
    return (p.revents & POLLIN) && recv(fd,&c,1,MSG_PEEK|MSG_DONTWAIT)==0;
}

void generate(int fd, const std::string& body, bool chat, VoltronEngine& engine, const Tokenizer& tok,
              ContinuousScheduler& scheduler, const ServerConfig& cfg, const std::atomic<bool>& stopping) {
    J input;
    std::string err;
    if (!json_parse(body,input,err) || !input.is_object()) throw BadRequest("expected a JSON object: "+err);
    if (auto* m=input.find("model"); m && (!m->is_string() || m->sval!=cfg.model_name)) {
        response(fd,"404 Not Found",error_json("unknown model","model_not_found")); return;
    }
    if (integer(input,"n",1,1)!=1) throw BadRequest("only n=1 is supported");
    auto req=std::make_shared<GenerationRequest>();
    auto& p=req->params;
    p.temperature=decimal(input,"temperature",p.temperature,0,std::numeric_limits<float>::max());
    p.top_p=decimal(input,"top_p",p.top_p,0,1);
    p.top_k=integer(input,"top_k",p.top_k);
    p.repetition_penalty=decimal(input,"repetition_penalty",1,std::numeric_limits<float>::min(),
                                 std::numeric_limits<float>::max());
    if (const auto* seed=input.find("seed"); seed && !seed->is_null()) {
        if (!seed->is_int()) throw BadRequest("seed must be an integer");
        p.seed=uint64_t(seed->ival);
    }
    p.max_tokens=integer(input,input.has("max_completion_tokens") ? "max_completion_tokens" : "max_tokens",4096);
    p.enable_thinking = cfg.default_enable_thinking;
    p.thinking_budget = cfg.default_thinking_budget;
    if (const auto* re=input.find("reasoning_effort"); re && re->is_string()) {
        if (re->sval == "none") { p.enable_thinking = false; p.thinking_budget = 0; }
        else if (re->sval == "minimal" || re->sval == "low") { p.enable_thinking = true; p.thinking_budget = 256; }
        else if (re->sval == "medium") { p.enable_thinking = true; p.thinking_budget = 512; }
        else if (re->sval == "high") { p.enable_thinking = true; p.thinking_budget = 1024; }
    }
    p.thinking_budget=integer(input,"thinking_budget",p.thinking_budget);
    p.thinking_reserve=integer(input,"thinking_reserve",cfg.default_thinking_reserve);
    p.loop_guard=boolean(input,"loop_guard",cfg.default_loop_guard);
    if (!chat && input.find("logprobs") && input.find("logprobs")->is_int())
        p.return_logprobs=integer(input,"logprobs",0)>=0;
    else if (input.find("logprobs") && !input.find("logprobs")->is_null())
        p.return_logprobs=boolean(input,"logprobs",false);
    req->allow_spec_decode=boolean(input,"speculative",engine.options().enable_spec_decode);
    req->use_prefix_cache=boolean(input,"prefix_cache",engine.options().enable_prefix_cache);
    bool stream=boolean(input,"stream",false), include_usage=false, inside=false;
    if (auto* so=input.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) throw BadRequest("stream_options must be an object");
        include_usage=boolean(*so,"include_usage",false);
    }
    if (chat) {
        auto* messages=input.find("messages");
        if (!messages || !messages->is_array() || messages->arr.empty()) throw BadRequest("messages must be a nonempty array");
        bool has_dev=false;
        for (const auto& m : messages->arr) {
            if (!m.is_object() || !m.find("role") || !m.find("role")->is_string()) throw BadRequest("missing message role");
            if (m.find("role")->sval == "developer") has_dev=true;
        }
        JsonValue norm_msgs;
        const JsonValue* use_msgs = messages;
        if (has_dev) {
            norm_msgs = *messages;
            for (auto& m : norm_msgs.arr) {
                if (m.find("role")->sval == "developer") m.set("role", str("system"));
            }
            use_msgs = &norm_msgs;
        }
        auto* tools=input.find("tools");
        if (tools && !tools->is_array() && !tools->is_null()) throw BadRequest("tools must be an array");
        if (auto* kwargs=input.find("chat_template_kwargs"); kwargs && !kwargs->is_null()) {
            if (!kwargs->is_object()) throw BadRequest("chat_template_kwargs must be an object");
            p.enable_thinking=boolean(*kwargs,"enable_thinking",p.enable_thinking);
        }
        auto rendered=tok.apply_chat_template(*use_msgs,tools,true,p.enable_thinking);
        req->prompt_tokens=tok.encode(rendered);
        auto open=rendered.rfind("<think>"), close=rendered.rfind("</think>");
        inside=open!=std::string::npos && (close==std::string::npos || open>close);
    } else {
        const auto* prompt=input.find("prompt");
        if (prompt && prompt->is_string()) req->prompt_tokens=tok.encode(prompt->sval);
        else if (prompt && prompt->is_array()) {
            for (auto& id : prompt->arr) {
                if (!id.is_int() || id.ival<0 || id.ival>=engine.config().vocab_size)
                    throw BadRequest("prompt contains an invalid token ID");
                req->prompt_tokens.push_back(int32_t(id.ival));
            }
        } else throw BadRequest("prompt must be a string or token ID array");
    }
    if (req->prompt_tokens.empty()) req->prompt_tokens.push_back(tok.bos_id());
    if (req->prompt_tokens.size()>=size_t(engine.options().max_context)) throw BadRequest("prompt exceeds context capacity");
    auto mail=std::make_shared<Mailbox>();
    if (auto* stop=input.find("stop"); stop && !stop->is_null()) {
        auto add=[&](const J& s) {
            if (!s.is_string() || s.sval.empty()) throw BadRequest("stop strings must be nonempty");
            mail->stops.push_back(s.sval);
        };
        if (stop->is_array()) for (auto& s : stop->arr) add(s);
        else add(*stop);
    }
    req->on_token=[mail,r=req.get()](const GenerationTokenEvent& ev){ mail->push(ev,*r); };
    scheduler.submit(req);
    std::string id=(chat?"chatcmpl-":"cmpl-")+std::to_string(req->req_id);
    const auto created=std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    auto envelope=[&](J choices) {
        return obj({{"id",str(id)},{"model",str(cfg.model_name)},{"created",num(created)},
                    {"object",str(chat ? (stream?"chat.completion.chunk":"chat.completion") : "text_completion")},
                    {"choices",std::move(choices)}});
    };
    auto sse=[&](J data){ write_all(fd,"data: "+data.dump()+"\n\n"); };
    auto delta=[&](J value, J logs=J{}, J reason=J{}) {
        auto c=obj({{"index",num(0)},{chat?"delta":"text",std::move(value)},
                    {"finish_reason",std::move(reason)},{"logprobs",std::move(logs)}});
        auto out=envelope(one(std::move(c)));
        if (include_usage) out.set("usage",J{});
        sse(std::move(out));
    };
    bool headers=false;
    try {
        if (stream) {
            write_all(fd,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            headers=true;
            if (chat) delta(obj({{"role",str("assistant")}}));
        }
        ChatDeltas splitter(inside);
        std::string raw, partial;
        int64_t offset=0;
        J logs=chat?J::make_array():raw_logs();
        bool finished=false;
        while (!finished) {
            std::deque<GenerationTokenEvent> events;
            {
                std::unique_lock lock(mail->mu);
                mail->cv.wait_for(lock,std::chrono::milliseconds(200),[&]{ return !mail->events.empty(); });
                events.swap(mail->events);
            }
            if (stopping || disconnected(fd)) throw Disconnected();
            if (events.empty()) {
                std::lock_guard lock(req->mu);
                if (req->done && !req->error.empty()) throw std::runtime_error(req->error);
                continue;
            }
            for (const auto& e : events) {
                partial+=e.text_piece;
                auto piece=utf8(partial,e.finished);
                raw+=piece;
                J lp;
                if (p.return_logprobs && !e.finished) {
                    J entry=log_entry(e,tok);
                    if (chat) {
                        if (stream) lp=obj({{"content",one(entry)}});
                        else logs.push(entry);
                    } else {
                        if (stream) { lp=raw_logs(); raw_log(lp,entry,offset); }
                        else raw_log(logs,entry,offset);
                    }
                }
                if (stream && chat) {
                    splitter.consume(piece,e.finished,[&](const char* key,const std::string& text) {
                        delta(obj({{key,str(text)}}),std::move(lp)); lp=J{};
                    });
                    if (!lp.is_null()) delta(J::make_object(),std::move(lp));
                } else if (stream && (!piece.empty() || !lp.is_null())) delta(str(piece),std::move(lp));
                for (unsigned char c : piece) if ((c&0xc0)!=0x80) ++offset;
                if (e.finished) finished=true;
            }
        }
        GenerationStats stats;
        {
            std::unique_lock lock(req->mu);
            req->cv.wait(lock,[&]{ return req->done; });
            if (!req->error.empty()) throw std::runtime_error(req->error);
            stats=req->stats;
        }
        ParsedAssistantResponse parsed;
        if (chat) parsed=tok.parse_assistant_output(raw,inside);
        auto reason=parsed.tool_calls.empty()?stats.finish_reason:"tool_calls";
        if (stream) {
            if (!parsed.tool_calls.empty()) delta(obj({{"tool_calls",calls_json(parsed,true)}}));
            delta(chat?J::make_object():str(""),J{},str(reason));
            if (include_usage) {
                auto out=envelope(J::make_array()); out.set("usage",usage(stats));
                out.set("timings",timing(stats)); sse(std::move(out));
            }
            write_all(fd,"data: [DONE]\n\n");
        } else {
            auto c=obj({{"index",num(0)},{"finish_reason",str(reason)},{"logprobs",J{}}});
            if (chat) {
                auto message=obj({{"role",str("assistant")},{"content",str(parsed.content)},
                                  {"reasoning_content",str(parsed.reasoning_content)}});
                if (!parsed.tool_calls.empty()) message.set("tool_calls",calls_json(parsed,false));
                c.set("message",std::move(message));
            } else c.set("text",str(raw));
            if (p.return_logprobs) c.set("logprobs",chat?obj({{"content",std::move(logs)}}):std::move(logs));
            auto out=envelope(one(std::move(c))); out.set("usage",usage(stats)); out.set("timings",timing(stats));
            response(fd,"200 OK",std::move(out));
        }
    } catch (const std::exception& e) {
        { std::lock_guard lock(req->mu); req->cancelled=true; }
        if (!headers) throw;
        sse(error_json(e.what(),"server_error"));
        write_all(fd,"data: [DONE]\n\n");
    }
}
} // namespace

OpenAIServer::OpenAIServer(VoltronEngine& e,const Tokenizer& t,ContinuousScheduler& s,ServerConfig cfg)
    : engine_(e),tokenizer_(t),scheduler_(s),cfg_(std::move(cfg)) {}
OpenAIServer::~OpenAIServer() { stop(); }
void OpenAIServer::stop() { stop_.store(true); }

bool OpenAIServer::run(std::string& err) {
    addrinfo hints{}; hints.ai_family=AF_UNSPEC; hints.ai_socktype=SOCK_STREAM;
    addrinfo* addresses=nullptr;
    auto rc=getaddrinfo(cfg_.host.c_str(),std::to_string(cfg_.port).c_str(),&hints,&addresses);
    if (rc) { err=gai_strerror(rc); return false; }
    for (auto* a=addresses; a; a=a->ai_next) {
        int fd=socket(a->ai_family,a->ai_socktype,a->ai_protocol);
        if (fd<0) continue;
        int yes=1;
        setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
        if (bind(fd,a->ai_addr,a->ai_addrlen)==0 && listen(fd,128)==0 &&
            fcntl(fd,F_SETFL,O_NONBLOCK)==0) { listen_fd_=fd; break; }
        err=std::strerror(errno); close(fd);
    }
    freeaddrinfo(addresses);
    if (listen_fd_<0) { if (err.empty()) err="could not bind listener"; return false; }
    err.clear();
    std::mutex mu;
    std::condition_variable cv;
    std::set<int> clients;
    while (!stop_) {
        pollfd p{listen_fd_,POLLIN,0};
        int n=poll(&p,1,200);
        if (n<0 && errno==EINTR) continue;
        if (n<0 || (p.revents & (POLLERR|POLLNVAL|POLLHUP))) { err="listener poll failed"; break; }
        if (!n) continue;
        int fd=accept(listen_fd_,nullptr,nullptr);
        if (fd<0) {
            if (errno==EINTR || errno==ECONNABORTED || errno==EAGAIN || errno==EWOULDBLOCK) continue;
            err=std::strerror(errno); break;
        }
        if (fcntl(fd,F_SETFL,0)<0) { close(fd); continue; }
        timeval timeout{30,0};
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
#ifdef SO_NOSIGPIPE
        int yes=1;
        setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&yes,sizeof(yes));
#endif
        std::lock_guard lock(mu);
        clients.insert(fd);
        try {
            std::thread([&,fd] {
                try { handle_client(fd); } catch (...) {}
                std::lock_guard guard(mu);
                clients.erase(fd); close(fd); cv.notify_all();
            }).detach();
        } catch (const std::exception& e) { clients.erase(fd); close(fd); err=e.what(); break; }
    }
    close(listen_fd_); listen_fd_=-1;
    std::unique_lock lock(mu);
    for (auto fd : clients) shutdown(fd,SHUT_RDWR);
    cv.wait(lock,[&]{ return clients.empty(); });
    return err.empty();
}
void OpenAIServer::handle_health(int fd) { response(fd,"200 OK",obj({{"status",str("ok")}})); }
void OpenAIServer::handle_models(int fd) {
    response(fd,"200 OK",obj({{"object",str("list")},{"data",one(obj({{"object",str("model")},
                {"id",str(cfg_.model_name)},{"created",num(0)},{"owned_by",str("local")}}))}}));
}
void OpenAIServer::handle_chat_completions(int fd,const std::string& body) {
    generate(fd,body,true,engine_,tokenizer_,scheduler_,cfg_,stop_);
}
void OpenAIServer::handle_completions(int fd,const std::string& body) {
    generate(fd,body,false,engine_,tokenizer_,scheduler_,cfg_,stop_);
}
void OpenAIServer::handle_client(int fd) {
    try {
        std::string data;
        auto read_more=[&] {
            char buf[8192];
            ssize_t n;
            do { n=recv(fd,buf,sizeof(buf),0); } while (n<0 && errno==EINTR);
            if (n<=0) throw Disconnected();
            data.append(buf,size_t(n));
        };
        size_t end;
        while ((end=data.find("\r\n\r\n"))==std::string::npos) {
            if (data.size()>16384) throw BadRequest("headers too large");
            read_more();
        }
        if (end>16384) throw BadRequest("headers too large");
        size_t line=data.find("\r\n");
        std::string first=data.substr(0,line);
        auto a=first.find(' '), b=first.rfind(' ');
        if (a==std::string::npos || b<=a || first.substr(b+1)!="HTTP/1.1") throw BadRequest("invalid HTTP request line");
        auto method=first.substr(0,a), path=first.substr(a+1,b-a-1);
        path=path.substr(0,path.find('?'));
        size_t length=0; bool got_length=false, chunked=false;
        for (size_t pos=line+2; pos<end;) {
            line=data.find("\r\n",pos);
            std::string_view header(data.data()+pos,line-pos);
            pos=line+2;
            auto split=header.find(':');
            if (split==header.npos) throw BadRequest("invalid header");
            std::string name(header.substr(0,split));
            for (char& c : name) if (c>='A' && c<='Z') c=char(c+32);
            auto value=header.substr(split+1);
            while (!value.empty() && (value.front()==' ' || value.front()=='\t')) value.remove_prefix(1);
            while (!value.empty() && (value.back()==' ' || value.back()=='\t')) value.remove_suffix(1);
            if (name=="transfer-encoding") {
                std::string low(value);
                for (char& c : low) if (c>='A' && c<='Z') c=char(c+32);
                if (low.find("chunked")!=std::string::npos) chunked=true;
                else throw BadRequest("unsupported Transfer-Encoding");
            }
            if (name=="content-length") {
                auto [ptr,ec]=std::from_chars(value.data(),value.data()+value.size(),length);
                if (got_length || ec!=std::errc{} || ptr!=value.data()+value.size() || length>32*1024*1024)
                    throw BadRequest("invalid Content-Length");
                got_length=true;
            }
        }
        if (method=="OPTIONS") {
            write_all(fd,"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
            return;
        }
        if (method=="GET" && path=="/health") { handle_health(fd); return; }
        if (method=="GET" && path=="/v1/models") { handle_models(fd); return; }
        if (method!="POST" || (path!="/v1/completions" && path!="/v1/chat/completions")) {
            response(fd,"404 Not Found",error_json("unknown endpoint","invalid_request_error")); return;
        }
        data.erase(0,end+4);
        if (chunked) {
            std::string decoded;
            size_t pos=0;
            for (;;) {
                size_t crlf;
                while ((crlf=data.find("\r\n",pos))==std::string::npos) {
                    if (data.size()-pos>1024) throw BadRequest("invalid chunk header");
                    read_more();
                }
                std::string_view hex(data.data()+pos,crlf-pos);
                if (auto sc=hex.find(';'); sc!=std::string_view::npos) hex=hex.substr(0,sc);
                while (!hex.empty() && (hex.front()==' ' || hex.front()=='\t')) hex.remove_prefix(1);
                while (!hex.empty() && (hex.back()==' ' || hex.back()=='\t')) hex.remove_suffix(1);
                size_t csz=0;
                auto [ptr,ec]=std::from_chars(hex.data(),hex.data()+hex.size(),csz,16);
                if (ec!=std::errc{} || ptr!=hex.data()+hex.size() || decoded.size()+csz>32*1024*1024)
                    throw BadRequest("invalid chunk size");
                pos=crlf+2;
                if (csz==0) break;
                while (data.size()<pos+csz+2) read_more();
                decoded.append(data.data()+pos,csz);
                pos+=csz+2;
            }
            data=std::move(decoded);
        } else {
            if (!got_length) throw BadRequest("missing Content-Length");
            while (data.size()<length) read_more();
            data.resize(length);
        }
        if (path=="/v1/completions") handle_completions(fd,data);
        else handle_chat_completions(fd,data);
    } catch (const Disconnected&) {
    } catch (const BadRequest& e) {
        response(fd,"400 Bad Request",error_json(e.what(),"invalid_request_error"));
    } catch (const std::exception& e) {
        response(fd,"500 Internal Server Error",error_json(e.what(),"server_error"));
    }
}
} // namespace voltron

