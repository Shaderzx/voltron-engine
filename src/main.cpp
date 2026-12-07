#include "server.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {
using namespace voltron;
namespace fs = std::filesystem;
using J=JsonValue;
volatile std::sig_atomic_t interrupted=0;
void interrupt(int) { interrupted=1; }
constexpr auto help=R"(voltron serve|run|bench|dump-logits --model PATH [--tokenizer PATH] [--metallib PATH]
  serve        [--host 127.0.0.1] [--port 8080] [--model-name voltron-1.2-mini]
  run          --prompt TEXT [--max-tokens 128] [--temp 0.0] [--seed 0] [--no-thinking]
  bench        [--prompt-len 512] [--gen-len 128] [--batch 1,4,8,16,32] [--reps 6]
  dump-logits  --prompt-ids ID,ID,... --out FILE [--gen 16]
  Engine       [--kv-cache fp16|fp8] [--max-ctx 32768] [--max-batch 32] [--prefill-chunk 512]
               [--no-ngram] [--no-prefix-cache] [--spec] [--spec-k 3]
  Generation   [--thinking-budget N] [--thinking-reserve N] [--loop-guard]
)";

template<class T> T integer(std::string_view s, T minimum) {
    T x{};
    auto [end,ec]=std::from_chars(s.data(),s.data()+s.size(),x);
    if (ec!=std::errc{} || end!=s.data()+s.size() || x<minimum)
        throw std::invalid_argument("invalid integer: "+std::string(s));
    return x;
}
struct Args {
    std::map<std::string,std::string> values;
    Args(int argc,char** argv) {
        const std::set<std::string> switches={"--no-ngram","--no-prefix-cache","--spec","--no-thinking","--loop-guard"};
        const std::set<std::string> options={"--model","--tokenizer","--metallib","--host","--port","--model-name",
            "--kv-cache","--max-ctx","--max-batch","--prefill-chunk","--spec-k","--thinking-budget","--thinking-reserve",
            "--prompt","--max-tokens","--temp","--seed","--prompt-len","--gen-len","--batch","--reps",
            "--prompt-ids","--out","--gen"};
        for (int i=2;i<argc;++i) {
            std::string key=argv[i];
            if (values.contains(key)) throw std::invalid_argument("duplicate option "+key);
            if (switches.contains(key)) values[key]="true";
            else if (options.contains(key) && i+1<argc) values[key]=argv[++i];
            else throw std::invalid_argument("unknown option or missing value: "+key);
        }
    }
    std::string get(const char* key,const std::string& fallback) const {
        auto it=values.find(key); return it==values.end()?fallback:it->second;
    }
    std::string required(const char* key) const {
        if (!values.contains(key)) throw std::invalid_argument(std::string("missing ")+key);
        return values.at(key);
    }
    int number(const char* key,int fallback,int low=1) const {
        return integer<int>(get(key,std::to_string(fallback)),low);
    }
};
std::vector<int32_t> integers(const std::string& s,int low) {
    std::vector<int32_t> ids;
    std::string_view rest=s;
    for (;;) {
        auto comma=rest.find(',');
        ids.push_back(integer<int32_t>(rest.substr(0,comma),low));
        if (comma==rest.npos) return ids;
        rest.remove_prefix(comma+1);
    }
}
EngineOptions options(const Args& a,const char* exe) {
    EngineOptions o;
    o.model_path=a.required("--model");
    fs::path model=o.model_path;
    fs::path directory=fs::is_directory(model)?model:model.parent_path();
    o.tokenizer_path=a.get("--tokenizer",(directory/"tokenizer.json").string());
    o.metallib_path=a.get("--metallib",(fs::absolute(exe).parent_path()/"voltron.metallib").string());
    o.max_context=a.number("--max-ctx",o.max_context,2);
    o.max_batch_size=a.number("--max-batch",o.max_batch_size);
    o.prefill_chunk_size=a.number("--prefill-chunk",o.prefill_chunk_size);
    o.spec_draft_tokens=a.number("--spec-k",o.spec_draft_tokens);
    o.enable_spec_decode=a.values.contains("--spec");
    o.enable_prefix_cache=!a.values.contains("--no-prefix-cache");
    o.enable_ngram=!a.values.contains("--no-ngram");
    auto kv=a.get("--kv-cache","fp16");
    if (kv=="fp8") o.kv_dtype=KVDType::FP8_E4M3;
    else if (kv!="fp16") throw std::invalid_argument("--kv-cache accepts fp16 or fp8");
    return o;
}
SamplingParams sampling(const Args& a) {
    SamplingParams p;
    std::string temp=a.get("--temp","0");
    size_t end=0;
    p.temperature=std::stof(temp,&end);
    if (end!=temp.size() || !std::isfinite(p.temperature) || p.temperature<0)
        throw std::invalid_argument("invalid temperature");
    p.max_tokens=a.number("--max-tokens",128,0);
    p.seed=integer<uint64_t>(a.get("--seed","0"),0);
    p.enable_thinking=!a.values.contains("--no-thinking");
    p.thinking_budget=a.number("--thinking-budget",0,0);
    p.thinking_reserve=a.number("--thinking-reserve",0,0);
    p.loop_guard=a.values.contains("--loop-guard");
    return p;
}
void run_prompt(const Args& a,ContinuousScheduler& scheduler,const Tokenizer& tok) {
    auto r=std::make_shared<GenerationRequest>();
    r->params=sampling(a);
    r->allow_spec_decode=a.values.contains("--spec");
    J user=J::make_object(), messages=J::make_array();
    user.set("role",J::make_string("user"));
    user.set("content",J::make_string(a.required("--prompt")));
    messages.push(std::move(user));
    r->prompt_tokens=tok.encode(tok.apply_chat_template(messages,nullptr,true,r->params.enable_thinking));
    r->on_token=[](const GenerationTokenEvent& ev) {
        if (!ev.finished) std::cout << ev.text_piece << std::flush;
    };
    auto stats=scheduler.run_sync(r);
    std::cout << '\n';
    std::cerr << stats.prompt_tokens << " prompt tokens, " << stats.completion_tokens
              << " generated, TTFT " << stats.ttft_ms << " ms\n";
}
void benchmark(const Args& a,VoltronEngine& engine,ContinuousScheduler& scheduler,const Tokenizer& tok,double startup_ms) {
    int length=a.number("--prompt-len",512);
    int gen=a.number("--gen-len",128);
    int reps=a.number("--reps",6);
    if (int64_t(length)+gen>engine.options().max_context) throw std::invalid_argument("benchmark exceeds context");
    auto levels=integers(a.get("--batch","1,4,8,16,32"),1);
    const auto body=tok.encode(" Summarize the following observations in complete sentences.");
    if (body.empty()) throw std::runtime_error("benchmark text encoded to zero tokens");
    std::mt19937_64 rng(20261207);
    for (int count : levels) {
        if (count>engine.options().max_batch_size) throw std::invalid_argument("--batch exceeds --max-batch");
        for (int rep=-1; rep<reps; ++rep) {
            std::vector<std::shared_ptr<GenerationRequest>> requests;
            for (int i=0;i<count;++i) {
                auto r=std::make_shared<GenerationRequest>();
                r->prompt_tokens=tok.encode("Case "+std::to_string(rng())+".");
                while (r->prompt_tokens.size()<size_t(length)) r->prompt_tokens.insert(r->prompt_tokens.end(),body.begin(),body.end());
                r->prompt_tokens.resize(length);
                r->params.max_tokens=gen;
                r->allow_spec_decode=a.values.contains("--spec");
                r->use_prefix_cache=false;
                requests.push_back(std::move(r));
            }
            auto start=std::chrono::steady_clock::now();
            for (auto& r : requests) scheduler.submit(r);
            int64_t total=0, spec_drafted=0, spec_accepted=0;
            double decode_ms=0;
            double max_ttft_ms=0;
            double min_ttft_ms=1e18;
            for (auto& r : requests) {
                std::unique_lock lock(r->mu);
                r->cv.wait(lock,[&]{return r->done;});
                if (!r->error.empty()) throw std::runtime_error(r->error);
                total+=r->stats.completion_tokens;
                spec_drafted+=r->stats.spec_drafted;
                spec_accepted+=r->stats.spec_accepted;
                decode_ms=std::max(decode_ms,r->stats.decode_ms);
                max_ttft_ms=std::max(max_ttft_ms,r->stats.ttft_ms);
                min_ttft_ms=std::min(min_ttft_ms,r->stats.ttft_ms);
            }
            auto wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if (rep<0) continue;
            auto row=J::make_object();
            row.set("batch",J::make_int(count)); row.set("rep",J::make_int(rep));
            row.set("prompt_len",J::make_int(length)); row.set("completion_tokens",J::make_int(total));
            row.set("wall_s",J::make_double(wall)); row.set("aggregate_tps",J::make_double(total/wall));
            row.set("startup_ms",J::make_double(startup_ms));
            row.set("ttft_ms",J::make_double(max_ttft_ms));
            if (max_ttft_ms>0)
                row.set("prefill_tps",J::make_double(1000.*double(int64_t(count)*length)/max_ttft_ms));
            if (decode_ms>0)
                row.set("decode_tps",J::make_double(1000.*std::max<int64_t>(0,total-count)/decode_ms));
            if (a.values.contains("--spec")) {
                row.set("spec_drafted",J::make_int(spec_drafted));
                row.set("spec_accepted",J::make_int(spec_accepted));
            }
            std::cout << row.dump() << '\n';
        }
    }
}
template<class T> J numbers(const std::vector<T>& values) {
    J arr=J::make_array();
    for (T x : values) {
        if constexpr (std::is_integral_v<T>) arr.push(J::make_int(x));
        else arr.push(J::make_double(x));
    }
    return arr;
}
J layers(const std::vector<std::vector<float>>& values) {
    J a=J::make_array(); for (const auto& layer : values) a.push(numbers(layer)); return a;
}
void dump_logits(const Args& a,VoltronEngine& e) {
    auto ids=integers(a.required("--prompt-ids"),0);
    fs::path path=a.required("--out");
    auto binary=path.parent_path()/"step0_logits.bin";
    if (fs::absolute(path).lexically_normal()==fs::absolute(binary).lexically_normal())
        throw std::invalid_argument("--out must identify a JSON file");
    int n=a.number("--gen",16,0), vocab=e.config().vocab_size;
    if (ids.size()+size_t(n)>size_t(e.options().max_context) ||
        std::any_of(ids.begin(),ids.end(),[&](int id){return id>=vocab;})) throw std::invalid_argument("invalid parity input");
    SeqState s; s.slot_id=e.kv().alloc_slot();
    if (s.slot_id<0) throw std::runtime_error("no KV slot");
    auto forward=[&](const int32_t* input,int count,bool need_logits,LayerDump* dump) {
        int start=s.seq_len;
        if (!e.kv().ensure_pages(s,start+count)) throw std::runtime_error("KV pool exhausted");
        BatchInput b;
        b.token_ids.assign(input,input+count);
        b.seq_slots.assign(count,s.slot_id);
        b.token_seq_idx.assign(count,0);
        for (int i=0;i<count;++i) b.positions.push_back(start+i);
        b.seqs={&s}; b.seq_lens_after={start+count};
        if (need_logits) b.logit_indices={count-1};
        std::vector<float> logits;
        if (!e.forward_logits(b,logits,dump) || (need_logits && logits.size()!=size_t(vocab)))
            throw std::runtime_error("parity forward pass failed");
        if (s.token_history.size()==size_t(start)) s.token_history.insert(s.token_history.end(),input,input+count);
        s.seq_len=start+count;
        return logits;
    };
    LayerDump dump;
    std::vector<float> logits;
    while (s.seq_len<int(ids.size())) {
        int count=std::min(e.options().prefill_chunk_size,int(ids.size())-s.seq_len);
        bool last=s.seq_len+count==int(ids.size());
        logits=forward(ids.data()+s.seq_len,count,last,last?&dump:nullptr);
    }
    auto output=[](const fs::path& file,const char* data,size_t size) {
        std::ofstream f(file,std::ios::binary|std::ios::trunc);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f.write(data,std::streamsize(size)); f.close();
    };
    output(binary,reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
    std::vector<int32_t> generated;
    for (int i=0;i<n;++i) {
        int32_t id=int32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
        generated.push_back(id);
        if (id==e.config().eos_token_id || i+1==n) break;
        logits=forward(&id,1,true,nullptr);
    }
    e.kv().free_slot(s.slot_id,s);
    J out=J::make_object();
    out.set("prompt_ids",numbers(ids)); out.set("greedy_ids",numbers(generated));
    out.set("embed_head",numbers(dump.embed_head)); out.set("final_norm_head",numbers(dump.final_norm_head));
    out.set("pre_ngram_layers",layers(dump.pre_ngram_layers)); out.set("post_ngram_layers",layers(dump.post_ngram_layers));
    out.set("step0_logits_file",J::make_string(binary.filename().string()));
    out.set("vocab_size",J::make_int(vocab));
    auto data=out.dump()+"\n"; output(path,data.data(),data.size());
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc<2 || std::string_view(argv[1])=="--help" || (argc==3 && std::string_view(argv[2])=="--help")) {
            std::cout << help; return argc<2?2:0;
        }
        std::string command=argv[1];
        if (command!="serve" && command!="bench" && command!="run" && command!="dump-logits")
            throw std::invalid_argument("unknown subcommand "+command);
        Args args(argc,argv);
        auto opts=options(args,argv[0]);
        std::string err;
        auto boot_t0=std::chrono::steady_clock::now();
        VoltronEngine engine;
        Tokenizer tok;
        if (command!="dump-logits" && !tok.load(opts.tokenizer_path,err)) throw std::runtime_error(err);
        if (!engine.init(opts,err)) throw std::runtime_error(err);
        double startup_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-boot_t0).count();
        if (command=="dump-logits") { dump_logits(args,engine); return 0; }
        ContinuousScheduler scheduler(engine,tok); scheduler.start();
        if (command=="run") run_prompt(args,scheduler,tok);
        else if (command=="bench") benchmark(args,engine,scheduler,tok,startup_ms);
        else {
            ServerConfig cfg;
            cfg.host=args.get("--host",cfg.host); cfg.port=args.number("--port",cfg.port);
            if (cfg.port>65535) throw std::invalid_argument("invalid port");
            cfg.model_name=args.get("--model-name",cfg.model_name);
            cfg.default_thinking_budget=args.number("--thinking-budget",0,0);
            cfg.default_thinking_reserve=args.number("--thinking-reserve",0,0);
            cfg.default_loop_guard=args.values.contains("--loop-guard");
            cfg.default_enable_thinking=!args.values.contains("--no-thinking");
            OpenAIServer server(engine,tok,scheduler,cfg);
            std::signal(SIGINT,interrupt); std::signal(SIGTERM,interrupt);
            std::jthread watcher([&](std::stop_token stop) {
                while (!stop.stop_requested() && !interrupted) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (interrupted) server.stop();
            });
            if (!server.run(err)) throw std::runtime_error(err);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "voltron: " << e.what() << '\n'; return 1;
    }
}

