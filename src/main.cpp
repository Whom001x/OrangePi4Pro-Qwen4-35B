#include "qwen4_engine.hpp"
#include "hetero.hpp"
#include "lanes.hpp"
#include "rankpack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <cxxabi.h>
#include <dlfcn.h>
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>

static volatile sig_atomic_t g_cancel_gen = 0;
static void sigusr1_cancel_handler(int) { g_cancel_gen = 1; }

static constexpr size_t kProfCap = 262144;
static uintptr_t g_prof_pcs[kProfCap];
static std::atomic<size_t> g_prof_cnt{0};

static void sigprof_handler(int, siginfo_t*, void* uctx) {
    size_t idx = g_prof_cnt.fetch_add(1, std::memory_order_relaxed);
    if (idx < kProfCap) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
#ifdef __aarch64__
        g_prof_pcs[idx] = static_cast<uintptr_t>(uc->uc_mcontext.pc);
#else
        g_prof_pcs[idx] = 0;
#endif
    }
}

static void start_sigprof() {
    g_prof_cnt.store(0, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_sigaction = sigprof_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, nullptr);
    struct itimerval it{};
    it.it_interval.tv_usec = 1003; // ~997 Hz
    it.it_value.tv_usec = 1003;
    setitimer(ITIMER_PROF, &it, nullptr);
}

static void stop_and_dump_sigprof() {
    struct itimerval it{};
    setitimer(ITIMER_PROF, &it, nullptr);
    size_t n = std::min(g_prof_cnt.load(std::memory_order_relaxed), kProfCap);
    if (n == 0) return;
    std::unordered_map<std::string, size_t> counts;
    for (size_t i = 0; i < n; ++i) {
        Dl_info info{};
        std::string name = "[unknown]";
        if (dladdr(reinterpret_cast<void*>(g_prof_pcs[i]), &info) && info.dli_sname) {
            int status = 0;
            char* dem = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
            name = (status == 0 && dem) ? std::string(dem) : std::string(info.dli_sname);
            if (dem) std::free(dem);
        } else if (info.dli_fname) {
            name = std::string(info.dli_fname) + " (unexported)";
        }
        counts[name] += 1;
    }
    std::vector<std::pair<size_t, std::string>> sorted;
    sorted.reserve(counts.size());
    for (const auto& kv : counts) sorted.push_back({kv.second, kv.first});
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::fprintf(stderr, "\n=== SIGPROF 997Hz PC-SAMPLE HOTSPOTS (%zu total samples across 8 cores) ===\n", n);
    size_t top_n = std::min<size_t>(15, sorted.size());
    for (size_t i = 0; i < top_n; ++i) {
        double pct = 100.0 * static_cast<double>(sorted[i].first) / static_cast<double>(n);
        std::fprintf(stderr, "  #%2zu  %5.1f%% (%5zu)  %s\n", i + 1, pct, sorted[i].first, sorted[i].second.c_str());
    }
}
#endif

static double read_rss_mib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %ld", &kb);
            return static_cast<double>(kb) / 1024.0;
        }
    }
    return 0.0;
}

static double read_hwm_mib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmHWM: %ld", &kb);
            return static_cast<double>(kb) / 1024.0;
        }
    }
    return 0.0;
}

int main(int argc, char** argv) {
    std::string mode = "run";
    const char* home = std::getenv("HOME");
    std::string model_dir = std::string(home ? home : ".") + "/qwen4-3.5gb";
    std::string mtp_dir = "";
    std::string optane_dir = "/mnt/optane";
    std::string router_mode = "stock";
    std::string prompt_ids_str = "9707"; // "Hello" fallback
    int num_threads = 8;
    int max_tokens = 32;
    int max_seq = 2048;
    int draft_steps = 3;
    float draft_slack = 0.f;
    int mtp_max_bucket = 10;
    int prefill_batch = 4;
    int verify_top_k = 0;
    float verify_min_prob = 0.0f;
    int verify_min_k = 4;
    bool verify_keep_cached = true;
    size_t cold_cache_mb = 256;
    size_t ple_ram_mb = 16;
    size_t kv_cache_mb = 96;
    size_t kv_pool_pages = 0;
    std::string kv_swap_path = "/mnt/optane/lamq_kv_swap.bin";
    int indexer_budget = 0;
    bool fast_f16 = false;
    bool use_sdot = true;
    bool profile = false;
    bool daemon_mode = false;
    float temperature = 0.0f;
    int top_k = 40;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench-synth") mode = "bench_synth";
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--profile") profile = true;
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--mtp-dir" && i + 1 < argc) mtp_dir = argv[++i];
        else if (a == "--optane-dir" && i + 1 < argc) optane_dir = argv[++i];
        else if (a == "--router-mode" && i + 1 < argc) router_mode = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (a == "--draft-steps" && i + 1 < argc) draft_steps = std::atoi(argv[++i]);
        else if (a == "--draft-slack" && i + 1 < argc) draft_slack = std::strtof(argv[++i], nullptr);
        else if (a == "--mtp-max-bucket" && i + 1 < argc) mtp_max_bucket = std::atoi(argv[++i]);
        else if (a == "--prefill-batch" && i + 1 < argc) prefill_batch = std::atoi(argv[++i]);
        else if (a == "--verify-top-k" && i + 1 < argc) verify_top_k = std::atoi(argv[++i]);
        else if (a == "--verify-min-prob" && i + 1 < argc) verify_min_prob = std::strtof(argv[++i], nullptr);
        else if (a == "--verify-min-k" && i + 1 < argc) verify_min_k = std::atoi(argv[++i]);
        else if (a == "--verify-keep-cached" && i + 1 < argc) verify_keep_cached = (std::atoi(argv[++i]) != 0);
        else if (a == "--cold-cache-mb" && i + 1 < argc) cold_cache_mb = std::stoull(argv[++i]);
        else if (a == "--ple-ram-mb" && i + 1 < argc) ple_ram_mb = std::stoull(argv[++i]);
        else if (a == "--kv-cache-mb" && i + 1 < argc) kv_cache_mb = std::stoull(argv[++i]);
        else if (a == "--kv-pool-pages" && i + 1 < argc) kv_pool_pages = std::stoull(argv[++i]);
        else if (a == "--kv-swap-path" && i + 1 < argc) kv_swap_path = argv[++i];
        else if (a == "--indexer-budget" && i + 1 < argc) indexer_budget = std::atoi(argv[++i]);
        else if (a == "--fast-f16" && i + 1 < argc) fast_f16 = (std::atoi(argv[++i]) != 0);
        else if (a == "--sdot" && i + 1 < argc) use_sdot = (std::atoi(argv[++i]) != 0);
        else if (a == "--temp" && i + 1 < argc) temperature = std::strtof(argv[++i], nullptr);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
    }

    if (mode == "bench_synth") {
        std::printf("=== Orange Pi 4 Pro + Optane 1:1 Synthetic 40-Layer Benchmark ===\n");
        for (const char* rm : {"stock", "balanced", "fast"}) {
            lamq::Qwen4Engine::run_synthetic_optane_benchmark(optane_dir, num_threads, fast_f16, use_sdot, rm);
        }
        std::printf("Peak RSS (VmHWM): %.1f MiB\n", read_hwm_mib());
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[lamq-opi] Loading %s (router=%s, threads=%d, max_seq=%d, cold_lru=%zuMB, kv_pool=%zuMB, ple_pin=%zuMB, sdot=%d)...\n",
                 model_dir.c_str(), router_mode.c_str(), num_threads, max_seq, cold_cache_mb, kv_cache_mb, ple_ram_mb, use_sdot ? 1 : 0);

    lamq::Qwen4Engine engine(model_dir, router_mode, num_threads, cold_cache_mb, ple_ram_mb,
                             fast_f16, use_sdot, max_seq, kv_cache_mb, kv_swap_path, kv_pool_pages);
    if (verify_top_k > 0) {
        engine.set_verify_top_k(verify_top_k);
    }
    if (indexer_budget > 0) {
        engine.set_indexer_budget(indexer_budget);
    }
    engine.set_draft_slack(draft_slack);
    engine.set_verify_min_prob(verify_min_prob);
    engine.set_verify_min_k(verify_min_k);
    engine.set_verify_keep_cached(verify_keep_cached);
    if (!mtp_dir.empty()) {
        engine.load_mtp(mtp_dir);
    }
    auto t1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();
    const auto* kvs_init = engine.kv_store();
    std::fprintf(stderr, "[lamq-opi] Loaded in %.2fs (mtp=%s, max_seq=%d, budget=%d, kv_slots=%d[%s], draft_steps=%d, topk=%d, mp=%.3f) | RSS=%.1f MiB | HWM=%.1f MiB\n",
                 load_s, engine.has_mtp() ? "ON" : "OFF", max_seq, engine.config().indexer_budget,
                 kvs_init ? kvs_init->num_slots() : 0, (kvs_init && kvs_init->has_swap()) ? "Optane" : "RAM",
                 draft_steps, engine.verify_top_k(), engine.verify_min_prob(),
                 read_rss_mib(), read_hwm_mib());

    // ========================================================================
    // Round 7: Persistent Daemon Mode (--daemon)
    //   Preserves 384MB warm 2-Hit LRU + exact incremental multi-turn KV/GDN/PLE/MTP!
    //   Protocol (line-oriented stdin -> stdout):
    //     PING                       -> PONG
    //     RESET                      -> OK RESET
    //     CONFIG k=v ...             -> OK CONFIG ...
    //     GEN <max_tok> <csv_ids>    -> PREFILL ... / TOK:<id>* / DONE ...
    //     QUIT                       -> exit(0)
    // ========================================================================
    if (daemon_mode) {
#ifdef __linux__
        struct sigaction sa_c{};
        sa_c.sa_handler = sigusr1_cancel_handler;
        sa_c.sa_flags = SA_RESTART;
        sigemptyset(&sa_c.sa_mask);
        sigaction(SIGUSR1, &sa_c, nullptr);
#endif
        std::vector<int> cached_tokens;
        uint64_t rng = 0xCAFEBABE12345678ULL;
        std::printf("READY rss=%.1f mtp=%d router=%s draft_steps=%d verify_top_k=%d cold_lru=%zu threads=%d max_seq=%d kv_slots=%d kv_swap=%d accel=%d plan=%d\n",
                    read_rss_mib(), engine.has_mtp() ? 1 : 0, router_mode.c_str(),
                    draft_steps, engine.verify_top_k(), cold_cache_mb, num_threads,
                    max_seq, kvs_init ? kvs_init->num_slots() : 0, (kvs_init && kvs_init->has_swap()) ? 1 : 0, lamq::fusion_mode(),lamq::lanes.mask());
        std::fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) continue;

            if (line == "PING") {
                std::printf("PONG\n");
                std::fflush(stdout);
                continue;
            }
            if (line == "QUIT") {
                break;
            }
            if (line == "RESET") {
                engine.reset_state();
                cached_tokens.clear();
                std::printf("OK RESET rss=%.1f\n", read_rss_mib());
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("CONFIG ", 0) == 0) {
                std::istringstream iss(line.substr(7));
                std::string kv;
                bool reset_kv = false;
                while (iss >> kv) {
                    auto eq = kv.find('=');
                    if (eq == std::string::npos) continue;
                    std::string k = kv.substr(0, eq);
                    std::string v = kv.substr(eq + 1);
                    if (k == "router_mode" && v != router_mode) {
                        router_mode = v;
                        engine.set_router_mode(router_mode);
                        reset_kv = true;
                    } else if (k == "draft_steps") {
                        draft_steps = std::atoi(v.c_str());
                    } else if (k == "draft_slack") {
                        float old = engine.draft_slack();
                        engine.set_draft_slack(std::strtof(v.c_str(), nullptr));
                        reset_kv |= old != engine.draft_slack();
                    } else if (k == "verify_top_k") {
                        verify_top_k = std::atoi(v.c_str());
                        reset_kv |= verify_top_k != engine.verify_top_k();
                        engine.set_verify_top_k(verify_top_k);
                    } else if (k == "verify_min_prob") {
                        verify_min_prob = std::strtof(v.c_str(), nullptr);
                        reset_kv |= verify_min_prob != engine.verify_min_prob();
                        engine.set_verify_min_prob(verify_min_prob);
                    } else if (k == "verify_min_k") {
                        verify_min_k = std::atoi(v.c_str());
                        reset_kv |= verify_min_k != engine.verify_min_k();
                        engine.set_verify_min_k(verify_min_k);
                    } else if (k == "verify_keep_cached") {
                        verify_keep_cached = (std::atoi(v.c_str()) != 0);
                        reset_kv |= verify_keep_cached != engine.verify_keep_cached();
                        engine.set_verify_keep_cached(verify_keep_cached);
                    } else if (k == "mtp_max_bucket") {
                        mtp_max_bucket = std::atoi(v.c_str());
                    } else if (k == "prefill_batch") {
                        prefill_batch = std::max(1, std::atoi(v.c_str()));
                    } else if (k == "temp") {
                        temperature = std::strtof(v.c_str(), nullptr);
                    } else if (k == "top_k") {
                        top_k = std::atoi(v.c_str());
                    }
                }
                if (reset_kv) {
                    engine.reset_state();
                    cached_tokens.clear();
                }
                std::printf("OK CONFIG router=%s draft_steps=%d verify_top_k=%d min_prob=%.3f min_k=%d keep_cached=%d mtp_max_bk=%d cached=%zu\n",
                            router_mode.c_str(), draft_steps, engine.verify_top_k(),
                            engine.verify_min_prob(), engine.verify_min_k(), engine.verify_keep_cached() ? 1 : 0,
                            mtp_max_bucket, cached_tokens.size());
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("GEN ", 0) == 0) {
                g_cancel_gen = 0;
                std::istringstream iss(line.substr(4));
                int req_max_tok = max_tokens;
                std::string ids_csv;
                iss >> req_max_tok >> ids_csv;
                if (req_max_tok < 1) req_max_tok = 1;

                std::vector<int> full_ids;
                std::stringstream ss_ids(ids_csv);
                std::string tok_s;
                while (std::getline(ss_ids, tok_s, ',')) {
                    if (!tok_s.empty()) full_ids.push_back(std::stoi(tok_s));
                }
                if (full_ids.empty()) full_ids.push_back(9707);

                // Exact prefix-cache match check (reuses KV/GDN/PLE/MTP across turns!)
                bool prefix_ok = !cached_tokens.empty()
                                 && full_ids.size() > cached_tokens.size()
                                 && (static_cast<int>(full_ids.size()) + req_max_tok + 8 < max_seq);
                if (prefix_ok) {
                    for (size_t i = 0; i < cached_tokens.size(); ++i) {
                        if (full_ids[i] != cached_tokens[i]) {
                            prefix_ok = false;
                            break;
                        }
                    }
                }

                int reused = 0;
                std::vector<int> delta_ids;
                if (prefix_ok) {
                    reused = static_cast<int>(cached_tokens.size());
                    delta_ids.assign(full_ids.begin() + reused, full_ids.end());
                } else {
                    if (!cached_tokens.empty() || engine.seen_tokens() > 0) {
                        engine.reset_state();
                        cached_tokens.clear();
                    }
                    delta_ids = full_ids;
                }

                auto f0=lamq::fusion_stats(); auto p0=lamq::lanes.calls; auto m0=lamq::rankpack::memo.count;
                int wide_rounds=0,peak_draft=0; double draft_ms=0, verify_ms=0,moe_ms=0,dense_ms=0,head_ms=0,io_wait_ms=0;
                auto tp0 = std::chrono::steady_clock::now();
                lamq::StepTiming st{};
                int next_id = engine.prefill_and_sample(delta_ids, prefill_batch, temperature, top_k, &rng, &st);
                cached_tokens.insert(cached_tokens.end(), delta_ids.begin(), delta_ids.end());
                double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                double prefill_tok_s = static_cast<double>(delta_ids.size()) * 1000.0 / std::max(0.1, prefill_ms);

                std::printf("PREFILL reused=%d delta=%zu ms=%.1f tok_s=%.2f rss=%.1f\n",
                            reused, delta_ids.size(), prefill_ms, prefill_tok_s, read_rss_mib());
                std::printf("TOK:%d\n", next_id);
                std::fflush(stdout);

                int generated = 1;
                int dec_tokens = 0, rounds = 0, total_matched = 0, total_drafted = 0, total_relaxed = 0;
                double total_dec_ms = 0.0;
                uint64_t total_cold_bytes = 0;
                const bool use_spec = engine.has_mtp() && draft_steps > 0 && temperature <= 1e-5f;

                while (generated < req_max_tok && !engine.is_stop_token(next_id) && !g_cancel_gen) {
                    int max_rem_seq = max_seq - static_cast<int>(cached_tokens.size()) - 4;
                    if (max_rem_seq <= 0) break;
                    int rem = std::min(req_max_tok - generated, max_rem_seq);
                    if (!use_spec || rem <= 1) {
                        auto ts0 = std::chrono::steady_clock::now();
                        int new_id = engine.step_and_sync_mtp(next_id, temperature, top_k, &rng, &st);
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        cached_tokens.push_back(next_id);
                        next_id = new_id;
                        total_dec_ms += dt;
                        total_cold_bytes += st.cold_bytes_read;
                        ++dec_tokens;
                        ++generated;
                        std::printf("TOK:%d\n", next_id);
                        std::fflush(stdout);
                        continue;
                    }
                    int eff_k = std::min(draft_steps, rem - 1);
                    lamq::SpecRoundStats rs{};
                    auto tr0 = std::chrono::steady_clock::now();
                    auto accepted = engine.speculative_round(next_id, eff_k, mtp_max_bucket, rem, &rs, &cached_tokens);
                    double r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

                    // Commit verify_ids[0 .. n_keep-1] into cached_tokens (exact invariant!)
                    cached_tokens.push_back(next_id);
                    for (size_t i = 0; i + 1 < accepted.size(); ++i) {
                        cached_tokens.push_back(accepted[i]);
                    }
                    next_id = accepted.back();

                    for (int tid : accepted) {
                        std::printf("TOK:%d\n", tid);
                        ++generated;
                        ++dec_tokens;
                    }
                    std::fflush(stdout);

                    ++rounds;
                    total_dec_ms += r_ms;
                    wide_rounds+=(rs.n_drafted>5);peak_draft=std::max(peak_draft,rs.n_drafted);
                    draft_ms+=rs.draft_ms;verify_ms+=rs.verify_ms;
                    moe_ms+=rs.verify_timing.moe_total_ms;dense_ms+=rs.verify_timing.attn_hc_ms;
                    head_ms+=rs.verify_timing.head_ms;io_wait_ms+=rs.verify_timing.moe_io_wait_ms;
                    total_cold_bytes += rs.verify_timing.cold_bytes_read;
                    total_matched += rs.n_matched;
                    total_relaxed += rs.n_relaxed;
                    total_drafted += rs.n_drafted;
                }

                double dec_tok_s = (dec_tokens > 0 && total_dec_ms > 0.0)
                                   ? (static_cast<double>(dec_tokens) * 1000.0 / total_dec_ms) : 0.0;
                double accept_pct = (total_drafted > 0)
                                    ? (100.0 * static_cast<double>(total_matched) / total_drafted) : 0.0;
                double cold_mb_tok = (dec_tokens > 0)
                                     ? (static_cast<double>(total_cold_bytes) / dec_tokens / 1e6) : 0.0;
                const auto* kvs = engine.kv_store();
                auto f1=lamq::fusion_stats(); auto p1=lamq::lanes.calls; auto m1=lamq::rankpack::memo.count;
                std::printf("DONE tokens=%d rounds=%d tok_s=%.2f accept=%.1f relaxed=%d drafted=%d prefill_ms=%.1f prefill_tok_s=%.2f reused=%d delta=%zu cold_mb_tok=%.1f rss=%.1f cached=%zu cancelled=%d kv_used=%d kv_slots=%d kv_hits=%llu kv_misses=%llu kv_written=%llu kv_io_ms=%.1f gpu_calls=%d npu_calls=%d npu_z=%d fc_fallback=%d accel=%d plan=%d gpu_hint=%d npu_shared=%d lane_retry=%d hint_ms=%.3f shared_ms=%.3f hint_reads=%llu hint_hits=%llu npu_trunk=%d trunk_wait_ms=%.3f pack_hits=%llu pack_made=%llu pack_eligible=%llu wide_rounds=%d peak_draft=%d draft_ms=%.2f verify_ms=%.2f moe_ms=%.2f dense_ms=%.2f head_ms=%.2f expert_wait_ms=%.2f\n",
                            dec_tokens, rounds, dec_tok_s, accept_pct, total_relaxed, total_drafted, prefill_ms, prefill_tok_s,
                            reused, delta_ids.size(), cold_mb_tok, read_hwm_mib(), cached_tokens.size(),
                            g_cancel_gen ? 1 : 0,
                            kvs ? kvs->used_slots() : 0,
                            kvs ? kvs->num_slots() : 0,
                            static_cast<unsigned long long>(kvs ? kvs->page_hits : 0),
                            static_cast<unsigned long long>(kvs ? kvs->page_misses : 0),
                            static_cast<unsigned long long>(kvs ? kvs->pages_written : 0),
                            kvs ? kvs->io_wait_ms : 0.0, f1.gpu-f0.gpu,f1.npu-f0.npu,f1.z-f0.z,f1.retry-f0.retry,lamq::fusion_mode(),lamq::lanes.mask(),
                            p1.router-p0.router,p1.gate-p0.gate,p1.fallback-p0.fallback,
                            p1.wait_router-p0.wait_router,p1.wait_gate-p0.wait_gate,
                            static_cast<unsigned long long>(p1.predicted-p0.predicted),
                            static_cast<unsigned long long>(p1.useful-p0.useful),p1.trunk-p0.trunk,p1.wait_trunk-p0.wait_trunk,
                            m1.hits-m0.hits,m1.builds-m0.builds,m1.rows-m0.rows,wide_rounds,peak_draft,draft_ms,verify_ms,moe_ms,dense_ms,head_ms,io_wait_ms);
                std::fflush(stdout);
                continue;
            }
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
        }
        return 0;
    }

    // Parse comma-separated prompt token IDs
    std::vector<int> prompt_ids;
    std::stringstream ss(prompt_ids_str);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
    }
    if (prompt_ids.empty()) prompt_ids.push_back(9707);

    // Batched Prefill (automatically syncs MTP cache if loaded)
    auto tp0 = std::chrono::steady_clock::now();
    lamq::StepTiming st{};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    int next_id = engine.prefill_and_sample(prompt_ids, prefill_batch, temperature, top_k, &rng, &st);
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    std::fprintf(stderr, "[lamq-opi] Prefill %zu tokens (batch=%d) in %.1f ms (%.2f tok/s) | RSS=%.1f MiB\n",
                 prompt_ids.size(), prefill_batch, prefill_ms,
                 static_cast<double>(prompt_ids.size()) * 1000.0 / prefill_ms, read_rss_mib());

    std::printf("TOK:%d\n", next_id);
    std::fflush(stdout);
    int generated = 1;

    if (engine.has_mtp() && draft_steps > 0 && temperature <= 1e-5f) {
        if (profile) {
            engine.set_profile(true);
#ifdef __linux__
            start_sigprof();
#endif
        }
        double total_dec_ms = 0.0, sum_draft_ms = 0.0, sum_verify_ms = 0.0, sum_sync_ms = 0.0;
        double sum_dense_ms = 0.0, sum_moe_ms = 0.0, sum_io_ms = 0.0, sum_head_ms = 0.0;
        uint64_t total_cold_bytes = 0;
        uint64_t total_k_sum = 0, total_k_cnt = 0;
        int dec_tokens = 0, rounds = 0, total_matched = 0, total_drafted = 0;
        int total_hot = 0, total_lru = 0, total_cold = 0;

        while (generated < max_tokens && !engine.is_stop_token(next_id)) {
            int rem = max_tokens - generated;
            if (rem < draft_steps) {
                auto ts0 = std::chrono::steady_clock::now();
                engine.step(next_id, true, &st);
                next_id = engine.sample_next(temperature, top_k, &rng);
                double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                total_dec_ms += dt;
                ++dec_tokens;
                ++generated;
                std::printf("TOK:%d\n", next_id);
                std::fflush(stdout);
                if (engine.is_stop_token(next_id)) break;
                continue;
            }
            lamq::SpecRoundStats rs{};
            auto tr0 = std::chrono::steady_clock::now();
            auto accepted = engine.speculative_round(next_id, draft_steps, mtp_max_bucket, rem, &rs);
            double r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

            int emitted_this = 0;
            bool hit_eos = false;
            for (int tid : accepted) {
                std::printf("TOK:%d\n", tid);
                ++emitted_this;
                ++generated;
                ++dec_tokens;
                next_id = tid;
                if (engine.is_stop_token(tid) || generated >= max_tokens) {
                    hit_eos = true;
                    break;
                }
            }
            std::fflush(stdout);

            ++rounds;
            total_dec_ms += r_ms;
            sum_draft_ms += rs.draft_ms;
            sum_verify_ms += rs.verify_ms;
            sum_sync_ms += rs.rollback_sync_ms;
            sum_dense_ms += rs.verify_timing.attn_hc_ms + rs.verify_timing.embed_ple_ms;
            sum_moe_ms += rs.verify_timing.moe_total_ms;
            sum_io_ms += rs.verify_timing.moe_io_wait_ms;
            sum_head_ms += rs.verify_timing.head_ms;
            total_cold_bytes += rs.verify_timing.cold_bytes_read;
            total_matched += rs.n_matched;
            total_drafted += rs.n_drafted;
            total_hot += rs.verify_timing.hot_experts_hit;
            total_lru += rs.verify_timing.lru_experts_hit;
            total_cold += rs.verify_timing.cold_experts_read;
            total_k_sum += rs.verify_timing.active_k_sum;
            total_k_cnt += rs.verify_timing.active_k_cnt;

            std::fprintf(stderr,
                         "  round %2d: +%d tok (match=%d/%d) | %.1f ms (%.2f tok/s) | draft=%.1f ver=%.1f[d=%.1f m=%.1f(io=%.1f) h=%.1f] sync=%.1f | exp[h=%d l=%d c=%d](%.1fMB) | RSS=%.0fMiB\n",
                         rounds, emitted_this, rs.n_matched, rs.n_drafted, r_ms,
                         static_cast<double>(emitted_this) * 1000.0 / r_ms,
                         rs.draft_ms, rs.verify_ms,
                         rs.verify_timing.attn_hc_ms + rs.verify_timing.embed_ple_ms,
                         rs.verify_timing.moe_total_ms, rs.verify_timing.moe_io_wait_ms,
                         rs.verify_timing.head_ms, rs.rollback_sync_ms,
                         rs.verify_timing.hot_experts_hit, rs.verify_timing.lru_experts_hit,
                         rs.verify_timing.cold_experts_read,
                         static_cast<double>(rs.verify_timing.cold_bytes_read) / 1e6, read_rss_mib());
            if (hit_eos) break;
        }

        if (dec_tokens > 0 && rounds > 0) {
            double tok_s = static_cast<double>(dec_tokens) * 1000.0 / total_dec_ms;
            double avg_r_ms = total_dec_ms / rounds;
            double avg_eff_k = total_k_cnt ? (static_cast<double>(total_k_sum) / static_cast<double>(total_k_cnt)) : engine.verify_top_k();
            std::fprintf(stderr, "\n=== SPECULATIVE DECODE SUMMARY (%d tokens in %d rounds, router=%s, K=%d, bk<=%d, topk=%d, min_prob=%.3f, avg_k=%.2f) ===\n",
                         dec_tokens, rounds, router_mode.c_str(), draft_steps, mtp_max_bucket,
                         engine.verify_top_k(), engine.verify_min_prob(), avg_eff_k);
            std::fprintf(stderr, "  Speed: %.2f tok/s (%.1f ms/tok) | Avg tok/round: %.2f | Draft accept: %.1f%% (%d/%d)\n",
                         tok_s, total_dec_ms / dec_tokens,
                         static_cast<double>(dec_tokens) / rounds,
                         100.0 * static_cast<double>(total_matched) / std::max(1, total_drafted),
                         total_matched, total_drafted);
            std::fprintf(stderr, "  Per-round (%.1f ms): Draft=%.1f ms | Verify=%.1f ms [Dense=%.1f MoE=%.1f(IO=%.1f) Head=%.1f] | Rollback+Sync=%.1f ms\n",
                         avg_r_ms, sum_draft_ms / rounds, sum_verify_ms / rounds,
                         sum_dense_ms / rounds, sum_moe_ms / rounds, sum_io_ms / rounds, sum_head_ms / rounds,
                         sum_sync_ms / rounds);
            std::fprintf(stderr, "  Experts/round: hot=%.1f, lru=%.1f, cold_disk=%.1f | 2-Hit: admitted=%llu bypassed=%llu\n",
                         static_cast<double>(total_hot) / rounds,
                         static_cast<double>(total_lru) / rounds,
                         static_cast<double>(total_cold) / rounds,
                         static_cast<unsigned long long>(engine.cold_store() ? engine.cold_store()->lru_admitted : 0),
                         static_cast<unsigned long long>(engine.cold_store() ? engine.cold_store()->lru_bypassed : 0));
            std::fprintf(stderr, "  Optane cold read: %.1f MB/tok (%.1f MB/round) | Peak RSS=%.1f MiB\n",
                         static_cast<double>(total_cold_bytes) / dec_tokens / 1e6,
                         static_cast<double>(total_cold_bytes) / rounds / 1e6,
                         read_hwm_mib());
            if (const auto* kvs = engine.kv_store()) {
                std::fprintf(stderr, "  KV Tiered Pool: %d/%d pages (%.1f MiB, swap=%s) | hits=%llu misses=%llu written=%llu (read=%.2fMB, wr=%.2fMB, io_wait=%.1fms)\n",
                             kvs->used_slots(), kvs->num_slots(),
                             static_cast<double>(kvs->ram_pool_bytes()) / (1024.0 * 1024.0),
                             kvs->has_swap() ? "Optane" : "RAM",
                             static_cast<unsigned long long>(kvs->page_hits),
                             static_cast<unsigned long long>(kvs->page_misses),
                             static_cast<unsigned long long>(kvs->pages_written),
                             static_cast<double>(kvs->bytes_read) / 1e6,
                             static_cast<double>(kvs->bytes_written) / 1e6,
                             kvs->io_wait_ms);
            }
            if (profile) {
#ifdef __linux__
                stop_and_dump_sigprof();
#endif
                engine.dump_profile(rounds);
            }
        }
    } else {
        double dec_ms_sum = 0.0, dec_dense_sum = 0.0, dec_moe_sum = 0.0, dec_io_sum = 0.0, dec_head_sum = 0.0;
        int dec_count = 0;
        uint64_t total_cold_bytes = 0;
        int total_hot = 0, total_lru = 0, total_cold = 0;

        for (int step_i = 1; step_i < max_tokens; ++step_i) {
            if (engine.is_stop_token(next_id)) break;
            engine.step(next_id, true, &st);
            next_id = engine.sample_next(temperature, top_k, &rng);
            std::printf("TOK:%d\n", next_id);
            std::fflush(stdout);

            dec_ms_sum += st.total_ms;
            dec_dense_sum += st.attn_hc_ms + st.embed_ple_ms;
            dec_moe_sum += st.moe_total_ms;
            dec_io_sum += st.moe_io_wait_ms;
            dec_head_sum += st.head_ms;
            total_cold_bytes += st.cold_bytes_read;
            total_hot += st.hot_experts_hit;
            total_lru += st.lru_experts_hit;
            total_cold += st.cold_experts_read;
            ++dec_count;

            std::fprintf(stderr, "  step %2d: tok=%6d | %.1f ms (%.2f tok/s) | dense=%.1f moe=%.1f(io_wait=%.1f) head=%.1f | hot=%d lru=%d cold=%d (%.1f MB) | RSS=%.0fMiB\n",
                         step_i, next_id, st.total_ms, 1000.0 / st.total_ms,
                         st.attn_hc_ms + st.embed_ple_ms, st.moe_total_ms, st.moe_io_wait_ms, st.head_ms,
                         st.hot_experts_hit, st.lru_experts_hit, st.cold_experts_read,
                         static_cast<double>(st.cold_bytes_read) / 1e6, read_rss_mib());
        }

        if (dec_count > 0) {
            double avg = dec_ms_sum / dec_count;
            std::fprintf(stderr, "\n=== DECODE SUMMARY (%d tokens, router=%s, sdot=%d, fast_f16=%d) ===\n",
                         dec_count, router_mode.c_str(), use_sdot ? 1 : 0, fast_f16 ? 1 : 0);
            std::fprintf(stderr, "  Speed: %.2f tok/s (%.1f ms/tok)\n", 1000.0 / avg, avg);
            std::fprintf(stderr, "  Breakdown: Dense+Attn+GDN=%.1f ms | MoE=%.1f ms (exposed Optane I/O=%.1f ms) | LMHead=%.1f ms\n",
                         dec_dense_sum / dec_count, dec_moe_sum / dec_count, dec_io_sum / dec_count, dec_head_sum / dec_count);
            std::fprintf(stderr, "  Experts/tok: hot=%.1f, lru=%.1f, cold_disk=%.1f (%.1f MB/tok) | Peak RSS=%.1f MiB\n",
                         static_cast<double>(total_hot) / dec_count,
                         static_cast<double>(total_lru) / dec_count,
                         static_cast<double>(total_cold) / dec_count,
                         static_cast<double>(total_cold_bytes) / dec_count / 1e6,
                         read_hwm_mib());
        }
    }
    return 0;
}
