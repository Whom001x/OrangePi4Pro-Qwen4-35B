#include "direct_io.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace lamq {

static inline size_t align_up_4k(size_t v) {
    return (v + 4095ULL) & ~4095ULL;
}

static inline uint64_t align_down_4k(uint64_t v) {
    return v & ~4095ULL;
}

static void pread_direct_exact(int fd, uint8_t* aligned_buf, size_t buf_cap,
                               uint64_t offset, size_t len, uint8_t* out) {
    uint64_t a_off = align_down_4k(offset);
    size_t head_skip = static_cast<size_t>(offset - a_off);
    size_t read_len = align_up_4k(head_skip + len);
    if (read_len > buf_cap) {
        throw std::runtime_error("pread_direct_exact buffer too small");
    }
    ssize_t got = ::pread(fd, aligned_buf, read_len, static_cast<off_t>(a_off));
    if (got < static_cast<ssize_t>(head_skip + len)) {
        throw std::runtime_error("short O_DIRECT pread");
    }
    std::memcpy(out, aligned_buf + head_skip, len);
}

// ============================================================================
// DirectColdStore (O_DIRECT + io_uring + Bounded LRU)
// ============================================================================
DirectColdStore::DirectColdStore(const std::string& model_dir,
                                 int num_layers,
                                 size_t max_cache_bytes,
                                 int max_inflight)
    : num_layers_(num_layers),
      max_inflight_(max_inflight),
      max_cache_bytes_(max_cache_bytes) {

    fds_.assign(num_layers_, -1);
    index_.resize(num_layers_);

    size_t max_aligned = 4096;
    for (int li = 0; li < num_layers_; ++li) {
        char meta_name[64];
        std::snprintf(meta_name, sizeof(meta_name), "/layer_%02d_meta.json", li);
        std::ifstream mf(model_dir + meta_name);
        if (!mf.is_open()) {
            throw std::runtime_error("Cannot open " + model_dir + meta_name);
        }
        auto j = nlohmann::json::parse(mf);
        if (!j.contains("experts")) continue;
        const auto& exp = j["experts"];
        if (!exp.contains("cold_file") || exp["cold_file"].is_null()) continue;

        std::string cpath = model_dir + "/" + exp["cold_file"].get<std::string>();
        int fd = ::open(cpath.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) {
            fd = ::open(cpath.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open cold bin: " + cpath);
        }
        fds_[li] = fd;

        if (exp.contains("cold_index") && exp["cold_index"].is_object()) {
            for (auto it = exp["cold_index"].begin(); it != exp["cold_index"].end(); ++it) {
                ColdExpertEntry e;
                e.expert_id = std::stoi(it.key());
                const auto& v = it.value();
                e.gu_fmt = parse_fmt(v.at("gu_fmt").get<std::string>().c_str());
                e.dn_fmt = parse_fmt(v.at("dn_fmt").get<std::string>().c_str());
                e.file_offset = v.at("offset").get<uint64_t>();
                e.nbytes = v.at("nbytes").get<uint32_t>();
                e.aligned_nbytes = static_cast<uint32_t>(align_up_4k(e.nbytes));
                if (e.aligned_nbytes > max_aligned) max_aligned = e.aligned_nbytes;

                size_t pos = 0;
                for (const auto& part : v.at("parts")) {
                    std::string side = part.at("side").get<std::string>();
                    std::string name = part.at("name").get<std::string>();
                    size_t nb = part.at("nbytes").get<size_t>();
                    if (side == "gu") {
                        if (name == "codes") e.gu_codes_off = pos;
                        else if (name == "scales") e.gu_scales_off = pos;
                    } else if (side == "dn") {
                        if (name == "codes") e.dn_codes_off = pos;
                        else if (name == "scales") e.dn_scales_off = pos;
                        else if (name == "s_in_bits") { e.dn_sin_off = pos; e.has_dn_sin = true; }
                    }
                    pos += nb;
                }
                index_[li].emplace(e.expert_id, e);
            }
        }
    }

    slot_bytes_ = align_up_4k(max_aligned);
    slots_.reserve(max_inflight_);
    spares_.reserve(3 * max_inflight_);
    if (::io_uring_queue_init(static_cast<unsigned>(max_inflight_ * 2), &ring_, 0) < 0) {
        throw std::runtime_error("io_uring_queue_init failed in DirectColdStore");
    }
    seen_count_.assign(static_cast<size_t>(num_layers_) * 256, 0);
    popularity_.resize(seen_count_.size());
    spare_budget_=slot_bytes_*max_inflight_;
    inflight_.reserve(static_cast<size_t>(max_inflight_));
    completed_idx_.assign(static_cast<size_t>(max_inflight_) + 4, 0);
    completed_res_.assign(static_cast<size_t>(max_inflight_) + 4, 0);
    io_thread_ = std::thread([this]() { io_thread_loop(); });
}

DirectColdStore::~DirectColdStore() {
    if (io_thread_.joinable()) {
        io_stop_.store(true, std::memory_order_seq_cst);
        wave_epoch_.fetch_add(1, std::memory_order_seq_cst);
        wave_epoch_.notify_one();
        io_thread_.join();
    }
    ::io_uring_queue_exit(&ring_);
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
}

void DirectColdStore::io_thread_loop() {
    // Round 6.1: Exclusively pin dedicated I/O thread to cpu0 (little core) so it never
    // preempts compute threads when --threads 7 (2xA76 + 5xA55 on cpu6,7,1..5).
    int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    int io_cpu = -1;
    for (int i = 0; i < ncpu; ++i) {
        int cap = 512;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpu_capacity");
        if (f.is_open()) f >> cap;
        if (cap < 800) {
            io_cpu = i;  // First little core (cpu0 on A733)
            break;
        }
    }
    if (io_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(io_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    uint64_t seen = 0;
    while (true) {
        // Pure event wait (zero spin-wait burn when idle between waves)
        uint64_t cur = wave_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            io_sleeping_.store(true, std::memory_order_seq_cst);
            cur = wave_epoch_.load(std::memory_order_seq_cst);
            if (cur == seen) {
                wave_epoch_.wait(seen, std::memory_order_acquire);
                cur = wave_epoch_.load(std::memory_order_acquire);
            }
            io_sleeping_.store(false, std::memory_order_release);
        }
        seen = cur;
        if (io_stop_.load(std::memory_order_acquire)) return;

        int n = static_cast<int>(inflight_.size());
        int submitted = 0;
        int reaped = 0;
        constexpr int kSubBatch = 8;
        constexpr int kMaxWindow = 12;

        auto push_done = [&](int inf_idx, int res) {
            int w = ready_write_.load(std::memory_order_relaxed);
            completed_idx_[w] = inf_idx;
            completed_res_[w] = res;
            ready_write_.store(w + 1, std::memory_order_seq_cst);
            if (consumer_waiting_.load(std::memory_order_seq_cst)) {
                ready_write_.notify_one();
            }
        };

        while (reaped < n) {
            int queued = 0;
            while (submitted < n && queued < kSubBatch && (submitted - reaped) < kMaxWindow) {
                const auto& m = inflight_[submitted];
                struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring_);
                uint8_t* dst = slots_[m.slot_idx].get();
                ::io_uring_prep_read(sqe, fds_[m.layer_idx], dst, m.entry->aligned_nbytes, m.entry->file_offset);
                ::io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(submitted));
                ++submitted;
                ++queued;
            }
            if (queued > 0) {
                int sub;
                do {
                    sub = ::io_uring_submit(&ring_);
                } while (sub == -EINTR);
                if (sub < 0) {
                    push_done(-1, sub);
                    break;
                }
            }

            bool must_wait = (submitted == n) || ((submitted - reaped) >= kMaxWindow);
            while (reaped < submitted) {
                struct io_uring_cqe* cqe = nullptr;
                int ret;
                do {
                    ret = must_wait ? ::io_uring_wait_cqe(&ring_, &cqe)
                                    : ::io_uring_peek_cqe(&ring_, &cqe);
                } while (ret == -EINTR);
                if (ret == -EAGAIN || !cqe) {
                    if (ret < 0 && ret != -EAGAIN) {
                        push_done(-1, ret);
                        reaped = n;
                    }
                    break;
                }
                must_wait = false;
                int inf_idx = static_cast<int>(::io_uring_cqe_get_data64(cqe));
                int res = cqe->res;
                ::io_uring_cqe_seen(&ring_, cqe);
                push_done(inf_idx, res);
                ++reaped;
            }
        }
        io_busy_.store(false, std::memory_order_release);
    }
}

bool DirectColdStore::has_cold_expert(int layer_idx, int expert_id) const {
    if (layer_idx < 0 || layer_idx >= num_layers_) return false;
    return index_[layer_idx].find(expert_id) != index_[layer_idx].end();
}

bool DirectColdStore::is_cached(int layer_idx, int expert_id) const {
    if (max_cache_bytes_ == 0) return false;
    uint64_t key = (static_cast<uint64_t>(layer_idx) << 16) | static_cast<uint64_t>(expert_id);
    return lru_map_.find(key) != lru_map_.end();
}

ColdExpertView DirectColdStore::make_view(const ColdExpertEntry& e, const uint8_t* base, float w) const {
    ColdExpertView v;
    v.expert_id = e.expert_id;
    v.router_weight = w;
    v.gu_fmt = e.gu_fmt;
    v.dn_fmt = e.dn_fmt;
    v.gu_codes  = reinterpret_cast<const uint32_t*>(base + e.gu_codes_off);
    v.gu_scales = reinterpret_cast<const uint16_t*>(base + e.gu_scales_off);
    v.dn_codes  = reinterpret_cast<const uint32_t*>(base + e.dn_codes_off);
    v.dn_scales = reinterpret_cast<const uint16_t*>(base + e.dn_scales_off);
    v.dn_sin_bits = e.has_dn_sin ? (base + e.dn_sin_off) : nullptr;
    return v;
}

DirectColdStore::Buffer DirectColdStore::acquire_buffer(size_t bytes) {
    // Seven sizes on Qwen4. Reuse exact sizes so that larger, previously
    // evicted experts never inflate the physical memory cost of small ones.
    for (size_t i = spares_.size(); i != 0; --i) {
        if (spares_[i-1].get_deleter().bytes != bytes) continue;
        std::swap(spares_[i-1], spares_.back());
        Buffer found = std::move(spares_.back());
        spares_.pop_back();
        return found;
    }
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return Buffer(static_cast<uint8_t*>(p), Unmap{bytes});
}

void DirectColdStore::begin_batch(int tokens,bool verify) {
    verify_=verify;
    // The wide prompt queue is useful for long prompts but keeping all
    // those empty DMA slots throughout decode evicts resident weights.
    spare_budget_=slot_bytes_*std::min(max_inflight_,std::max(10,4+tokens*3));
    track_=!std::getenv("LAMQ_LRU_ONLY") && max_cache_bytes_>0;
    if(track_)for(float& v:popularity_)v*=0.78f;
}

void DirectColdStore::record_route(int li,int eid,int uses) {
    if(!track_)return;
    float& v=popularity_[size_t(li)*256+eid];
    v+=std::min(5.0f,1.f+0.35f*(uses-1));
    // Keep a long prompt from displacing the current reply for many rounds.
    if(!verify_)v=std::min(v,3.f);
}

bool DirectColdStore::lru_insert(uint64_t key, Buffer& buf) {
    const size_t nbytes = buf.get_deleter().bytes;
    if (max_cache_bytes_ == 0 || nbytes > max_cache_bytes_) return false;
    auto it = lru_map_.find(key);
    if (it != lru_map_.end()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return false;
    }
    auto score=[this](uint64_t k){return popularity_[(k>>16)*256+(k&255)];};
    while (cur_cache_bytes_ + nbytes > max_cache_bytes_ && !lru_list_.empty()) {
        auto victim=std::prev(lru_list_.end());
        if(track_){
            float least=score(victim->key);
            for(auto i=lru_list_.begin(); i!=lru_list_.end(); ++i){
                float v=score(i->key);
                if(v<least){victim=i;least=v;}
            }
            if(least>score(key))return false;
        }
        auto& back = *victim;
        cur_cache_bytes_ -= back.buf.get_deleter().bytes;
        uint64_t ev_li = back.key >> 16;
        uint64_t ev_eid = back.key & 0xFFFFu;
        if (ev_li < static_cast<uint64_t>(num_layers_) && ev_eid < 256) {
            seen_count_[ev_li * 256 + ev_eid] = 0;
        }
        lru_map_.erase(back.key);
        spares_.push_back(std::move(back.buf));
        lru_list_.erase(victim);
    }
    lru_list_.push_front(LruNode{key, std::move(buf)});
    lru_map_[key] = lru_list_.begin();
    cur_cache_bytes_ += nbytes;
    return true;
}

void DirectColdStore::prefetch(int layer_idx,const std::vector<std::pair<int,float>>& preds) {
    if(preds.empty()) return;
    if(early_wave_)throw std::logic_error("unconsumed read ahead");
    std::vector<ColdExpertView> unused;
    int n=submit_misses(layer_idx,preds,unused);
    predicted+=n;
    early_wave_=(n!=0);
}

int DirectColdStore::submit_misses(int layer_idx,
                                   const std::vector<std::pair<int, float>>& cold_reqs,
                                   std::vector<ColdExpertView>& out_hits) {
    // Complete speculative reads without touching cache state.
    if(early_wave_) while(ready_read_<int(inflight_.size())) (void)wait_next();
    // Ensure previous wave's background I/O thread has completely finished (normally instant)
    while (io_busy_.load(std::memory_order_acquire)) {
#ifdef __aarch64__
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    out_hits.clear();
    for(auto& slot:held_early_) if(slot)spares_.push_back(std::move(slot));
    held_early_.clear();
    int early_slot[256];
    std::fill_n(early_slot,256,-1);
    if(early_wave_) {
        for(const auto& m:inflight_) if(m.layer_idx==layer_idx) {
            int e=m.entry->expert_id;
            for(const auto& r:cold_reqs) if(e==r.first) {
                early_slot[e]=int(held_early_.size());
                held_early_.push_back(std::move(slots_[m.slot_idx]));
                ++predicted_hits;
                break;
            }
        }
        early_wave_=false;
    }
    inflight_.clear();
    for (auto& slot : slots_)
        if (slot) spares_.push_back(std::move(slot));
    slots_.clear();
    ready_read_ = 0;
    ready_write_.store(0, std::memory_order_relaxed);
    const auto& idx_map = index_[layer_idx];

    int slot = 0;
    for (const auto& req : cold_reqs) {
        int eid = req.first;
        float w = req.second;
        auto eit = idx_map.find(eid);
        if (eit == idx_map.end()) {
            throw std::runtime_error("Cold expert missing in index");
        }
        const ColdExpertEntry& entry = eit->second;
        uint64_t key = (static_cast<uint64_t>(layer_idx) << 16) | static_cast<uint64_t>(eid);

        auto lit = lru_map_.find(key);
        if (lit != lru_map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, lit->second);
            ++lru_hits;
            out_hits.push_back(make_view(entry, lit->second->buf.get(), w));
            continue;
        }

        ++lru_misses;
        if(eid>=0 && eid<256 && early_slot[eid]>=0) {
            out_hits.push_back(make_view(entry,held_early_[early_slot[eid]].get(),w));
            continue;
        }
        if (slot >= max_inflight_) {
            throw std::runtime_error("Too many inflight cold experts");
        }
        slots_.push_back(acquire_buffer(entry.aligned_nbytes));
        inflight_.push_back(InflightMeta{layer_idx, &entry, w, slot});
        ++slot;
    }

    // Bound the spare pool plus the live wave by the original DMA pool size.
    // Views from the previous wave have expired, so recycling is safe here.
    size_t room = slot_bytes_ * static_cast<size_t>(max_inflight_);
    for (const auto& p : slots_) room -= p.get_deleter().bytes;
    room=std::min(room,spare_budget_);
    for (size_t i = spares_.size(); i != 0; --i) {
        size_t bytes = spares_[i - 1].get_deleter().bytes;
        if (bytes <= room) room -= bytes;
        else {
            std::swap(spares_[i-1], spares_.back());
            spares_.pop_back();
        }
    }
    if (!inflight_.empty()) {
        io_busy_.store(true, std::memory_order_release);
        wave_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (io_sleeping_.load(std::memory_order_seq_cst)) {
            wave_epoch_.notify_one();
        }
    }
    // Evicted buffers stay valid until the next submit. Recycle first,
    // and only then admit the requests matched by the real router.
    if(!held_early_.empty()) for(const auto& r:cold_reqs) {
        if(r.first>=0 && r.first<256 && early_slot[r.first]>=0)
            admit(layer_idx,idx_map.at(r.first),held_early_[early_slot[r.first]]);
    }
    return static_cast<int>(inflight_.size());
}

ColdExpertView DirectColdStore::wait_next() {
    int avail = ready_write_.load(std::memory_order_acquire);
    if (avail <= ready_read_) {
        auto t0 = std::chrono::steady_clock::now();
        for (int spin = 0; spin < 2000; ++spin) {
            avail = ready_write_.load(std::memory_order_acquire);
            if (avail > ready_read_) break;
#ifdef __aarch64__
            asm volatile("yield" ::: "memory");
#endif
        }
        if (avail <= ready_read_) {
            consumer_waiting_.store(true, std::memory_order_seq_cst);
            avail = ready_write_.load(std::memory_order_seq_cst);
            while (avail <= ready_read_) {
                ready_write_.wait(avail, std::memory_order_acquire);
                avail = ready_write_.load(std::memory_order_acquire);
            }
            consumer_waiting_.store(false, std::memory_order_release);
        }
        auto t1 = std::chrono::steady_clock::now();
        io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return pop_ready_entry();
}

bool DirectColdStore::try_pop_next(ColdExpertView& out) {
    int avail = ready_write_.load(std::memory_order_acquire);
    if (avail <= ready_read_) return false;
    out = pop_ready_entry();
    return true;
}

ColdExpertView DirectColdStore::pop_ready_entry() {
    int inf_idx = completed_idx_[ready_read_];
    int got = completed_res_[ready_read_];
    ++ready_read_;

    if (inf_idx < 0 || got < 0) {
        throw std::runtime_error("Async io_uring cold expert read failed");
    }

    const auto& m = inflight_[inf_idx];
    if (got < static_cast<int>(m.entry->nbytes)) {
        throw std::runtime_error("Short cold expert read from Optane");
    }
    bytes_read += static_cast<uint64_t>(got);
    auto& slot = slots_[m.slot_idx];
    const uint8_t* buf = slot.get();

    if(!early_wave_) admit(m.layer_idx,*m.entry,slot);
    return make_view(*m.entry, buf, m.router_weight);
}

void DirectColdStore::admit(int layer,const ColdExpertEntry& entry,Buffer& slot){
    if (max_cache_bytes_ > 0) {
        size_t flat_idx = static_cast<size_t>(layer) * 256 + static_cast<size_t>(entry.expert_id);
        uint8_t prev = seen_count_[flat_idx];
        if (prev < 255) seen_count_[flat_idx] = static_cast<uint8_t>(prev + 1);
        if ((track_ ? popularity_[flat_idx]>1.f : prev>=1) && entry.aligned_nbytes<=max_cache_bytes_) {
            // Admission transfers the completed DMA buffer as-is.
            uint64_t key = (static_cast<uint64_t>(layer) << 16) | static_cast<uint64_t>(entry.expert_id);
            if(lru_insert(key,slot))++lru_admitted;
            else ++lru_bypassed;
        } else {
            // 1st sight: zero-copy direct compute from O_DIRECT DMA buffer!
            ++lru_bypassed;
        }
    }
}

// ============================================================================
// DirectEmbedding (O_DIRECT 4KB aligned read from Optane)
// ============================================================================
DirectEmbedding::DirectEmbedding(const std::string& model_dir) {
    std::ifstream mf(model_dir + "/embed_meta.json");
    if (!mf.is_open()) throw std::runtime_error("Cannot open embed_meta.json");
    auto meta = nlohmann::json::parse(mf);
    vocab_size_ = meta.at("shape")[0].get<int>();
    dim_ = meta.at("shape")[1].get<int>();

    std::string st_path = model_dir + "/embed_packed.safetensors";
    int hfd = ::open(st_path.c_str(), O_RDONLY);
    if (hfd < 0) throw std::runtime_error("Cannot open embed_packed.safetensors");
    uint64_t hlen = 0;
    if (::pread(hfd, &hlen, 8, 0) != 8) { ::close(hfd); throw std::runtime_error("Bad embed header"); }
    std::string hstr(hlen, '\0');
    if (::pread(hfd, hstr.data(), hlen, 8) != static_cast<ssize_t>(hlen)) {
        ::close(hfd); throw std::runtime_error("Truncated embed header");
    }
    auto hdr = nlohmann::json::parse(hstr);
    uint64_t data_start = 8 + hlen;

    int bkt = meta.at("buckets")[0].value("bucket", 0);
    std::string dname = "b" + std::to_string(bkt) + ".dense";
    const auto& de = hdr.at(dname);
    std::string dt = de.at("dtype").get<std::string>();
    is_bf16_ = (dt == "BF16");
    base_offset_ = data_start + de.at("data_offsets")[0].get<uint64_t>();

    std::string map_name = hdr.contains("row_to_local") ? "row_to_local" : ("b" + std::to_string(bkt) + ".rows");
    if (hdr.contains(map_name)) {
        const auto& me = hdr.at(map_name);
        uint64_t moff = data_start + me.at("data_offsets")[0].get<uint64_t>();
        std::vector<int32_t> raw(vocab_size_);
        if (::pread(hfd, raw.data(), static_cast<size_t>(vocab_size_) * 4, static_cast<off_t>(moff))
            != static_cast<ssize_t>(vocab_size_) * 4) {
            ::close(hfd); throw std::runtime_error("Failed to read embed row map");
        }
        bool is_ident = true;
        for (int i = 0; i < vocab_size_; ++i) {
            if (raw[i] != i) { is_ident = false; break; }
        }
        if (!is_ident) {
            if (map_name == "row_to_local") {
                local_rows_ = std::move(raw);
            } else {
                local_rows_.resize(vocab_size_);
                for (int i = 0; i < vocab_size_; ++i) local_rows_[raw[i]] = i;
            }
        }
    }
    ::close(hfd);

    fd_ = ::open(st_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) fd_ = ::open(st_path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Cannot open embed O_DIRECT");
    if (::posix_memalign(reinterpret_cast<void**>(&aligned_buf_), 4096, 16384) != 0) {
        throw std::bad_alloc();
    }
}

DirectEmbedding::~DirectEmbedding() {
    if (aligned_buf_) std::free(aligned_buf_);
    if (fd_ >= 0) ::close(fd_);
}

void DirectEmbedding::lookup_token(int token_id, float* out_f32) {
    int row = local_rows_.empty() ? token_id : local_rows_[token_id];
    uint64_t off = base_offset_ + static_cast<uint64_t>(row) * static_cast<uint64_t>(dim_) * 2ULL;
    size_t row_bytes = static_cast<size_t>(dim_) * 2ULL;
    alignas(64) uint16_t raw[4096];
    pread_direct_exact(fd_, aligned_buf_, 16384, off, row_bytes, reinterpret_cast<uint8_t*>(raw));
    ++disk_reads;
    if (is_bf16_) {
        convert_bf16_to_f32(raw, out_f32, dim_);
    } else {
        convert_f16_to_f32(raw, out_f32, dim_);
    }
}

// ============================================================================
// DirectPLEReader (O_DIRECT Optane index + io_uring 16-row parallel read)
// ============================================================================
DirectPLEReader::DirectPLEReader(
    const std::string& model_dir,
    const std::unordered_map<std::string, std::vector<float>>& luts_f32,
    size_t pin_ram_bytes)
    : luts_f32_(luts_f32) {

    std::ifstream mf(model_dir + "/ple_ngram_meta.json");
    if (!mf.is_open()) throw std::runtime_error("Cannot open ple_ngram_meta.json");
    auto meta = nlohmann::json::parse(mf);
    num_rows_ = meta.at("num_rows").get<int>();
    dim_ = meta.at("dim").get<int>();
    block_rows_ = meta.at("block_rows").get<int>();
    n_buckets_ = meta.at("n_buckets").get<int>();

    SafeTensorsFile st_meta(model_dir + "/ple_ngram_meta.safetensors");
    buckets_.resize(n_buckets_);
    for (const auto& bm : meta.at("buckets")) {
        int kb = bm.at("bucket").get<int>();
        auto& bi = buckets_[kb];
        bi.id = kb;
        bi.fmt_name = bm.at("fmt").get<std::string>();
        bi.fmt = parse_fmt(bi.fmt_name.c_str());
        bi.rows = bm.at("rows").get<uint64_t>();
        bi.row_bytes = bm.at("row_bytes").get<uint32_t>();
        bi.byte_offset = bm.at("byte_offset").get<uint64_t>();
        std::string skey = "b" + std::to_string(kb) + ".s_in";
        if (st_meta.has(skey)) {
            const auto& tv = st_meta.get(skey);
            bi.s_in.assign(tv.ptr<int8_t>(), tv.ptr<int8_t>() + tv.numel());
        }
        std::string mkey = "b" + std::to_string(kb) + ".mean";
        if (st_meta.has(mkey)) {
            const auto& tv = st_meta.get(mkey);
            bi.mean_vec.resize(dim_);
            if (tv.dtype == "BF16") convert_bf16_to_f32(tv.ptr<uint16_t>(), bi.mean_vec.data(), dim_);
            else if (tv.dtype == "F16") convert_f16_to_f32(tv.ptr<uint16_t>(), bi.mean_vec.data(), dim_);
            else std::memcpy(bi.mean_vec.data(), tv.data, static_cast<size_t>(dim_) * 4);
        }
    }

    std::string idx_path = model_dir + "/ple_ngram_index.bin";
    idx_fd_ = ::open(idx_path.c_str(), O_RDONLY | O_DIRECT);
    if (idx_fd_ < 0) idx_fd_ = ::open(idx_path.c_str(), O_RDONLY);
    if (idx_fd_ < 0) throw std::runtime_error("Cannot open ple_ngram_index.bin");

    std::string bin_path = model_dir + "/ple_ngram.bin";
    bin_fd_ = ::open(bin_path.c_str(), O_RDONLY | O_DIRECT);
    if (bin_fd_ < 0) bin_fd_ = ::open(bin_path.c_str(), O_RDONLY);
    if (bin_fd_ < 0) throw std::runtime_error("Cannot open ple_ngram.bin");

    if (pin_ram_bytes > 0) {
        int bfd = ::open(bin_path.c_str(), O_RDONLY);
        for (auto& bi : buckets_) {
            if (bi.fmt == QuantFmt::MEAN || bi.row_bytes == 0) continue;
            size_t nb = static_cast<size_t>(bi.rows) * bi.row_bytes;
            if (pinned_bytes + nb > pin_ram_bytes) break;
            bi.pinned_data.resize(nb);
            if (::pread(bfd, bi.pinned_data.data(), nb, static_cast<off_t>(bi.byte_offset))
                != static_cast<ssize_t>(nb)) {
                ::close(bfd);
                throw std::runtime_error("Failed to pin PLE bucket");
            }
            pinned_bytes += nb;
        }
        ::close(bfd);
    }

    if (::posix_memalign(reinterpret_cast<void**>(&idx_buf_), 4096, 16384) != 0) throw std::bad_alloc();
    if (::posix_memalign(reinterpret_cast<void**>(&row_buf_), 4096, 32 * 8192) != 0) throw std::bad_alloc();
    if (::io_uring_queue_init(64, &ring_, 0) < 0) throw std::runtime_error("io_uring init failed in PLE");
}

DirectPLEReader::~DirectPLEReader() {
    ::io_uring_queue_exit(&ring_);
    if (idx_buf_) std::free(idx_buf_);
    if (row_buf_) std::free(row_buf_);
    if (idx_fd_ >= 0) ::close(idx_fd_);
    if (bin_fd_ >= 0) ::close(bin_fd_);
}

void DirectPLEReader::lookup_rows(const int64_t* row_ids, int count, float* out_f32) {
    struct ResolvedRow {
        int out_idx;
        int kb;
        uint64_t loc;
        uint64_t file_off;
        uint32_t row_bytes;
        uint32_t head_skip;
        int io_slot;
    };
    std::vector<ResolvedRow> rows;
    rows.reserve(count);

    int io_slots = 0;
    for (int i = 0; i < count; ++i) {
        int64_t rid = row_ids[i];
        uint64_t bi = static_cast<uint64_t>(rid) >> 12;
        uint32_t in_blk = static_cast<uint32_t>(rid & 4095);

        alignas(64) uint8_t blk_ids[4096];
        pread_direct_exact(idx_fd_, idx_buf_, 16384, bi * 4096ULL, 4096, blk_ids);
        int kb = blk_ids[in_blk];

        uint32_t prev = 0;
        for (uint32_t k = 0; k < in_blk; ++k) {
            if (blk_ids[k] == kb) ++prev;
        }

        uint64_t pref_off = static_cast<uint64_t>(num_rows_)
                          + (bi * static_cast<uint64_t>(n_buckets_) + static_cast<uint64_t>(kb)) * 4ULL;
        uint32_t pref_val = 0;
        pread_direct_exact(idx_fd_, idx_buf_, 16384, pref_off, 4, reinterpret_cast<uint8_t*>(&pref_val));
        uint64_t loc = static_cast<uint64_t>(pref_val) + prev;

        const auto& binfo = buckets_[kb];
        ResolvedRow rr{i, kb, loc, 0, binfo.row_bytes, 0, -1};
        if (binfo.fmt == QuantFmt::MEAN) {
            std::memcpy(out_f32 + i * dim_, binfo.mean_vec.data(), static_cast<size_t>(dim_) * 4);
        } else if (!binfo.pinned_data.empty()) {
            ++ram_hits;
            rows.push_back(rr);
        } else {
            uint64_t foff = binfo.byte_offset + loc * binfo.row_bytes;
            uint64_t aoff = align_down_4k(foff);
            uint32_t hskip = static_cast<uint32_t>(foff - aoff);
            uint32_t alen = static_cast<uint32_t>(align_up_4k(hskip + binfo.row_bytes));
            rr.file_off = foff;
            rr.head_skip = hskip;
            rr.io_slot = io_slots++;
            struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring_);
            ::io_uring_prep_read(sqe, bin_fd_, row_buf_ + rr.io_slot * 8192, alen, aoff);
            ::io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(rr.io_slot));
            rows.push_back(rr);
            ++disk_reads;
        }
    }

    if (io_slots > 0) {
        ::io_uring_submit(&ring_);
        for (int done = 0; done < io_slots; ++done) {
            struct io_uring_cqe* cqe = nullptr;
            if (::io_uring_wait_cqe(&ring_, &cqe) < 0 || cqe->res < 0) {
                throw std::runtime_error("io_uring PLE row read failed");
            }
            ::io_uring_cqe_seen(&ring_, cqe);
        }
    }

    alignas(64) float q_tmp[512];
    for (const auto& rr : rows) {
        const auto& binfo = buckets_[rr.kb];
        const uint8_t* raw = (rr.io_slot >= 0)
            ? (row_buf_ + rr.io_slot * 8192 + rr.head_skip)
            : (binfo.pinned_data.data() + rr.loc * binfo.row_bytes);
        float* dst = out_f32 + rr.out_idx * dim_;
        if (binfo.fmt == QuantFmt::FP16) {
            convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(raw), dst, dim_);
        } else {
            uint16_t sc_bits = 0;
            std::memcpy(&sc_bits, raw + binfo.row_bytes - 2, 2);
            float sc = 0.0f;
            convert_f16_to_f32(&sc_bits, &sc, 1);
            const auto& lut = luts_f32_.at(binfo.fmt_name);
            if (binfo.fmt_name.rfind("rtr", 0) == 0) {
                decode_rtr_row_f32(reinterpret_cast<const uint32_t*>(raw), sc, lut.data(), q_tmp, dim_, binfo.fmt);
            } else {
                int bits = std::stoi(binfo.fmt_name.substr(2));
                decode_lm_row_f32(raw, sc, lut.data(), q_tmp, dim_, bits);
            }
            rht_out_f32(q_tmp, binfo.s_in.data(), dst, dim_);
        }
    }
}

static inline int64_t py_mod_i64(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

void compute_qwen4_ngram_ids_single(
    int64_t token_id,
    int64_t* prev_ctx,
    const int64_t* layer_mult,
    const int64_t* head_vsizes,
    const int64_t* head_offsets,
    int64_t eos_token_id,
    int ngram_size,
    int heads_per_ngram,
    int64_t* out_ngram_ids) {

    int ctx_len = ngram_size - 1;
    int64_t hist[8];
    for (int i = 0; i < ctx_len; ++i) hist[i] = prev_ctx[i];
    hist[ctx_len] = token_id;

    for (int i = 0; i < ctx_len; ++i) prev_ctx[i] = hist[i + 1];

    int prev_eos = -1;
    for (int i = 0; i < ctx_len; ++i) {
        if (hist[i] == eos_token_id) prev_eos = i;
    }
    int pos_in_seg = ctx_len - (prev_eos + 1);

    int64_t shifted[8];
    shifted[0] = hist[ctx_len];
    for (int sh = 1; sh < ngram_size; ++sh) {
        bool valid = (pos_in_seg >= sh) && (ctx_len - sh >= 0);
        shifted[sh] = valid ? hist[ctx_len - sh] : eos_token_id;
    }

    for (int ng = 2; ng <= ngram_size; ++ng) {
        int s_idx = (ng - 2) * heads_per_ngram;
        int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(layer_mult[0]));
        for (int p_i = 1; p_i < ng; ++p_i) {
            int64_t term = static_cast<int64_t>(static_cast<uint64_t>(shifted[p_i]) * static_cast<uint64_t>(layer_mult[p_i]));
            mixed ^= term;
        }
        for (int h = 0; h < heads_per_ngram; ++h) {
            int idx = s_idx + h;
            out_ngram_ids[idx] = py_mod_i64(mixed, head_vsizes[idx]) + head_offsets[idx];
        }
    }
}

// ============================================================================
// DirectKvStore (MFlashKV-inspired 4KB Paged RAM Clock Pool + Optane O_DIRECT)
// ============================================================================
DirectKvStore::DirectKvStore(const std::string& swap_path,
                             int num_layers,
                             int max_groups,
                             size_t ram_pool_bytes)
    : num_layers_(num_layers), max_groups_(max_groups) {
    int total_possible = num_layers_ * max_groups_;
    int req_slots = static_cast<int>(ram_pool_bytes / kPageBytes);
    // Keep at least 32 slots when caller explicitly requests tiny test pools; normal >=4 MiB pools
    // automatically have >=1024 slots to pin a full layer's top-512 union across B<=5 tokens.
    int min_safe = std::min(total_possible, 32);
    num_slots_ = std::min(total_possible, std::max(min_safe, req_slots));
    if (num_slots_ < 16) num_slots_ = std::max(16, total_possible);

    size_t pool_bytes = static_cast<size_t>(num_slots_) * kPageBytes;
    if (::posix_memalign(reinterpret_cast<void**>(&pool_mem_), 4096, pool_bytes) != 0) {
        throw std::bad_alloc();
    }
    // Zero-init is NOT needed for unused pages (saves touching 96MB of physical RAM until used!)
    page_table_.assign(static_cast<size_t>(num_layers_) * static_cast<size_t>(max_groups_), -1);
    slots_.resize(static_cast<size_t>(num_slots_));

    // Only open Optane swap file + io_uring thread if total_possible exceeds RAM pool capacity!
    if (num_slots_ < total_possible && !swap_path.empty()) {
        std::string uniq_path = swap_path + "." + std::to_string(::getpid());
        fd_ = ::open(uniq_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd_ < 0 && errno == EINVAL) {
            // Fallback for filesystems without O_DIRECT (e.g., tmpfs)
            fd_ = ::open(uniq_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        }
        if (fd_ < 0) {
            std::free(pool_mem_);
            pool_mem_ = nullptr;
            throw std::runtime_error("Cannot open KV swap file: " + uniq_path);
        }
        // Immediately unlink open fd so Linux auto-reclaims Optane blocks even on SIGKILL!
        ::unlink(uniq_path.c_str());

        off_t swap_bytes = static_cast<off_t>(total_possible) * static_cast<off_t>(kPageBytes);
        if (::ftruncate(fd_, swap_bytes) != 0) {
            ::close(fd_);
            fd_ = -1;
            std::free(pool_mem_);
            pool_mem_ = nullptr;
            throw std::runtime_error("ftruncate failed for KV swap file");
        }
        if (::io_uring_queue_init(128, &ring_, 0) < 0) {
            ::close(fd_);
            fd_ = -1;
            std::free(pool_mem_);
            pool_mem_ = nullptr;
            throw std::runtime_error("io_uring_queue_init failed in DirectKvStore");
        }
        ring_init_ = true;
        io_reqs_.reserve(1024);
        io_thread_ = std::thread([this]() { io_thread_loop(); });
    }
}

DirectKvStore::~DirectKvStore() {
    if (io_thread_.joinable()) {
        io_stop_.store(true, std::memory_order_seq_cst);
        wave_epoch_.fetch_add(1, std::memory_order_seq_cst);
        wave_epoch_.notify_one();
        io_thread_.join();
    }
    if (ring_init_) {
        ::io_uring_queue_exit(&ring_);
        ring_init_ = false;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (pool_mem_) {
        std::free(pool_mem_);
        pool_mem_ = nullptr;
    }
}

void DirectKvStore::reset() {
    if (io_busy_.load(std::memory_order_acquire)) {
        wait_io_done(nullptr);
    }
    std::fill(page_table_.begin(), page_table_.end(), -1);
    for (int i = 0; i < used_slots_; ++i) {
        slots_[i] = SlotMeta{};
    }
    free_cursor_ = 0;
    used_slots_ = 0;
    clock_hand_ = 0;
}

void DirectKvStore::io_thread_loop() {
    // Pin to cpu0 (same little core as DirectColdStore; FullAttn and MoE are strictly serial!)
    int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    int io_cpu = -1;
    for (int i = 0; i < ncpu; ++i) {
        int cap = 512;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpu_capacity");
        if (f.is_open()) f >> cap;
        if (cap < 800) {
            io_cpu = i;
            break;
        }
    }
    if (io_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(io_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    uint64_t seen = 0;
    while (true) {
        uint64_t cur = wave_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            io_sleeping_.store(true, std::memory_order_seq_cst);
            cur = wave_epoch_.load(std::memory_order_seq_cst);
            if (cur == seen) {
                wave_epoch_.wait(seen, std::memory_order_acquire);
                cur = wave_epoch_.load(std::memory_order_acquire);
            }
            io_sleeping_.store(false, std::memory_order_release);
        }
        seen = cur;
        if (io_stop_.load(std::memory_order_acquire)) return;

        const int n = static_cast<int>(io_reqs_.size());
        const bool is_wr = io_op_is_write_;
        int submitted = 0;
        int reaped = 0;
        int err = 0;
        constexpr int kSubBatch = 32;
        constexpr int kMaxWindow = 64;

        while (reaped < n && err == 0) {
            int queued = 0;
            while (submitted < n && queued < kSubBatch && (submitted - reaped) < kMaxWindow) {
                const auto& r = io_reqs_[submitted];
                struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring_);
                uint8_t* ptr = pool_mem_ + static_cast<size_t>(r.slot) * kPageBytes;
                off_t off = (static_cast<off_t>(r.layer_slot) * static_cast<off_t>(max_groups_)
                             + static_cast<off_t>(r.gid)) * static_cast<off_t>(kPageBytes);
                if (is_wr) {
                    ::io_uring_prep_write(sqe, fd_, ptr, kPageBytes, static_cast<uint64_t>(off));
                } else {
                    ::io_uring_prep_read(sqe, fd_, ptr, kPageBytes, static_cast<uint64_t>(off));
                }
                ::io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(submitted));
                ++submitted;
                ++queued;
            }
            if (queued > 0) {
                int sub;
                do {
                    sub = ::io_uring_submit(&ring_);
                } while (sub == -EINTR);
                if (sub < 0) {
                    err = sub;
                    break;
                }
            }

            bool must_wait = (submitted == n) || ((submitted - reaped) >= kMaxWindow);
            while (reaped < submitted) {
                struct io_uring_cqe* cqe = nullptr;
                int ret;
                do {
                    ret = must_wait ? ::io_uring_wait_cqe(&ring_, &cqe)
                                    : ::io_uring_peek_cqe(&ring_, &cqe);
                } while (ret == -EINTR);
                if (ret == -EAGAIN || !cqe) {
                    if (ret < 0 && ret != -EAGAIN) err = ret;
                    break;
                }
                must_wait = false;
                int res = cqe->res;
                ::io_uring_cqe_seen(&ring_, cqe);
                if (res != static_cast<int>(kPageBytes)) {
                    err = (res < 0) ? res : -EIO;
                }
                ++reaped;
            }
        }
        io_err_ = err;
        io_busy_.store(false, std::memory_order_seq_cst);
        if (waiter_sleeping_.load(std::memory_order_seq_cst)) {
            io_busy_.notify_one();
        }
    }
}

void DirectKvStore::launch_io_async(bool is_write) {
    io_op_is_write_ = is_write;
    io_err_ = 0;
    io_busy_.store(true, std::memory_order_seq_cst);
    wave_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (io_sleeping_.load(std::memory_order_seq_cst)) {
        wave_epoch_.notify_one();
    }
}

void DirectKvStore::wait_io_done(double* wait_acc_ms) {
    if (!io_busy_.load(std::memory_order_acquire)) {
        if (io_err_ != 0) throw std::runtime_error("DirectKvStore async io_uring I/O failed");
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int spin = 0; spin < 2000; ++spin) {
        if (!io_busy_.load(std::memory_order_acquire)) break;
#ifdef __aarch64__
        asm volatile("yield" ::: "memory");
#endif
    }
    if (io_busy_.load(std::memory_order_acquire)) {
        waiter_sleeping_.store(true, std::memory_order_seq_cst);
        while (io_busy_.load(std::memory_order_seq_cst)) {
            io_busy_.wait(true, std::memory_order_acquire);
        }
        waiter_sleeping_.store(false, std::memory_order_release);
    }
    if (wait_acc_ms) {
        *wait_acc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (io_err_ != 0) {
        throw std::runtime_error("DirectKvStore async io_uring I/O failed");
    }
}

void DirectKvStore::flush_dirty_batch(int first_victim) {
    if (fd_ < 0) {
        throw std::runtime_error("DirectKvStore RAM pool full and no Optane swap file available");
    }
    io_reqs_.clear();
    const auto& m0 = slots_[first_victim];
    io_reqs_.push_back(IoReq{m0.layer_slot, m0.gid, first_victim});

    // Opportunistically batch up to 31 more unpinned cold dirty pages so future evictions are 0 ns!
    int scan_limit = std::min(num_slots_, 256);
    int idx = (first_victim + 1 == num_slots_) ? 0 : (first_victim + 1);
    for (int step = 0; step < scan_limit && static_cast<int>(io_reqs_.size()) < 32; ++step) {
        if (idx == first_victim) break;
        const auto& ms = slots_[idx];
        if (ms.layer_slot >= 0 && ms.pin_cnt == 0 && ms.dirty != 0 && ms.ref_bit == 0) {
            io_reqs_.push_back(IoReq{ms.layer_slot, ms.gid, idx});
        }
        idx = (idx + 1 == num_slots_) ? 0 : (idx + 1);
    }

    launch_io_async(true);
    wait_io_done(&write_wait_ms);
    for (const auto& r : io_reqs_) {
        slots_[r.slot].dirty = 0;
    }
    pages_written += io_reqs_.size();
    bytes_written += static_cast<uint64_t>(io_reqs_.size()) * kPageBytes;
}

int DirectKvStore::evict_or_alloc_slot() {
    if (free_cursor_ < num_slots_) {
        int s = free_cursor_++;
        used_slots_ = free_cursor_;
        return s;
    }
    const int max_scans = 2 * num_slots_ + 2;
    for (int it = 0; it < max_scans; ++it) {
        int s = clock_hand_;
        clock_hand_ = (clock_hand_ + 1 == num_slots_) ? 0 : (clock_hand_ + 1);
        auto& ms = slots_[s];
        if (ms.pin_cnt > 0) continue;
        if (ms.ref_bit != 0) {
            ms.ref_bit = 0;
            continue;
        }
        if (ms.dirty != 0) {
            flush_dirty_batch(s);
        }
        if (ms.layer_slot >= 0 && ms.gid >= 0) {
            page_table_[static_cast<size_t>(ms.layer_slot) * static_cast<size_t>(max_groups_) + ms.gid] = -1;
        }
        ms.layer_slot = -1;
        ms.gid = -1;
        ms.dirty = 0;
        return s;
    }
    throw std::runtime_error("DirectKvStore: all RAM pages are pinned (increase --kv-cache-mb)");
}

void DirectKvStore::commit_group(int layer_slot, int gid, const uint8_t* page_4k) {
    size_t pt_idx = static_cast<size_t>(layer_slot) * static_cast<size_t>(max_groups_) + gid;
    int32_t slot = page_table_[pt_idx];
    if (slot < 0) {
        slot = evict_or_alloc_slot();
        page_table_[pt_idx] = slot;
    }
    std::memcpy(pool_mem_ + static_cast<size_t>(slot) * kPageBytes, page_4k, kPageBytes);
    auto& ms = slots_[slot];
    ms.layer_slot = static_cast<int16_t>(layer_slot);
    ms.gid = gid;
    ms.ref_bit = 1;
    ms.dirty = 1;
}

int DirectKvStore::prefetch_groups(int layer_slot,
                                   const std::vector<int>& gids,
                                   std::vector<int>& out_pinned_slots) {
    out_pinned_slots.clear();
    if (gids.empty()) return 0;
    out_pinned_slots.reserve(gids.size());

    size_t base = static_cast<size_t>(layer_slot) * static_cast<size_t>(max_groups_);
    std::vector<int> miss_gids;

    // Pass 1: Pin ALL RAM hits first so Pass 2 evictions can never evict a hit in this layer!
    for (int gid : gids) {
        int32_t slot = page_table_[base + gid];
        if (slot >= 0) {
            auto& ms = slots_[slot];
            ++ms.pin_cnt;
            ms.ref_bit = 1;
            out_pinned_slots.push_back(slot);
            ++page_hits;
        } else {
            miss_gids.push_back(gid);
        }
    }
    if (miss_gids.empty()) return 0;

    // Pass 2: Allocate + pin slots for all cold misses (flushing dirty victims first if needed)
    std::vector<IoReq> read_batch;
    read_batch.reserve(miss_gids.size());
    for (int gid : miss_gids) {
        // Guard against duplicate gids in caller vector
        int32_t existing = page_table_[base + gid];
        if (existing >= 0) {
            auto& ms = slots_[existing];
            ++ms.pin_cnt;
            ms.ref_bit = 1;
            out_pinned_slots.push_back(existing);
            continue;
        }
        int slot = evict_or_alloc_slot();
        page_table_[base + gid] = slot;
        auto& ms = slots_[slot];
        ms.layer_slot = static_cast<int16_t>(layer_slot);
        ms.gid = gid;
        ms.pin_cnt = 1;
        ms.ref_bit = 1;
        ms.dirty = 0;  // Loading clean immutable page from Optane!
        out_pinned_slots.push_back(slot);
        read_batch.push_back(IoReq{static_cast<int16_t>(layer_slot), gid, slot});
        ++page_misses;
    }

    if (!read_batch.empty()) {
        io_reqs_.swap(read_batch);
        launch_io_async(false);
    }
    return static_cast<int>(io_reqs_.size());
}

void DirectKvStore::wait_prefetch() {
    if (!io_busy_.load(std::memory_order_acquire)) {
        if (io_err_ != 0) throw std::runtime_error("DirectKvStore async read failed");
        if (!io_reqs_.empty() && !io_op_is_write_) {
            bytes_read += static_cast<uint64_t>(io_reqs_.size()) * kPageBytes;
            io_reqs_.clear();
        }
        return;
    }
    wait_io_done(&io_wait_ms);
    if (!io_op_is_write_) {
        bytes_read += static_cast<uint64_t>(io_reqs_.size()) * kPageBytes;
        io_reqs_.clear();
    }
}

void DirectKvStore::unpin_slots(const std::vector<int>& pinned_slots) {
    for (int slot : pinned_slots) {
        if (slot >= 0 && slot < num_slots_ && slots_[slot].pin_cnt > 0) {
            --slots_[slot].pin_cnt;
        }
    }
}

}  // namespace lamq
