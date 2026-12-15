#pragma once

#include "lamq_kernels.hpp"
#include "safetensors.hpp"

#include <liburing.h>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace lamq {

// ============================================================================
// Cold Expert Descriptor (parsed from layer_XX_meta.json cold_index)
// ============================================================================
struct ColdExpertPart {
    bool is_dn = false;       // false = gu, true = dn
    std::string name;         // "codes", "scales", "s_in_bits", "s_out_bits"
    std::string dtype;
    size_t rel_offset = 0;
    size_t nbytes = 0;
};

struct ColdExpertEntry {
    int expert_id = -1;
    QuantFmt gu_fmt = QuantFmt::RTR2;
    QuantFmt dn_fmt = QuantFmt::RTR2;
    uint64_t file_offset = 0;     // 4096B aligned in layer_XX_cold.bin
    uint32_t nbytes = 0;          // exact payload bytes
    uint32_t aligned_nbytes = 0;  // rounded up to 4096B for O_DIRECT
    // Fast direct offsets inside the expert blob
    size_t gu_codes_off = 0, gu_scales_off = 0;
    size_t dn_codes_off = 0, dn_scales_off = 0, dn_sin_off = 0;
    bool has_dn_sin = false;
};

struct ColdExpertView {
    int expert_id = -1;
    float router_weight = 0.0f;
    QuantFmt gu_fmt = QuantFmt::RTR2;
    QuantFmt dn_fmt = QuantFmt::RTR2;
    const uint32_t* gu_codes = nullptr;
    const uint16_t* gu_scales = nullptr;
    const uint32_t* dn_codes = nullptr;
    const uint16_t* dn_scales = nullptr;
    const uint8_t*  dn_sin_bits = nullptr;
};

// ============================================================================
// O_DIRECT + io_uring Zero-Page-Cache Cold Expert Store (for Intel Optane)
//   - All 40 layer_XX_cold.bin opened with O_RDONLY | O_DIRECT (0 Page Cache!)
//   - Bounded RAM LRU cache (configurable --cold-cache-mb, e.g. 0..384 MB)
//   - Async batch submit + streaming CQE pop so CPU overlaps Shared+Hot work
//     with Optane DMA and starts computing expert #1 while #2..#8 finish DMA.
// ============================================================================
class DirectColdStore {
public:
    DirectColdStore(const std::string& model_dir,
                    int num_layers,
                    size_t max_cache_bytes = 128ULL * 1024 * 1024,
                    int max_inflight = 16);
    ~DirectColdStore();

    DirectColdStore(const DirectColdStore&) = delete;
    DirectColdStore& operator=(const DirectColdStore&) = delete;

    // Inspect cold expert index / bounded RAM LRU state (O(1), main-thread only)
    bool has_cold_expert(int layer_idx, int expert_id) const;
    bool is_cached(int layer_idx, int expert_id) const;
    // Called only with real target-network routes. Never train the
    // replacement policy on speculative IO predictions.
    void begin_batch(int tokens,bool verify);
    void record_route(int layer,int expert,int uses);
    // Read-ahead never changes which experts are routed or admitted.
    void prefetch(int layer_idx,const std::vector<std::pair<int,float>>& preds);
    bool prefetch_pending() const { return early_wave_; }
    uint64_t predicted=0, predicted_hits=0;

    // Prepare a layer's cold misses:
    //   - Hits are returned immediately in `out_hits`.
    //   - Misses are submitted in ONE io_uring_submit() O_DIRECT wave.
    //   - Returns number of inflight CQE misses to reap via wait_next().
    int submit_misses(int layer_idx,
                      const std::vector<std::pair<int, float>>& cold_reqs,
                      std::vector<ColdExpertView>& out_hits);

    // Block until next Optane O_DIRECT read completes; returns zero-copy view
    // valid until the next submit_misses() call!
    ColdExpertView wait_next();

    // Non-blocking pop of an already-completed Optane O_DIRECT read (for coarse-grained batching)
    bool try_pop_next(ColdExpertView& out);

    // Stats
    uint64_t lru_hits = 0;
    uint64_t lru_misses = 0;
    uint64_t lru_admitted = 0;
    uint64_t lru_bypassed = 0;
    uint64_t bytes_read = 0;
    double io_wait_ms = 0.0;
    size_t max_expert_aligned() const { return slot_bytes_; }

private:
    ColdExpertView make_view(const ColdExpertEntry& e, const uint8_t* base, float w) const;
    ColdExpertView pop_ready_entry();
    // A buffer belongs to a DMA slot, the LRU, or the spare list, never two.
    // Defer releasing evicted buffers until the next wave so views stay live.
    struct Unmap {
        size_t bytes;
        void operator()(uint8_t* p) const noexcept { ::munmap(p, bytes); }
    };
    using Buffer = std::unique_ptr<uint8_t, Unmap>;
    Buffer acquire_buffer(size_t bytes);
    bool lru_insert(uint64_t key, Buffer& buf);
    std::vector<float> popularity_;
    bool track_=false,verify_=false;
    size_t spare_budget_=0;
    void admit(int layer,const ColdExpertEntry& entry,Buffer& buf);
    bool early_wave_=false;
    std::vector<Buffer> held_early_;
    void io_thread_loop();

    int num_layers_ = 0;
    int max_inflight_ = 16;
    size_t slot_bytes_ = 0;
    size_t max_cache_bytes_ = 0;
    size_t cur_cache_bytes_ = 0;

    std::vector<int> fds_;
    std::vector<std::unordered_map<int, ColdExpertEntry>> index_;
    std::vector<Buffer> slots_;
    std::vector<Buffer> spares_;
    struct io_uring ring_{};

    // Inflight state for current layer
    struct InflightMeta {
        int layer_idx = 0;
        const ColdExpertEntry* entry = nullptr;
        float router_weight = 0.0f;
        int slot_idx = 0;
    };
    std::vector<InflightMeta> inflight_;

    // Round 6: Dedicated async I/O submission & CQE reaper thread (zero main-thread SubmitIO stall!)
    std::thread io_thread_;
    std::atomic<bool> io_stop_{false};
    std::atomic<bool> io_busy_{false};
    std::atomic<uint64_t> wave_epoch_{0};
    std::atomic<bool> io_sleeping_{false};
    std::atomic<int> ready_write_{0};
    std::atomic<bool> consumer_waiting_{false};
    int ready_read_ = 0;
    std::vector<int> completed_idx_;
    std::vector<int> completed_res_;

    // Bounded LRU cache: key = (layer_idx << 16) | expert_id
    struct LruNode {
        uint64_t key;
        Buffer buf;
    };
    std::list<LruNode> lru_list_;
    std::unordered_map<uint64_t, std::list<LruNode>::iterator> lru_map_;
    // 2-Hit Frequency Admission filter: [num_layers * 256] (10 KB)
    // Prevents 1-time cold experts from thrashing LRU and wasting memcpy bandwidth.
    std::vector<uint8_t> seen_count_;
};

// ============================================================================
// O_DIRECT Streaming BF16 Embedding (0 MB Resident RAM, 1x 4KB Optane read/tok!)
// ============================================================================
class DirectEmbedding {
public:
    DirectEmbedding(const std::string& model_dir);
    ~DirectEmbedding();

    // Lookup 1 token -> float32[dim] (reads exact 4096B aligned window via O_DIRECT)
    void lookup_token(int token_id, float* out_f32);

    int vocab_size() const { return vocab_size_; }
    int dim() const { return dim_; }
    uint64_t disk_reads = 0;

private:
    int fd_ = -1;
    int vocab_size_ = 0;
    int dim_ = 0;
    uint64_t base_offset_ = 0;
    bool is_bf16_ = true;
    std::vector<int32_t> local_rows_;
    uint8_t* aligned_buf_ = nullptr;  // 8192 bytes (handles any unaligned base_offset)
};

// ============================================================================
// O_DIRECT + io_uring PLE N-Gram Table Reader (0 MB or tiny pinned hot buckets)
//   Reads ple_ngram_index.bin (on Optane via O_DIRECT) + ple_ngram.bin via io_uring!
// ============================================================================
class DirectPLEReader {
public:
    DirectPLEReader(const std::string& model_dir,
                    const std::unordered_map<std::string, std::vector<float>>& luts_f32,
                    size_t pin_ram_bytes = 16ULL * 1024 * 1024);
    ~DirectPLEReader();

    // Lookup 16 n-gram row IDs -> float32[16 * dim] (2048 floats for Qwen4)
    void lookup_rows(const int64_t* row_ids, int count, float* out_f32);

    int dim() const { return dim_; }
    uint64_t ram_hits = 0;
    uint64_t disk_reads = 0;
    size_t pinned_bytes = 0;

private:
    struct BucketInfo {
        int id = 0;
        QuantFmt fmt = QuantFmt::RTR2;
        std::string fmt_name;
        uint64_t rows = 0;
        uint32_t row_bytes = 0;
        uint64_t byte_offset = 0;
        std::vector<int8_t> s_in;
        std::vector<float> mean_vec;
        std::vector<uint8_t> pinned_data;  // non-empty if pinned in RAM
    };

    int num_rows_ = 0;
    int dim_ = 128;
    int block_rows_ = 4096;
    int n_buckets_ = 0;
    std::vector<BucketInfo> buckets_;
    const std::unordered_map<std::string, std::vector<float>>& luts_f32_;

    int idx_fd_ = -1;     // ple_ngram_index.bin (O_DIRECT on Optane -> 0 RAM!)
    int bin_fd_ = -1;     // ple_ngram.bin (O_DIRECT)
    struct io_uring ring_{};
    uint8_t* idx_buf_ = nullptr;   // 16 KB aligned scratch for index lookup
    uint8_t* row_buf_ = nullptr;   // 16 * 8192B aligned scratch for parallel 16-row O_DIRECT reads
};

// ============================================================================
// MFlashKV-inspired 4KB Paged Tiered KV Store (RAM Clock Pool + Optane O_DIRECT)
//   - 1 QSA group (gs=4 tokens, 2 KV heads, head_dim=256, Q8_0) == EXACTLY 4,096 B!
//   - Zero read amplification, zero write amplification, O(1) flat page table lookup.
//   - Dedicated cpu0 io_uring thread overlaps 4K random reads with q/k/v_proj (~5.5 ms/L).
// ============================================================================
class DirectKvStore {
public:
    static constexpr size_t kPageBytes = 4096;

    DirectKvStore(const std::string& swap_path,
                  int num_layers,
                  int max_groups,
                  size_t ram_pool_bytes = 96ULL * 1024 * 1024);
    ~DirectKvStore();

    DirectKvStore(const DirectKvStore&) = delete;
    DirectKvStore& operator=(const DirectKvStore&) = delete;

    // Reset page table & slot allocations (keeps preallocated RAM pool & Optane swap fd)
    void reset();

    // Commit one finalized 4-token QSA group (4096 bytes) into the RAM pool.
    // Only flushes dirty victims to Optane when the RAM pool fills up!
    void commit_group(int layer_slot, int gid, const uint8_t* page_4k);

    // Pin all requested deduplicated committed gids for `layer_slot`, and launch async
    // Optane 4K O_DIRECT reads for any evicted cold groups. Returns # of disk misses.
    int prefetch_groups(int layer_slot,
                        const std::vector<int>& gids,
                        std::vector<int>& out_pinned_slots);

    // Wait for the async read wave launched by prefetch_groups() to finish.
    void wait_prefetch();

    // Unpin slots pinned by prefetch_groups().
    void unpin_slots(const std::vector<int>& pinned_slots);

    // O(1) lock-free hot-path lookups during parallel SDPA (caller must hold pins!)
    inline int32_t slot_of(int layer_slot, int gid) const {
        return page_table_[static_cast<size_t>(layer_slot) * static_cast<size_t>(max_groups_) + gid];
    }
    inline const uint8_t* page_ptr(int32_t slot) const {
        return pool_mem_ + static_cast<size_t>(slot) * kPageBytes;
    }

    // Telemetry
    uint64_t page_hits = 0;
    uint64_t page_misses = 0;
    uint64_t pages_written = 0;
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    double io_wait_ms = 0.0;
    double write_wait_ms = 0.0;

    int num_slots() const { return num_slots_; }
    int used_slots() const { return used_slots_; }
    int max_groups() const { return max_groups_; }
    bool has_swap() const { return fd_ >= 0; }
    size_t ram_pool_bytes() const { return static_cast<size_t>(num_slots_) * kPageBytes; }

private:
    struct SlotMeta {
        int16_t layer_slot = -1;
        int32_t gid = -1;
        uint16_t pin_cnt = 0;
        uint8_t ref_bit = 0;
        uint8_t dirty = 0;
    };
    struct IoReq {
        int16_t layer_slot;
        int32_t gid;
        int32_t slot;
    };

    void io_thread_loop();
    void launch_io_async(bool is_write);
    void wait_io_done(double* wait_acc_ms);
    void flush_dirty_batch(int first_victim);
    int evict_or_alloc_slot();

    int num_layers_ = 0;
    int max_groups_ = 0;
    int num_slots_ = 0;
    int free_cursor_ = 0;
    int used_slots_ = 0;
    int clock_hand_ = 0;

    int fd_ = -1;
    uint8_t* pool_mem_ = nullptr;
    std::vector<int32_t> page_table_;  // [num_layers * max_groups], -1 => on Optane / absent
    std::vector<SlotMeta> slots_;      // [num_slots]

    struct io_uring ring_{};
    bool ring_init_ = false;
    std::thread io_thread_;
    std::atomic<bool> io_stop_{false};
    std::atomic<bool> io_busy_{false};
    std::atomic<uint64_t> wave_epoch_{0};
    std::atomic<bool> io_sleeping_{false};
    std::atomic<bool> waiter_sleeping_{false};
    bool io_op_is_write_ = false;
    int io_err_ = 0;
    std::vector<IoReq> io_reqs_;
};

// Exact Qwen4 N-gram hash matching codec.py compute_qwen4_ngram_ids_np
void compute_qwen4_ngram_ids_single(
    int64_t token_id,
    int64_t* prev_ctx,             // [ngram_size - 1], updated in-place
    const int64_t* layer_mult,     // [ngram_size]
    const int64_t* head_vsizes,    // [(ngram_size - 1) * heads_per_ngram]
    const int64_t* head_offsets,   // [(ngram_size - 1) * heads_per_ngram]
    int64_t eos_token_id,
    int ngram_size,
    int heads_per_ngram,
    int64_t* out_ngram_ids);       // [(ngram_size - 1) * heads_per_ngram]

}  // namespace lamq
