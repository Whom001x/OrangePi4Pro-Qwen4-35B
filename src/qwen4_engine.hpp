#pragma once

#include "direct_io.hpp"
#include "lamq_kernels.hpp"
#include "safetensors.hpp"
#include "sdot_dense.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lamq {

struct Qwen4Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int hc_count = 4;
    int hc_lowrank = 256;
    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    bool gate_sigmoid = true;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;
    float rms_norm_eps = 1e-6f;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int indexer_kv_heads = 1;
    int indexer_n_heads = 4;
    int ple_layer_idx = 1;  // ple_layer_ids = [2] -> 0-based layer_idx = 1
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t eos_token_id = 248044;
    std::vector<int> stop_token_ids = {248046, 248044};
    std::vector<bool> is_full_attn;

    bool is_stop_token(int tid) const {
        for (int sid : stop_token_ids) {
            if (tid == sid) return true;
        }
        return tid == static_cast<int>(eos_token_id);
    }
};

struct PackedLinear {
    const uint8_t* panel = nullptr;
    const uint8_t* cached_lm8 = nullptr;
    QuantFmt fmt = QuantFmt::LM8;
    int m = 0;
    int n = 0;
    const uint8_t* codes = nullptr;
    const uint16_t* scales_f16 = nullptr;
    const int8_t* s_in = nullptr;
    const float* lut_f32 = nullptr;
    const uint16_t* lut_f16 = nullptr;
    const uint8_t* lut_u8 = nullptr;
    float lut_i8_scale = 1.0f;
    bool dense_is_bf16 = true;
};

struct GatedResidual {
    int hc_count = 4;
    int hidden_size = 2048;
    bool use_combine = true;
    bool is_dense_bf16 = false;
    std::vector<float> hc_norm_f32;
    const uint16_t* block_inject_bf16 = nullptr;  // [4, 8192]
    const uint16_t* dense_down_bf16 = nullptr;    // final_mixer only
    const uint16_t* dense_up_bf16 = nullptr;      // final_mixer only
    PackedLinear down;
    PackedLinear up;
};

struct HotExpertSlab {
    QuantFmt fmt = QuantFmt::RTR2;
    const uint32_t* codes = nullptr;    // [num_hot, M, wpr]
    const uint16_t* scales = nullptr;   // [num_hot, M]
    const uint8_t* s_in_bits = nullptr; // dn only: [num_hot, I/8]
    size_t codes_stride_u32 = 0;        // M * wpr
    size_t scales_stride = 0;           // M
    size_t sin_stride = 0;              // I/8
    const float* lut_f32 = nullptr;
    const uint16_t* lut_f16 = nullptr;
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_full_attn = false;
    bool has_ple = false;
    SafeTensorsFile packed_st;
    std::unique_ptr<Lm8Cache> lm8_cache;
    std::unique_ptr<Lm8Cache> panel_cache, quad_cache;

    GatedResidual attn_hc;
    GatedResidual mlp_hc;

    // PLE (layer 1)
    PackedLinear ple_key_proj;
    PackedLinear ple_value_proj;
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv;
    std::vector<float> ple_conv_w;  // [4, 8192] transposed for fast decode
    int64_t ple_mult[8]{};
    int64_t ple_vsizes[32]{};
    int64_t ple_offsets[32]{};

    // GDN (linear_attention)
    PackedLinear in_proj_qkv;
    PackedLinear in_proj_z;
    PackedLinear out_proj;
    const uint16_t* in_proj_a_bf16 = nullptr;  // [32, 2048]
    const uint16_t* in_proj_b_bf16 = nullptr;  // [32, 2048]
    std::vector<float> conv_w;       // [4, 8192] transposed
    std::vector<float> A_exp_neg;    // [32]
    std::vector<float> dt_bias;      // [32]
    std::vector<float> gdn_norm_w;   // [128]

    // Full Attention + QSA
    PackedLinear q_proj, k_proj, v_proj, o_proj;
    std::vector<float> q_norm, k_norm;
    const uint16_t* idx_qk_bf16 = nullptr;  // [640, 2048]
    std::vector<float> idx_q_norm, idx_k_norm;

    // MoE
    const uint16_t* router_bf16 = nullptr;       // [256, 2048]
    const uint16_t* shared_gate_bf16 = nullptr;  // [1, 2048]
    PackedLinear shared_gate, shared_up, shared_down;

    const int8_t* gu_s_in = nullptr;     // [2048]
    const uint8_t* gu_fmt_ids = nullptr; // [256]
    const uint8_t* dn_fmt_ids = nullptr; // [256]
    const int32_t* gu_hot_slot = nullptr;// [256] (-1 if cold)
    const int32_t* dn_hot_slot = nullptr;// [256] (-1 if cold)
    std::unordered_map<int, HotExpertSlab> gu_slabs;  // keyed by fmt_id
    std::unordered_map<int, HotExpertSlab> dn_slabs;
};

struct HeadBucket {
    const uint8_t* panel = nullptr;
    QuantFmt fmt = QuantFmt::LM5;
    int m = 0;
    const int32_t* rows = nullptr;
    const uint8_t* codes = nullptr;
    const uint16_t* scales_f16 = nullptr;
    const int8_t* s_in = nullptr;
    const float* lut_f32 = nullptr;
    const uint16_t* lut_f16 = nullptr;
    const uint8_t* lut_u8 = nullptr;
    float lut_i8_scale = 1.0f;
    bool dense_is_bf16 = true;
};

// MFlashKV-inspired Q8_0 Tiered KV Cache:
//   - Committed 4-token QSA groups (4096 B exact) live in DirectKvStore (RAM Clock Pool + Optane O_DIRECT)
//   - Uncommitted tail/draft tokens live in a 32-token staging ring (32 KB/layer, zero disk traffic)
//   - Scales (token-major) & Q8_0 QSA compressed index grow dynamically on demand up to 64K!
struct FullAttnLayerCache {
    static constexpr int kStageSlots = 32;
    int cap = 0;
    int n_kv_heads = 2;
    int head_dim = 256;
    int idx_dim = 128;
    int gs = 4;

    int kv_slot = -1;               // 0..9 for Target FullAttn, 10 for MTP FullAttn
    int committed_groups = 0;       // [0 .. committed_groups-1] are immutable in kv_store
    DirectKvStore* kv_store = nullptr;

    // Uncommitted staging ring: [kStageSlots, n_kv_heads, 2(K,V), head_dim] = 32 KB/layer
    std::vector<int8_t> stage_kv;

    // Dynamically grown token-major scales: [sc_alloc_tokens, n_kv_heads, head_dim/32]
    int sc_alloc_tokens = 0;
    std::vector<uint16_t> k_sc, v_sc;

    // QSA indexer raw ring [8, 128] & dynamically grown Q8_0 compressed groups [cmp_alloc_groups, 128]
    std::vector<float> qsa_k_raw;
    int cmp_alloc_groups = 0;
    std::vector<int8_t> qsa_k_cmp_q8;
    std::vector<uint16_t> qsa_k_cmp_sc;

    void ensure_token_capacity(int pos) {
        int need_tok = pos + 1;
        if (need_tok > sc_alloc_tokens) {
            int new_cap = std::min(cap, std::max(512, ((need_tok + 1023) / 1024) * 1024));
            if (new_cap < need_tok) new_cap = need_tok;
            size_t sc_per_tok = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim / 32);
            k_sc.resize(static_cast<size_t>(new_cap) * sc_per_tok, 0);
            v_sc.resize(static_cast<size_t>(new_cap) * sc_per_tok, 0);
            sc_alloc_tokens = new_cap;
        }
        int need_grp = (pos / gs) + 1;
        if (need_grp > cmp_alloc_groups) {
            int max_grp = cap / gs;
            int new_g = std::min(max_grp, std::max(128, ((need_grp + 255) / 256) * 256));
            if (new_g < need_grp) new_g = need_grp;
            qsa_k_cmp_q8.resize(static_cast<size_t>(new_g) * static_cast<size_t>(idx_dim), 0);
            qsa_k_cmp_sc.resize(static_cast<size_t>(new_g) * static_cast<size_t>(idx_dim / 32), 0);
            cmp_alloc_groups = new_g;
        }
    }

    inline int8_t* stage_k_ptr(int pos, int kvh) {
        size_t off = (static_cast<size_t>(pos & (kStageSlots - 1)) * static_cast<size_t>(n_kv_heads) + kvh) * 2ULL * head_dim;
        return stage_kv.data() + off;
    }
    inline const int8_t* stage_k_ptr(int pos, int kvh) const {
        size_t off = (static_cast<size_t>(pos & (kStageSlots - 1)) * static_cast<size_t>(n_kv_heads) + kvh) * 2ULL * head_dim;
        return stage_kv.data() + off;
    }
    inline int8_t* stage_v_ptr(int pos, int kvh) {
        return stage_k_ptr(pos, kvh) + head_dim;
    }
    inline const int8_t* stage_v_ptr(int pos, int kvh) const {
        return stage_k_ptr(pos, kvh) + head_dim;
    }
    inline uint16_t* k_sc_ptr(int pos, int kvh) {
        size_t blk = static_cast<size_t>(head_dim / 32);
        return k_sc.data() + (static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads) + kvh) * blk;
    }
    inline const uint16_t* k_sc_ptr(int pos, int kvh) const {
        size_t blk = static_cast<size_t>(head_dim / 32);
        return k_sc.data() + (static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads) + kvh) * blk;
    }
    inline uint16_t* v_sc_ptr(int pos, int kvh) {
        size_t blk = static_cast<size_t>(head_dim / 32);
        return v_sc.data() + (static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads) + kvh) * blk;
    }
    inline const uint16_t* v_sc_ptr(int pos, int kvh) const {
        size_t blk = static_cast<size_t>(head_dim / 32);
        return v_sc.data() + (static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads) + kvh) * blk;
    }
};

struct Qwen4State {
    int seen_tokens = 0;
    int max_seq = 2048;
    // Layer 1 PLE state
    int64_t ple_ctx[8]{};
    std::vector<float> ple_conv;  // [st_len, 8192]
    // 30 GDN layers
    std::unordered_map<int, std::vector<float>> gdn_conv; // [3, 8192]
    std::unordered_map<int, std::vector<float>> gdn_rec;  // [32, 128, 128] (~2 MB/layer)
    // 10 FullAttn layers
    std::unordered_map<int, FullAttnLayerCache> fa_cache;
};

struct StepTiming {
    double total_ms = 0.0;
    double embed_ple_ms = 0.0;
    double attn_hc_ms = 0.0;
    double moe_total_ms = 0.0;
    double moe_io_wait_ms = 0.0;
    double head_ms = 0.0;
    int cold_experts_read = 0;
    int hot_experts_hit = 0;
    int lru_experts_hit = 0;
    int pruned_experts = 0;
    uint64_t active_k_sum = 0;
    uint64_t active_k_cnt = 0;
    uint64_t cold_bytes_read = 0;
};

struct SpecRoundStats {
    int n_drafted = 0;
    int n_matched = 0;
    int n_relaxed = 0;
    int n_emitted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_sync_ms = 0.0;
    StepTiming verify_timing;
};

struct NativeMtpBundle {
    bool loaded = false;
    SafeTensorsFile luts_st;
    SafeTensorsFile steering_st;
    std::unordered_map<std::string, std::vector<float>> luts_f32;
    std::unordered_map<std::string, std::vector<uint16_t>> luts_f16;
    std::unordered_map<std::string, QuantLutI8> luts_i8;

    std::vector<float> pre_fc_norm_emb;  // [2048]
    std::vector<float> pre_fc_norm_hid;  // [8192]
    const uint16_t* fc_emb_bf16 = nullptr; // [2048, 2048]
    const uint16_t* fc_hid_bf16 = nullptr; // [2048, 2048]

    LayerWeights layer;
    GatedResidual final_mixer;

    // 1-layer FullAttn cache + tiny 32-slot raw QSA ring for O(1) truncate (16 KB vs 32 MB at 64K!)
    static constexpr int kMtpRawRing = 32;
    FullAttnLayerCache kv_cache;
    int seen_tokens = 0;
    std::vector<float> qsa_raw_ring;  // [32, 128]
};

// Verify rollback state (only allocated when MTP is loaded!)
struct VerifyRollbackState {
    int gdn_pending = 0;
    int start_pos = 0;
    int batch_len = 0;
    int64_t ple_ctx_before[8]{};
    std::vector<float> ple_conv_before;
    std::vector<int> ple_tokens;
    std::vector<float> ple_gv_norm;  // [B, 8192]

    std::unordered_map<int, std::vector<float>> gdn_conv_before; // [3, qkv_dim]
    std::unordered_map<int, std::vector<float>> gdn_qkv_hist;    // [B, qkv_dim]
    std::unordered_map<int, std::vector<float>> gdn_k_hist;      // [B, 16*128]
    std::unordered_map<int, std::vector<float>> gdn_delta;       // [B, 32*128]
    std::unordered_map<int, std::vector<float>> gdn_dec_hist;    // [B, 32]

    std::unordered_map<int, std::vector<float>> fa_qsa_raw_before; // [8, 128]
    std::unordered_map<int, std::vector<float>> fa_qsa_ik_hist;    // [B, 128]
};

class Qwen4Engine {
public:
    Qwen4Engine(const std::string& model_dir,
                const std::string& router_mode = "stock",
                int num_threads = 8,
                size_t cold_cache_mb = 640,
                size_t ple_ram_mb = 16,
                bool fast_f16 = false,
                bool use_sdot = true,
                int max_seq = 2048,
                size_t kv_cache_mb = 96,
                const std::string& kv_swap_path = "/mnt/optane/lamq_kv_swap.bin",
                size_t kv_pool_pages = 0);
    ~Qwen4Engine();

    void reset_state();
    void set_router_mode(const std::string& mode);
    void set_indexer_budget(int budget) { if (budget > 0) cfg_.indexer_budget = budget; }

    // Load 374MB Native MTP speculative drafter bundle (qwen4-mtp-1)
    void load_mtp(const std::string& mtp_dir);
    bool has_mtp() const { return mtp_.loaded; }
    const DirectColdStore* cold_store() const { return cold_store_.get(); }
    const DirectKvStore* kv_store() const { return kv_store_.get(); }
    void set_verify_top_k(int k) { verify_top_k_ = k; }
    int verify_top_k() const { return (verify_top_k_ > 0 && verify_top_k_ < cfg_.num_experts_per_tok) ? verify_top_k_ : cfg_.num_experts_per_tok; }
    void set_verify_min_prob(float p) { verify_min_prob_ = (p > 0.0f) ? p : 0.0f; }
    float verify_min_prob() const { return verify_min_prob_; }
    void set_verify_min_k(int k) { verify_min_k_ = (k > 0) ? k : 4; }
    int verify_min_k() const { return verify_min_k_; }
    void set_verify_keep_cached(bool on) { verify_keep_cached_ = on; }
    bool verify_keep_cached() const { return verify_keep_cached_; }
    void set_draft_slack(float v) { draft_slack_ = (v > 0.0f && v <= 14.0f) ? v : 0.0f; }
    float draft_slack() const { return draft_slack_; }

    struct DetailedProfile {
        bool on = false;
        double dense_hc_ms = 0;
        double dense_gdn_proj_ms = 0;
        double dense_gdn_conv_ms = 0;
        double dense_gdn_rec_ms = 0;
        double dense_fa_proj_ms = 0;
        double dense_fa_sdpa_ms = 0;
        double dense_fa_qsa_ms = 0;
        double dense_fa_kv_io_ms = 0;
        double moe_router_ms = 0;
        double moe_submit_ms = 0;
        double moe_shared_ms = 0;
        double moe_rht_ms = 0;
        double moe_rtr2_ms = 0;
        double moe_rtr3_ms = 0;
        double moe_rtr4_ms = 0;
        double moe_fused_gu_ms = 0;
        double moe_fused_dn_ms = 0;
        uint64_t moe_rtr2_calls = 0, moe_rtr3_calls = 0, moe_rtr4_calls = 0;
        uint64_t moe_fused_batches = 0, moe_fused_experts = 0;
        uint64_t moe_m1_calls = 0, moe_m2plus_calls = 0;
        double router_rank_prob_sum[8] = {};
        uint64_t router_rank_cnt = 0;
    };
    void set_profile(bool on) {
        prof_ = DetailedProfile{};
        prof_.on = on;
        pool_.set_profile(on);
    }
    void dump_profile(int rounds) const;

    // Feed one token -> returns logits[vocab_size] (if compute_logits=true)
    const std::vector<float>& step(int token_id, bool compute_logits = true, StepTiming* timing = nullptr);

    // Batched forward for B tokens (used for fast prefill and speculative verify)
    // Returns logits_batch: [B, vocab_size] if !logits_last_only else [1, vocab_size]
    void step_batch(const int* token_ids, int B,
                    bool compute_logits, bool logits_last_only, bool record_verify,
                    StepTiming* timing = nullptr,
                    std::vector<float>* wide_hidden_out = nullptr,
                    std::vector<float>* logits_out = nullptr);

    // Batched prefill (supports incremental continuation when state_.seen_tokens > 0,
    // automatically syncing Native MTP cache if loaded) -> returns next sampled token
    int prefill_and_sample(const std::vector<int>& prompt_ids,
                           int batch_size = 4,
                           float temperature = 0.0f,
                           int top_k = 40,
                           uint64_t* rng_state = nullptr,
                           StepTiming* timing = nullptr);

    // Single-token step that also advances Native MTP KV cache & h_cur_ (for daemon/tail parity)
    int step_and_sync_mtp(int token_id,
                          float temperature = 0.0f,
                          int top_k = 40,
                          uint64_t* rng_state = nullptr,
                          StepTiming* timing = nullptr);

    // One lossless speculative decode round using Native MTP (greedy verification)
    std::vector<int> speculative_round(int next_id, int draft_steps, int mtp_max_bucket,
                                       int remaining_tokens, SpecRoundStats* stats = nullptr,
                                       const std::vector<int>* prefix = nullptr);

    // Greedy argmax or temperature/top-k sample from last logits
    int sample_next(float temperature = 0.0f, int top_k = 40, uint64_t* rng_state = nullptr) const;

    const Qwen4Config& config() const { return cfg_; }
    bool is_stop_token(int tid) const { return cfg_.is_stop_token(tid); }
    int seen_tokens() const { return state_.seen_tokens; }

    // 1:1 synthetic 40-layer Optane I/O + NEON compute benchmark (runs without full 20GB download)
    static void run_synthetic_optane_benchmark(const std::string& optane_dir,
                                               int num_threads,
                                               bool fast_f16,
                                               bool use_sdot,
                                               const std::string& mode);

private:
    void load_luts(const std::string& model_dir);
    void load_head(const std::string& model_dir);
    void load_layers(const std::string& model_dir);
    void init_rope(int max_len);

    void run_linear(const PackedLinear& lin, const float* x, float* y, bool accumulate = false, float wmul = 1.0f);
    void run_linear_batch(const PackedLinear& lin, const float* x, float* y, int y_stride, int B,
                          bool accumulate = false, const float* wmuls = nullptr);
    void run_linear_prerot(const PackedLinear& lin, const float* xr, const uint16_t* xr_f16,
                           float* y, bool accumulate = false, float wmul = 1.0f);
    void run_gated_residual(const GatedResidual& hc, const float* h_in, float* mixed_out, float* inj_out);
    void run_gated_residual_batch(const GatedResidual& hc, const float* h_in, int B, float* mixed_out, float* inj_out);
    void run_ple(const LayerWeights& L, int token_id, float* h_wide);
    void run_ple_batch(const LayerWeights& L, const int* token_ids, int B, float* h_wide_batch, bool record_verify);
    void run_gdn(const LayerWeights& L, const float* x, float* out);
    void run_gdn_batch(const LayerWeights& L, const float* x_batch, int B, float* out_batch, bool record_verify);
    void run_full_attn(const LayerWeights& L, const float* x, float* out, int pos);
    void run_full_attn_batch(const LayerWeights& L, FullAttnLayerCache& fc, const float* x_batch, int B,
                             float* out_batch, int start_pos, int rope_start_pos,
                             bool record_verify, std::vector<float>* mtp_qsa_hist = nullptr);
    void run_moe(const LayerWeights& L, const float* x, float* out, StepTiming* timing);
    void run_moe_batch(const LayerWeights& L, const float* x_batch, int B, float* out_batch,
                       const std::unordered_map<std::string, QuantLutI8>& luts_i8_map,
                       const std::unordered_map<std::string, std::vector<float>>& luts_f32_map,
                       const std::unordered_map<std::string, std::vector<uint16_t>>& luts_f16_map,
                       bool has_cold, bool allow_prune, StepTiming* timing);
    void run_lm_head(const float* x, float* logits);
    void run_lm_head_batch(const float* x_batch, int B, float* logits_batch, int max_bucket = -1);
    int run_lm_head_argmax(const float* x, int max_bucket = -1, float* margin = nullptr);
    void select_draft_blocks(int max_bucket);

    void commit_layer_kv_groups(FullAttnLayerCache& fc, int committed_tokens);
    void commit_all_fa_kv_groups(int committed_tokens);
    void commit_verify(int n_keep, int B);
    void flush_gdn();
    void mtp_step_batch(const float* tok_embs, const float* h_wide_in, int B,
                        bool compute_mixed, float* mixed_out, float* h_wide_out);
    void mtp_truncate(int pos);

    Qwen4Config cfg_;
    bool fast_f16_ = false;
    bool use_sdot_ = true;
    std::string active_router_mode_ = "stock";

    HeteroThreadPool pool_;
    SafeTensorsFile luts_st_;
    SafeTensorsFile steering_st_;
    SafeTensorsFile head_st_;
    Lm8Cache head_panel_;

    std::unordered_map<std::string, std::vector<float>> luts_f32_;
    std::unordered_map<std::string, std::vector<uint16_t>> luts_f16_;
    std::unordered_map<std::string, QuantLutI8> luts_i8_;

    std::unique_ptr<DirectEmbedding> embed_;
    std::unique_ptr<DirectPLEReader> ple_;
    std::unique_ptr<DirectColdStore> cold_store_;
    std::unique_ptr<DirectKvStore> kv_store_;
    std::unordered_map<int, int> fa_layer_to_kv_slot_;

    std::vector<LayerWeights> layers_;
    GatedResidual final_mixer_;
    std::vector<HeadBucket> head_buckets_;

    // Precomputed folded RoPE tables [max_seq, rot_half_] (50% less RAM at 64K!)
    int rot_dim_ = 64;
    int rot_half_ = 32;
    std::vector<float> cos_table_, sin_table_;

    Qwen4State state_;
    std::vector<float> logits_;

    // Reusable scratch buffers (zero per-step heap allocations!)
    std::vector<float> scr_h_, scr_hnorm_, scr_rht_, scr_xrev_, scr_qkv_, scr_z_, scr_attn_out_;
    std::vector<float> scr_moe_out_, scr_sh_g_, scr_sh_u_, scr_sh_mid_, scr_gu_, scr_mid_, scr_dn_rht_, scr_dn_rev_;
    std::vector<uint16_t> scr_f16_, scr_xrev_f16_, scr_dn_rev_f16_;
    std::vector<int8_t> scr_q8_, scr_xrev_q8_, scr_dn_rev_q8_;
    std::vector<float> scr_q8_sc_, scr_xrev_sc_, scr_dn_rev_sc_;

    NativeMtpBundle mtp_;
    VerifyRollbackState vrb_;
    std::vector<float> h_cur_;  // [8192] last pre-mixer wide hidden state for MTP
    float draft_slack_ = 0.f; // zero selects strict greedy verification
    std::vector<std::vector<int>> draft_blocks_;
    std::vector<int> reply_tokens_;
    int protect_rounds_=0;
    bool protect_moe_=false;
    int verify_top_k_ = 0;          // 0 or >=8 => lossless full top-8; 6 => cap verify experts
    float verify_min_prob_ = 0.0f;  // >0 => dynamic probability threshold pruning on verify
    int verify_min_k_ = 4;          // floor experts per token when verify_min_prob_ > 0
    bool verify_keep_cached_ = true;// retain Hot/LRU/batch-shared tail experts for 0 Optane I/O
    DetailedProfile prof_;
};

}  // namespace lamq
