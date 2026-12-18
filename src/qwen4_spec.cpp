// Round 3: Batched B-Token Target Forward, Cross-Token MoE Deduplication,
// Exact Speculative Rollback, and 374MB Native MTP Speculative Decoding.
#include "qwen4_engine.hpp"
#include "sdot_tile.hpp"
#include "gdn_commit.hpp"
#include "hetero.hpp"
#include "flow.hpp"
#include "dispatch.hpp"
#include "coverage.hpp"
#include "twin.hpp"
#include "lanes.hpp"
#include "trunk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace lamq {

static float env_float(const char* key,float def) {
    const char* s=std::getenv(key);
    return s ? std::strtof(s,nullptr) : def;
}

static std::vector<float> spec_load_tv_f32(const TensorView& tv) {
    int64_t n = tv.numel();
    std::vector<float> out(n);
    if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.data, static_cast<size_t>(n) * 4);
    } else if (tv.dtype == "BF16") {
        convert_bf16_to_f32(tv.ptr<uint16_t>(), out.data(), static_cast<int>(n));
    } else if (tv.dtype == "F16") {
        convert_f16_to_f32(tv.ptr<uint16_t>(), out.data(), static_cast<int>(n));
    } else {
        throw std::runtime_error("Unsupported float dtype in MTP: " + tv.dtype);
    }
    return out;
}

static inline float spec_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float spec_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float spec_softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

static const char* spec_fmt_id_to_name(int fid) {
    switch (fid) {
        case 0: return "rtr1"; case 1: return "rtr2"; case 2: return "rtr3"; case 3: return "rtr4";
        case 4: return "lm4";  case 5: return "lm5";  case 6: return "lm6";  case 7: return "lm8";
        case 8: return "nvfp4r"; case 9: return "fp16"; case 10: return "mean";
        case 11: return "rtr1p5"; case 12: return "rtr2p25"; case 13: return "rtr2p5";
        case 14: return "rtr2p75"; case 15: return "rtr3p5"; case 16: return "rtr5";
        default: throw std::runtime_error("Unknown fmt_id in spec");
    }
}

static inline void spec_apply_rope(float* v, const float* cos_p, const float* sin_p, int rot_dim) {
    int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        float x0 = v[i], x1 = v[i + half];
        float cv = cos_p[i], sv = sin_p[i];
        v[i]        = x0 * cv - x1 * sv;
        v[i + half] = x1 * cv + x0 * sv;
    }
}

static inline int argmax_f32(const float* v, int n) {
    int best = 0;
    float best_v = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > best_v) { best_v = v[i]; best = i; }
    }
    return best;
}

Qwen4Engine::~Qwen4Engine() {
    rankpack::memo=rankpack::Cache{};
    if(mtp_.loaded)lanes.shutdown();
}

// ============================================================================
// Load 374MB Native MTP Bundle (qwen4-mtp-1) + Allocate Rollback Buffers
// ============================================================================
void Qwen4Engine::load_mtp(const std::string& mtp_dir) {
    std::ifstream mf(mtp_dir + "/manifest.json");
    if (!mf.is_open()) throw std::runtime_error("Cannot open MTP manifest.json in " + mtp_dir);
    auto manifest = nlohmann::json::parse(mf);
    if (manifest.value("format", std::string("")) != "qwen4-mtp-1") {
        throw std::runtime_error("Expected qwen4-mtp-1 format in " + mtp_dir);
    }

    // 1. Load MTP LUTs & Steering
    mtp_.luts_st.open(mtp_dir + "/luts.safetensors", true);
    for (const auto& kv : mtp_.luts_st.all()) {
        auto f32 = spec_load_tv_f32(kv.second);
        std::vector<uint16_t> f16(f32.size());
        convert_f32_to_f16(f32.data(), f16.data(), static_cast<int>(f32.size()));
        auto qi8 = quantize_lut_i8(f32.data(), static_cast<int>(f32.size()));
        mtp_.luts_f32.emplace(kv.first, std::move(f32));
        mtp_.luts_f16.emplace(kv.first, std::move(f16));
        mtp_.luts_i8.emplace(kv.first, std::move(qi8));
    }

    mtp_.steering_st.open(mtp_dir + "/steering.safetensors", true);
    mtp_.pre_fc_norm_emb = spec_load_tv_f32(mtp_.steering_st.get("mtp.pre_fc_norm_embedding.weight"));
    mtp_.pre_fc_norm_hid = spec_load_tv_f32(mtp_.steering_st.get("mtp.pre_fc_norm_hidden.weight"));
    if (static_cast<int>(mtp_.pre_fc_norm_hid.size()) == cfg_.hidden_size) {
        std::vector<float> rep(cfg_.hc_count * cfg_.hidden_size);
        for (int c = 0; c < cfg_.hc_count; ++c) {
            std::memcpy(rep.data() + static_cast<size_t>(c) * cfg_.hidden_size,
                        mtp_.pre_fc_norm_hid.data(), static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
        }
        mtp_.pre_fc_norm_hid = std::move(rep);
    }
    mtp_.fc_emb_bf16 = mtp_.steering_st.get("mtp.fc_embedding.weight").ptr<uint16_t>();
    mtp_.fc_hid_bf16 = mtp_.steering_st.get("mtp.fc_hidden.weight").ptr<uint16_t>();

    // 2. Final mixer
    mtp_.final_mixer.hc_count = cfg_.hc_count;
    mtp_.final_mixer.hidden_size = cfg_.hidden_size;
    mtp_.final_mixer.use_combine = false;
    mtp_.final_mixer.is_dense_bf16 = true;
    mtp_.final_mixer.hc_norm_f32 = spec_load_tv_f32(mtp_.steering_st.get("mtp.hyper_connection_mixer.hc_norm.weight"));
    mtp_.final_mixer.dense_down_bf16 = mtp_.steering_st.get("mtp.hyper_connection_mixer.input_mix_weight_down.weight").ptr<uint16_t>();
    mtp_.final_mixer.dense_up_bf16   = mtp_.steering_st.get("mtp.hyper_connection_mixer.input_mix_weight_up.weight").ptr<uint16_t>();

    // 3. Single Full-Attention + 256-Hot-RTR3-Expert MTP Layer
    std::ifstream lmf(mtp_dir + "/layer_00_meta.json");
    if (!lmf.is_open()) throw std::runtime_error("Cannot open MTP layer_00_meta.json");
    auto lmeta = nlohmann::json::parse(lmf);

    auto& L = mtp_.layer;
    L.layer_idx = 0;
    L.is_full_attn = true;
    L.has_ple = false;
    L.packed_st.open(mtp_dir + "/layer_00_packed.safetensors", false);
    if (use_sdot_ && mtp_.luts_i8.count("lm8") && !std::getenv("LAMQ_NO_MTP_LM8")) {
        auto cache=std::make_unique<Lm8Cache>();
        if(cache->open(mtp_dir+"/.lamq-lm8-v1/layer_00.q8",
                       mtp_dir+"/layer_00_packed.safetensors",mtp_.luts_i8.at("lm8").table.data())) {
            L.lm8_cache=std::move(cache);
            std::fprintf(stderr,"[lamq-opi] SDOT native MTP LM8 cache enabled\n");
        }
    }

    const std::string pref = "mtp.layers.0";
    auto mk_lin = [&](const std::string& sub) -> PackedLinear {
        if (sub == "self_attn.k_proj" || sub == "self_attn.v_proj") {
            const auto& tv = mtp_.steering_st.get(pref + "." + sub + ".weight");
            PackedLinear pl;
            pl.fmt = QuantFmt::FP16;
            pl.m = static_cast<int>(tv.shape[0]);
            pl.n = static_cast<int>(tv.shape[1]);
            pl.codes = tv.data;
            pl.dense_is_bf16 = (tv.dtype == "BF16");
            return pl;
        }
        const auto& info = lmeta.at("linears").at(sub);
        std::string fmt_s = info.at("fmt").get<std::string>();
        PackedLinear pl;
        pl.fmt = parse_fmt(fmt_s.c_str());
        pl.m = info.at("shape")[0].get<int>();
        pl.n = info.at("shape")[1].get<int>();
        std::string kp = "lin." + sub + ".";
        if (pl.fmt == QuantFmt::FP16) {
            const auto& tv = L.packed_st.get(kp + "dense");
            pl.codes = tv.data;
            pl.dense_is_bf16 = (tv.dtype == "BF16");
        } else {
            pl.codes = L.packed_st.get(kp + "codes").data;
            pl.scales_f16 = L.packed_st.get(kp + "scales").ptr<uint16_t>();
            if (L.packed_st.has(kp + "s_in")) pl.s_in = L.packed_st.get(kp + "s_in").ptr<int8_t>();
            pl.lut_f32 = mtp_.luts_f32.at(fmt_s).data();
            pl.lut_f16 = mtp_.luts_f16.at(fmt_s).data();
            pl.lut_u8  = mtp_.luts_i8.at(fmt_s).table.data();
            pl.lut_i8_scale = mtp_.luts_i8.at(fmt_s).scale;
            if(L.lm8_cache && pl.fmt==QuantFmt::LM8)
                pl.cached_lm8=L.lm8_cache->lookup(L.packed_st.byte_offset(pl.codes),size_t(pl.m)*pl.n);
        }
        return pl;
    };

    auto init_hc = [&](GatedResidual& hc, const std::string& name) {
        hc.hc_count = cfg_.hc_count;
        hc.hidden_size = cfg_.hidden_size;
        hc.use_combine = true;
        hc.is_dense_bf16 = false;
        hc.hc_norm_f32 = spec_load_tv_f32(mtp_.steering_st.get(pref + "." + name + ".hc_norm.weight"));
        hc.block_inject_bf16 = mtp_.steering_st.get(pref + "." + name + ".block_inject_weight.weight").ptr<uint16_t>();
        hc.down = mk_lin(name + ".input_mix_weight_down");
        hc.up   = mk_lin(name + ".input_mix_weight_up");
    };
    init_hc(L.attn_hc, "attn_hyper_connection");
    init_hc(L.mlp_hc,  "mlp_hyper_connection");

    L.q_proj = mk_lin("self_attn.q_proj");
    L.k_proj = mk_lin("self_attn.k_proj");
    L.v_proj = mk_lin("self_attn.v_proj");
    L.o_proj = mk_lin("self_attn.o_proj");
    L.q_norm = spec_load_tv_f32(mtp_.steering_st.get(pref + ".self_attn.q_norm.weight"));
    L.k_norm = spec_load_tv_f32(mtp_.steering_st.get(pref + ".self_attn.k_norm.weight"));
    L.idx_qk_bf16 = mtp_.steering_st.get(pref + ".self_attn.indexer.index_qk_proj.weight").ptr<uint16_t>();
    L.idx_q_norm = spec_load_tv_f32(mtp_.steering_st.get(pref + ".self_attn.indexer.q_layernorm.weight"));
    L.idx_k_norm = spec_load_tv_f32(mtp_.steering_st.get(pref + ".self_attn.indexer.k_layernorm.weight"));

    L.router_bf16      = mtp_.steering_st.get(pref + ".mlp.gate.weight").ptr<uint16_t>();
    L.shared_gate_bf16 = mtp_.steering_st.get(pref + ".mlp.shared_expert_gate.weight").ptr<uint16_t>();
    L.shared_gate = mk_lin("mlp.shared_expert.gate_proj");
    L.shared_up   = mk_lin("mlp.shared_expert.up_proj");
    L.shared_down = mk_lin("mlp.shared_expert.down_proj");

    L.gu_s_in     = L.packed_st.get("exp.gu.s_in").ptr<int8_t>();
    L.gu_fmt_ids  = L.packed_st.get("exp.gu.fmt").ptr<uint8_t>();
    L.dn_fmt_ids  = L.packed_st.get("exp.dn.fmt").ptr<uint8_t>();
    L.gu_hot_slot = L.packed_st.has("exp.gu.slot")
                    ? L.packed_st.get("exp.gu.slot").ptr<int32_t>()
                    : L.packed_st.get("exp.gu.hot_slot").ptr<int32_t>();
    L.dn_hot_slot = L.packed_st.has("exp.dn.slot")
                    ? L.packed_st.get("exp.dn.slot").ptr<int32_t>()
                    : L.packed_st.get("exp.dn.hot_slot").ptr<int32_t>();

    const auto& em = lmeta.at("experts");
    int H = cfg_.hidden_size;
    int I = cfg_.moe_intermediate_size;
    auto load_slabs = [&](const std::string& side, int m_dim, int n_dim,
                          std::unordered_map<int, HotExpertSlab>& dst) {
        const auto& fmts = em.at(side + "_formats");
        for (auto it = fmts.begin(); it != fmts.end(); ++it) {
            std::string fname = it.key();
            std::string sp = "exp." + side + "." + fname + ".";
            if (!L.packed_st.has(sp + "codes")) continue;
            HotExpertSlab sl;
            sl.fmt = parse_fmt(fname.c_str());
            sl.codes = L.packed_st.get(sp + "codes").ptr<uint32_t>();
            sl.scales = L.packed_st.get(sp + "scales").ptr<uint16_t>();
            if (side == "dn" && L.packed_st.has(sp + "s_in_bits")) {
                sl.s_in_bits = L.packed_st.get(sp + "s_in_bits").ptr<uint8_t>();
                sl.sin_stride = static_cast<size_t>(n_dim / 8);
            }
            sl.codes_stride_u32 = static_cast<size_t>(m_dim) * rtr_wpr(n_dim, sl.fmt);
            sl.scales_stride = static_cast<size_t>(m_dim);
            sl.lut_f32 = mtp_.luts_f32.at(fname).data();
            sl.lut_f16 = mtp_.luts_f16.at(fname).data();
            dst.emplace(static_cast<int>(sl.fmt), sl);
        }
    };
    load_slabs("gu", 2 * I, H, L.gu_slabs);
    load_slabs("dn", H, I, L.dn_slabs);

    // 4. Initialize 1-layer MTP Tiered KV cache (shares DirectKvStore slot N_FA) & 32-slot raw ring
    int gs = cfg_.indexer_compress_ratio;
    int cap = ((state_.max_seq + gs - 1) / gs) * gs;
    auto& fc = mtp_.kv_cache;
    fc.cap = cap;
    fc.n_kv_heads = cfg_.num_key_value_heads;
    fc.head_dim = cfg_.head_dim;
    fc.idx_dim = cfg_.indexer_head_dim;
    fc.gs = gs;
    fc.kv_slot = static_cast<int>(fa_layer_to_kv_slot_.size());
    fc.committed_groups = 0;
    fc.kv_store = kv_store_.get();
    size_t stage_bytes = static_cast<size_t>(FullAttnLayerCache::kStageSlots) *
                         static_cast<size_t>(fc.n_kv_heads) * 2ULL * static_cast<size_t>(fc.head_dim);
    fc.stage_kv.assign(stage_bytes, 0);
    fc.sc_alloc_tokens = 0;
    fc.cmp_alloc_groups = 0;
    fc.k_sc.clear();
    fc.v_sc.clear();
    fc.qsa_k_cmp_q8.clear();
    fc.qsa_k_cmp_sc.clear();
    fc.qsa_k_raw.assign(static_cast<size_t>(8) * fc.idx_dim, 0.0f);
    fc.ensure_token_capacity(0);
    mtp_.qsa_raw_ring.assign(static_cast<size_t>(NativeMtpBundle::kMtpRawRing) * fc.idx_dim, 0.0f);
    mtp_.seen_tokens = 0;
    mtp_.loaded = true;
    if (cfg_.num_experts==256 && cfg_.hidden_size==2048 && cfg_.shared_expert_intermediate_size==512 && use_sdot_)
        lanes.init(layers_);
    if(std::getenv("LAMQ_TRI"))lanes.bind_tri(layers_,mtp_.fc_hid_bf16,mtp_.fc_emb_bf16);
    if(std::getenv("LAMQ_MTP_PLUGIN")) active_fusion(mtp_.fc_emb_bf16);

    if (cfg_.linear_key_head_dim!=128 || cfg_.linear_value_head_dim!=128)
        throw std::runtime_error("native MTP requires 128-wide GDN heads");
    h_cur_.assign(static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size, 0.0f);
}

// ============================================================================
// Batched Linear Projection (B tokens share weight loads & vqtbl unpacks!)
// ============================================================================
void Qwen4Engine::run_linear_batch(const PackedLinear& lin, const float* x, float* y, int y_stride, int B,
                                   bool accumulate, const float* wmuls) {
    if (B == 1) {
        run_linear(lin, x, y, accumulate, wmuls ? wmuls[0] : 1.0f);
        return;
    }
    int chunk = std::max(16, std::min(64, lin.m / 24));
    if (lin.fmt == QuantFmt::FP16) {
        pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
            if (lin.dense_is_bf16)
                gemm_bf16_rows_batch(reinterpret_cast<const uint16_t*>(lin.codes), x, y, y_stride, wmuls, B, r0, r1, lin.n, accumulate);
            else
                gemm_f16_rows_batch(reinterpret_cast<const uint16_t*>(lin.codes), x, y, y_stride, wmuls, B, r0, r1, lin.n, accumulate);
        });
        return;
    }

    int nb = lin.n >> 6;
    if (use_sdot_ && (lin.n % 64 == 0) &&
        (lin.fmt == QuantFmt::LM4 || lin.fmt == QuantFmt::LM5 || lin.fmt == QuantFmt::LM6 || lin.fmt == QuantFmt::LM8)) {
        static thread_local std::vector<int8_t> xq8_tls;
        static thread_local std::vector<float> xsc_tls;
        xq8_tls.resize(static_cast<size_t>(B) * lin.n);
        xsc_tls.resize(static_cast<size_t>(B) * nb);
        int8_t* xq8_p = xq8_tls.data();
        float* xsc_p = xsc_tls.data();
        const size_t xq8_sz = xq8_tls.size();
        // Capture raw pointers on caller because workers have separate TLS!
        auto prep=[&](int lo,int hi){
            alignas(64) float local[8192];
            std::vector<float> extra;
            if(lin.n>8192)extra.resize(lin.n);
            float* xr=lin.n<=8192?local:extra.data();
            for(int t=lo;t<hi;++t){
                rht_in_f32(x+size_t(t)*lin.n,lin.s_in,xr,lin.n);
                quantize_x_q8_blk64(xr,xq8_p+size_t(t)*lin.n,xsc_p+size_t(t)*nb,lin.n);
            }
        };
        if(B>=3 && lin.n>=4096)pool_.parallel_for(B,1,prep);
        else prep(0,B);
        int bits = (lin.fmt == QuantFmt::LM8) ? 8 : (lin.fmt == QuantFmt::LM6 ? 6 : (lin.fmt == QuantFmt::LM5 ? 5 : 4));
        if (lin.panel) {
            int lim = 0;
            const size_t pbytes = size_t(lin.m) * size_t(lin.n);
            if (bits == 8 && pbytes >= (4u << 20)) {
                if (B <= 4) lim = 2;
                else if (B <= 6) lim = (lin.n >= 8192) ? 5 : 3;
                else if (B <= 8) lim = (lin.n >= 8192) ? 0 : 4;
                else lim = 0;
            } else if (bits == 6 && B == 1 && pbytes >= (4u << 20)) {
                lim = 4;
            }
            pool_.parallel_for(lin.m/4, lin.n>=8192 ? 2 : lin.n<=512 ? 32 : 8, [&](int a, int b) {
                panel_sdot(lin.panel,lin.scales_f16,lin.lut_u8,lin.lut_i8_scale,
                           xq8_p,xsc_p,y,y_stride,wmuls,B,a*4,b*4,lin.n,bits,accumulate);
            }, lim);
            return;
        }
        if (lin.cached_lm8 || bits == 6) {
            if (bits == 6) shuffle_lm6_x(xq8_p, xq8_sz);
            if ((bits == 6 || lin.n == 8192) && (B == 4 || B == 5 || B == 10)) {
                const int width = B == 4 ? 4 : 5;
                const int groups = B / width;
                std::vector<int8_t> x4(size_t(4) * groups * lin.n);
                std::vector<float> xs4(size_t(4) * groups * nb);
                for (int g=0; g<groups; ++g)
                    tile::pack4(xq8_p+g*width*lin.n, xsc_p+g*width*nb,
                                x4.data()+g*4*lin.n, xs4.data()+g*4*nb, lin.n);
                auto fn = width == 4 ? (bits == 6 ? tile::project<4,true> : tile::project<4,false>)
                                     : (bits == 6 ? tile::project<5,true> : tile::project<5,false>);
                pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
                    for (int g=0; g<groups; ++g) {
                        int t = g*width;
                        fn(lin.cached_lm8 ? lin.cached_lm8 : lin.codes, lin.scales_f16, lin.lut_u8,
                           lin.lut_i8_scale, x4.data()+g*4*lin.n, xs4.data()+g*4*nb,
                           xq8_p+t*lin.n, xsc_p+t*nb, y+t*y_stride, y_stride,
                           wmuls ? wmuls+t : nullptr, r0,r1,lin.n,accumulate);
                    }
                });
                return;
            }
            static const int lm8_threads=std::clamp(int(env_float("LAMQ_LM8_THREADS",3)),0,8);
            const int team=(lin.cached_lm8 && B<=3 && lin.n>=2048 && lin.m>512) ? lm8_threads : 0;
            pool_.parallel_for(lin.m, (team && team<=3) ? 96 : chunk, [&](int r0, int r1) {
                dense_sdot(lin.cached_lm8 ? lin.cached_lm8 : lin.codes, lin.scales_f16,
                           bits == 6 ? lin.lut_u8 : nullptr, lin.lut_i8_scale,
                           xq8_p, xsc_p, y, y_stride, wmuls, B, r0, r1, lin.n, accumulate);
            },team);
            return;
        }
        pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
            gemm_lm_sdot_rows_batch(lin.codes, lin.scales_f16, lin.lut_u8, lin.lut_i8_scale,
                                    xq8_p, xsc_p, y, y_stride, wmuls, B, r0, r1, lin.n, bits, accumulate);
        });
        return;
    }

    for (int t = 0; t < B; ++t) {
        run_linear(lin, x + static_cast<size_t>(t) * lin.n,
                   y + static_cast<size_t>(t) * y_stride, accumulate, wmuls ? wmuls[t] : 1.0f);
    }
}

// ============================================================================
// Batched Gated Residual (4-stream Hyper-Connections)
// ============================================================================
void Qwen4Engine::run_gated_residual_batch(const GatedResidual& hc, const float* h_in, int B,
                                           float* mixed_out, float* inj_out) {
    if (B == 1) {
        run_gated_residual(hc, h_in, mixed_out, inj_out);
        return;
    }
    int C = hc.hc_count;
    int H = hc.hidden_size;
    int W = C * H;
    float inv_c = 1.0f / static_cast<float>(C);

    static thread_local std::vector<float> hn_scratch,lo_scratch,up_scratch;
    hn_scratch.resize(size_t(B)*W);
    // Capture pointers on the caller, because workers have separate TLS.
    float* hn=hn_scratch.data();
    auto preprocess=[&](int lo,int hi){
        for(int t=lo;t<hi;++t)
            qwen4_rms_norm_f32(h_in+size_t(t)*W,hc.hc_norm_f32.data(),hn+size_t(t)*W,W,H,cfg_.rms_norm_eps);
    };
    if(B>=4)pool_.parallel_for(B,1,preprocess);else preprocess(0,B);
    auto& hnorm=hn_scratch;

    int low_dim = hc.is_dense_bf16 ? cfg_.hc_lowrank : hc.down.m;
    lo_scratch.resize(size_t(B)*low_dim);up_scratch.resize(size_t(B)*W);
    auto& low=lo_scratch;auto& up_out=up_scratch;

    if (hc.is_dense_bf16) {
        pool_.parallel_for(low_dim, 16, [&](int r0, int r1) {
            gemm_bf16_rows_batch(hc.dense_down_bf16, hnorm.data(), low.data(), low_dim, nullptr, B, r0, r1, W, false);
        });
        hc_silu_scale_inplace_neon(low.data(), static_cast<int>(low.size()), inv_c);
        pool_.parallel_for(W, 128, [&](int r0, int r1) {
            gemm_bf16_rows_batch(hc.dense_up_bf16, low.data(), up_out.data(), W, nullptr, B, r0, r1, low_dim, false);
        });
    } else {
        run_linear_batch(hc.down, hnorm.data(), low.data(), low_dim, B, false, nullptr);
        hc_silu_scale_inplace_neon(low.data(), static_cast<int>(low.size()), inv_c);
        run_linear_batch(hc.up, low.data(), up_out.data(), W, B, false, nullptr);
        if (hc.use_combine && inj_out != nullptr) {
            alignas(64) float inj_stack[64];
            std::vector<float> inj_heap;
            float* inj_raw = (B * C <= 64) ? inj_stack : (inj_heap.resize(size_t(B) * C), inj_heap.data());
            gemm_bf16_rows_batch(hc.block_inject_bf16, hnorm.data(), inj_raw, C, nullptr, B, 0, C, W, false);
            for (int t = 0; t < B; ++t) {
                for (int c = 0; c < C; ++c) {
                    inj_out[t * 8 + c] = 2.0f * spec_sigmoid(inj_raw[t * C + c] * inv_c);
                }
            }
        }
    }

    float* up_data=up_out.data();
    auto mix=[&](int lo,int hi){
        for(int t=lo;t<hi;++t)
            hc_gated_mix_neon(hn+size_t(t)*W,up_data+size_t(t)*W,mixed_out+size_t(t)*H,C,H);
    };
    if(B>=3)pool_.parallel_for(B,1,mix);else mix(0,B);
}

// ============================================================================
// Batched Layer-1 PLE (with exact rollback recording)
// ============================================================================
void Qwen4Engine::run_ple_batch(const LayerWeights& L, const int* token_ids, int B,
                                float* h_wide_batch, bool record_verify) {
    int n_ng = (cfg_.ngram_size - 1) * cfg_.heads_per_ngram;
    int C = cfg_.hc_count;
    int H = cfg_.hidden_size;
    int W = C * H;

    if (record_verify) {
        std::memcpy(vrb_.ple_ctx_before, state_.ple_ctx, sizeof(vrb_.ple_ctx_before));
        vrb_.ple_conv_before = state_.ple_conv;
        vrb_.ple_tokens.assign(token_ids, token_ids + B);
        vrb_.ple_gv_norm.resize(static_cast<size_t>(B) * W);
    }

    std::vector<float> emb_batch(static_cast<size_t>(B) * H);
    for (int t = 0; t < B; ++t) {
        int64_t ng_ids[32];
        compute_qwen4_ngram_ids_single(token_ids[t], state_.ple_ctx, L.ple_mult, L.ple_vsizes, L.ple_offsets,
                                       cfg_.eos_token_id, cfg_.ngram_size, cfg_.heads_per_ngram, ng_ids);
        ple_->lookup_rows(ng_ids, n_ng, emb_batch.data() + static_cast<size_t>(t) * H);
    }

    std::vector<float> k_raw(static_cast<size_t>(B) * W);
    std::vector<float> val(static_cast<size_t>(B) * H);
    run_linear_batch(L.ple_key_proj, emb_batch.data(), k_raw.data(), W, B, false, nullptr);
    run_linear_batch(L.ple_value_proj, emb_batch.data(), val.data(), H, B, false, nullptr);

    float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    int k_c = cfg_.ple_conv_kernel_size;
    int dil = cfg_.ngram_size;
    int st_len = (k_c - 1) * dil;
    float* cbuf = state_.ple_conv.data();
    const float* cw = L.ple_conv_w.data();

    alignas(64) float k_norm[8192], q_norm[8192], gv[8192], gv_norm[8192];
    for (int t = 0; t < B; ++t) {
        float* hw = h_wide_batch + static_cast<size_t>(t) * W;
        const float* kr = k_raw.data() + static_cast<size_t>(t) * W;
        const float* vl = val.data() + static_cast<size_t>(t) * H;
        qwen4_rms_norm_f32(kr, L.ple_norm_key.data(), k_norm, W, H, cfg_.rms_norm_eps);
        qwen4_rms_norm_f32(hw, L.ple_norm_query.data(), q_norm, W, H, cfg_.rms_norm_eps);
        for (int c = 0; c < C; ++c) {
            float dot = 0.0f;
            for (int i = 0; i < H; ++i) dot += k_norm[c * H + i] * q_norm[c * H + i];
            float g = dot * inv_sqrt_h;
            float g_signed = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            float sg = spec_sigmoid(g_signed);
            for (int i = 0; i < H; ++i) gv[c * H + i] = sg * vl[i];
        }
        qwen4_rms_norm_f32(gv, L.ple_norm_conv.data(), gv_norm, W, H, cfg_.rms_norm_eps);
        if (record_verify) {
            std::memcpy(vrb_.ple_gv_norm.data() + static_cast<size_t>(t) * W, gv_norm, static_cast<size_t>(W) * sizeof(float));
        }
        for (int i = 0; i < W; ++i) {
            float acc = gv_norm[i] * cw[(k_c - 1) * W + i];
            for (int ti = 0; ti < k_c - 1; ++ti) {
                acc += cbuf[(ti * dil) * W + i] * cw[ti * W + i];
            }
            hw[i] += gv[i] + spec_silu(acc);
        }
        if (st_len > 1) {
            std::memmove(cbuf, cbuf + W, static_cast<size_t>(st_len - 1) * W * sizeof(float));
        }
        std::memcpy(cbuf + static_cast<size_t>(st_len - 1) * W, gv_norm, static_cast<size_t>(W) * sizeof(float));
    }
}

// ============================================================================
// Batched GatedDeltaNet (L1d-resident B-token strip tiling + exact rollback)
// ============================================================================
void Qwen4Engine::run_gdn_batch(const LayerWeights& L, const float* x_batch, int B,
                                float* out_batch, bool record_verify) {
    if (B == 1 && !record_verify) {
        run_gdn(L, x_batch, out_batch);
        return;
    }
    int qkv_dim = L.in_proj_qkv.m;
    int z_dim = L.in_proj_z.m;
    int n_kh = cfg_.linear_num_key_heads;
    int n_vh = cfg_.linear_num_value_heads;
    int dk = cfg_.linear_key_head_dim;
    int dv = cfg_.linear_value_head_dim;
    int key_dim = n_kh * dk;
    int val_dim = n_vh * dv;
    int rep = n_vh / n_kh;

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = clk::now();

    // 1. Batched projections: qkv, z, a, b
    std::vector<float> qkv_b(static_cast<size_t>(B) * qkv_dim);
    std::vector<float> z_b(static_cast<size_t>(B) * z_dim);
    std::vector<float> a_b(static_cast<size_t>(B) * n_vh);
    std::vector<float> b_b(static_cast<size_t>(B) * n_vh);

    MtpFusion* zl=nullptr;
    const bool use_z=record_verify && draft_slack_>0 && B>=2 && B<=6 && mtp_.loaded && z_dim==4096 &&
      cfg_.hidden_size==2048 && L.in_proj_z.fmt==QuantFmt::LM6 && std::getenv("LAMQ_Z_DIR");
    if(use_z){
        auto& f=active_fusion(mtp_.fc_emb_bf16);
        if(f.z&&!f.disabled){
            alignas(64) float act[6*2048],xs[32];alignas(64) int8_t q[2048];
            for(int t=0;t<B;t++){
                auto* u=act+t*2048;rht_in_f32(x_batch+t*2048,L.in_proj_z.s_in,u,2048);
                quantize_x_q8_blk64(u,q,xs,2048);
                for(int b=0;b<32;b++)for(int j=0;j<64;j++)u[b*64+j]=float(q[b*64+j])*xs[b];
            }
            if(!f.zstart(f.obj,L.layer_idx,act,B))zl=&f;
        }
    }
    const bool sliced=!zl && use_sdot_ && record_verify && draft_slack_>0 && !protect_moe_ &&
                       trunk::project(pool_,L,x_batch,B,qkv_b.data(),z_b.data(),true);
    const bool joined=sliced || (!zl && use_sdot_ && flow::twin(pool_,L.in_proj_qkv,L.in_proj_z,x_batch,B,qkv_b.data(),z_b.data()));
    if(!joined)run_linear_batch(L.in_proj_qkv, x_batch, qkv_b.data(), qkv_dim, B, false, nullptr);
    bool z_ok=zl && !zl->zfinish(zl->obj,z_b.data(),B,L.in_proj_z.scales_f16,L.in_proj_z.lut_i8_scale);
    if(z_ok)++zl->zcalls;
    if(z_ok && std::getenv("LAMQ_Z_AUDIT")){
        static int inspected=0;
        if(inspected<30){
            std::vector<float> ref(B*z_dim);run_linear_batch(L.in_proj_z,x_batch,ref.data(),z_dim,B,false,nullptr);
            double diff=0,amp=0;for(int i=0;i<B*z_dim;i++){double d=z_b[i]-ref[i];diff+=d*d;amp+=double(ref[i])*ref[i];}
            const double err=std::sqrt(diff/(amp+1e-20));
            fprintf(stderr,"[audit] layer=%d relative_error=%.6f\n",L.layer_idx,err);inspected++;
            if(!(err<0.005)){zl->z=false;z_ok=false;}
        }
    }
    if(!joined && !z_ok)run_linear_batch(L.in_proj_z, x_batch, z_b.data(), z_dim, B, false, nullptr);
    gemm_bf16_rows_batch(L.in_proj_a_bf16, x_batch, a_b.data(), n_vh, nullptr, B, 0, n_vh, cfg_.hidden_size, false);
    gemm_bf16_rows_batch(L.in_proj_b_bf16, x_batch, b_b.data(), n_vh, nullptr, B, 0, n_vh, cfg_.hidden_size, false);
    auto t1 = clk::now();
    if (prof_.on) prof_.dense_gdn_proj_ms += ms(t0, t1);

    if (record_verify) {
        vrb_.gdn_conv_before[L.layer_idx] = state_.gdn_conv[L.layer_idx];
        vrb_.gdn_qkv_hist[L.layer_idx] = qkv_b;
    }

    // 2. Conv1d + SiLU + L2-normalize Q, K across B tokens
    float* cbuf = state_.gdn_conv[L.layer_idx].data();
    const float* cw = L.conv_w.data();
    std::vector<float> q_norm(static_cast<size_t>(B) * key_dim);
    std::vector<float> k_norm(static_cast<size_t>(B) * key_dim);
    std::vector<float> v_all(static_cast<size_t>(B) * val_dim);
    std::vector<float> dec_b(static_cast<size_t>(B) * n_vh);
    std::vector<float> beta_b(static_cast<size_t>(B) * n_vh);

    float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(dk));
    alignas(64) float conv_y[8192];
    for (int t = 0; t < B; ++t) {
        gdn_conv_silu_neon(cbuf, cw, qkv_b.data() + static_cast<size_t>(t) * qkv_dim, conv_y, qkv_dim);
        for (int kh = 0; kh < n_kh; ++kh) {
            const float* qr = conv_y + kh * dk;
            const float* kr = conv_y + key_dim + kh * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qr[i] * qr[i]; sk += kr[i] * kr[i]; }
            float iq = inv_sqrt_dk / std::sqrt(sq + 1e-6f);
            float ik = 1.0f / std::sqrt(sk + 1e-6f);
            float* qd = q_norm.data() + static_cast<size_t>(t) * key_dim + kh * dk;
            float* kd = k_norm.data() + static_cast<size_t>(t) * key_dim + kh * dk;
            for (int i = 0; i < dk; ++i) { qd[i] = qr[i] * iq; kd[i] = kr[i] * ik; }
        }
        std::memcpy(v_all.data() + static_cast<size_t>(t) * val_dim, conv_y + 2 * key_dim,
                    static_cast<size_t>(val_dim) * sizeof(float));
        for (int h = 0; h < n_vh; ++h) {
            dec_b[t * n_vh + h] = std::exp(L.A_exp_neg[h] * spec_softplus(a_b[t * n_vh + h] + L.dt_bias[h]));
            beta_b[t * n_vh + h] = spec_sigmoid(b_b[t * n_vh + h]);
        }
    }

    if(sliced && !lanes.finish_slice(L.layer_idx,L.in_proj_z,z_b.data(),B)){
        // Rare saturation: reconstruct from the same original CPU matrix.
        run_linear_batch(L.in_proj_z,x_batch,z_b.data(),z_dim,B,false,nullptr);
    }
    auto t2 = clk::now();
    if (prof_.on) prof_.dense_gdn_conv_ms += ms(t1, t2);

    // 3. Parallel 32-head L1d-strip-tiled B-token recurrence + gated RMSNorm
    float* S_in_all = state_.gdn_rec[L.layer_idx].data();
    const bool recover = record_verify && vrb_.gdn_pending>1;
    const auto* old_k = recover ? vrb_.gdn_k_hist.at(L.layer_idx).data() : nullptr;
    const auto* old_delta = recover ? vrb_.gdn_delta.at(L.layer_idx).data() : nullptr;
    const auto* old_dec = recover ? vrb_.gdn_dec_hist.at(L.layer_idx).data() : nullptr;
    std::vector<float> core(static_cast<size_t>(B) * val_dim);

    if(dv!=128 || B<1 || B>16)throw std::invalid_argument("unexpected GDN shape");
    pool_.parallel_for(n_vh, 2, [&](int h0, int h1) {
        alignas(64) std::array<float,16*128> out_vh;
        std::array<float,16> dec_h, beta_h;
        for (int h = h0; h < h1; ++h) {
            int kh = h / rep;
            for (int t = 0; t < B; ++t) {
                dec_h[t]  = dec_b[t * n_vh + h];
                beta_h[t] = beta_b[t * n_vh + h];
            }
            size_t s_off = static_cast<size_t>(h) * dk * dv;
            if(record_verify) {
                commit::Pending prev;
                if(recover)prev={old_k+kh*dk,old_delta+h*dv,old_dec+h,n_vh,vrb_.gdn_pending};
                commit::project<8>(S_in_all+s_off,q_norm.data()+kh*dk,key_dim,
                                   k_norm.data()+kh*dk,key_dim,v_all.data()+h*dv,val_dim,
                                   dec_h.data(),beta_h.data(),out_vh.data(),dv,
                                   v_all.data()+h*dv,val_dim,B,prev);
            } else gdn_head_step_batch_neon(S_in_all + s_off, S_in_all + s_off,
                                     q_norm.data() + kh * dk, key_dim,
                                     k_norm.data() + kh * dk, key_dim,
                                     v_all.data() + h * dv, val_dim,
                                     dec_h.data(), beta_h.data(),
                                     out_vh.data(), dv, B, dk);
            for (int t = 0; t < B; ++t) {
                const float* ov = out_vh.data() + static_cast<size_t>(t) * dv;
                const float* zh = z_b.data() + static_cast<size_t>(t) * z_dim + h * dv;
                float* ch = core.data() + static_cast<size_t>(t) * val_dim + h * dv;
                const float* nw = L.gdn_norm_w.data();
#ifdef __aarch64__
                float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
                for (int i = 0; i < dv; i += 8) {
                    float32x4_t a = vld1q_f32(ov + i), b = vld1q_f32(ov + i + 4);
                    s0 = vfmaq_f32(s0, a, a); s1 = vfmaq_f32(s1, b, b);
                }
                float inv_rms = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) / static_cast<float>(dv) + cfg_.rms_norm_eps);
                const float32x4_t vir = vdupq_n_f32(inv_rms);
                const float32x4_t vone = vdupq_n_f32(1.f);
                const float32x4_t vln2i = vdupq_n_f32(1.4426950408889634f);
                const float32x4_t vln2h = vdupq_n_f32(0.693359375f);
                const float32x4_t vln2l = vdupq_n_f32(-2.12194440e-4f);
                const bool use_sig = cfg_.gate_sigmoid;
                for (int i = 0; i < dv; i += 4) {
                    float32x4_t zv = vld1q_f32(zh + i);
                    float32x4_t nx = vmaxq_f32(vminq_f32(vnegq_f32(zv), vdupq_n_f32(88.f)), vdupq_n_f32(-88.f));
                    float32x4_t n = vrndnq_f32(vmulq_f32(nx, vln2i));
                    float32x4_t r = vfmsq_f32(vfmsq_f32(nx, n, vln2h), n, vln2l);
                    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
                    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
                    p = vfmaq_f32(vone, vfmaq_f32(vone, p, r), r);
                    int32x4_t ni = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
                    float32x4_t denom = vaddq_f32(vone, vmulq_f32(p, vreinterpretq_f32_s32(ni)));
                    float32x4_t rcp = vrecpeq_f32(denom);
                    rcp = vmulq_f32(rcp, vrecpsq_f32(denom, rcp));
                    rcp = vmulq_f32(rcp, vrecpsq_f32(denom, rcp));
                    float32x4_t g = use_sig ? rcp : vmulq_f32(zv, rcp);
                    vst1q_f32(ch + i, vmulq_f32(vmulq_f32(vld1q_f32(ov + i), vir), vmulq_f32(vld1q_f32(nw + i), g)));
                }
#else
                float ss = 0.0f;
                for (int i = 0; i < dv; ++i) ss += ov[i] * ov[i];
                float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dv) + cfg_.rms_norm_eps);
                for (int i = 0; i < dv; ++i) {
                    float g = cfg_.gate_sigmoid ? spec_sigmoid(zh[i]) : spec_silu(zh[i]);
                    ch[i] = ov[i] * inv_rms * nw[i] * g;
                }
#endif
            }
        }
    });
    auto t3 = clk::now();
    if (record_verify) {
        vrb_.gdn_k_hist[L.layer_idx]=std::move(k_norm);
        vrb_.gdn_delta[L.layer_idx]=std::move(v_all);
        vrb_.gdn_dec_hist[L.layer_idx]=std::move(dec_b);
    }
    if (prof_.on) prof_.dense_gdn_rec_ms += ms(t2, t3);

    run_linear_batch(L.out_proj, core.data(), out_batch, cfg_.hidden_size, B, false, nullptr);
    if (prof_.on) prof_.dense_gdn_proj_ms += ms(t3, clk::now());
}

// ============================================================================
// Batched Causal Full Attention (supports Target & Native MTP rope_start_pos!)
// ============================================================================
void Qwen4Engine::run_full_attn_batch(const LayerWeights& L, FullAttnLayerCache& fc,
                                      const float* x_batch, int B, float* out_batch,
                                      int start_pos, int rope_start_pos,
                                      bool record_verify, std::vector<float>* mtp_qsa_hist) {
    int n_qh = cfg_.num_attention_heads;
    int n_kvh = cfg_.num_key_value_heads;
    int hd = cfg_.head_dim;
    int gs = cfg_.indexer_compress_ratio;
    int gqa_rep = n_qh / n_kvh;
    int q_dim = n_qh * hd;
    int kv_dim = n_kvh * hd;
    int idx_d = cfg_.indexer_head_dim;
    int idx_nh = cfg_.indexer_n_heads;

    if (record_verify) {
        vrb_.fa_qsa_raw_before[L.layer_idx] = fc.qsa_k_raw;
        vrb_.fa_qsa_ik_hist[L.layer_idx].resize(static_cast<size_t>(B) * idx_d);
    }

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    fc.ensure_token_capacity(start_pos + B - 1);
    const int rope_delta = rope_start_pos - start_pos;
    const int committed_g = fc.committed_groups;
    const int committed_end = committed_g * gs;
    // MTP cache sync consumes no attention output. Preserve its exact K/V
    // and indexer history, without fetching old pages or evaluating Q/O/FFN.
    const bool sync_only = mtp_qsa_hist != nullptr && out_batch == nullptr;

    // =========================================================================
    // Stage 1 (MFlashKV-style pipeline reorder):
    //   Run QSA Indexer + parallel NEON SDOT top-512 FIRST, then immediately
    //   fire async Optane 4K KV reads BEFORE q_proj / k_proj / v_proj!
    // =========================================================================
    auto tq0 = clk::now();
    int iqk_rows = (idx_nh + 1) * idx_d;
    std::vector<float> iqk_b(static_cast<size_t>(B) * iqk_rows);
    // Dense attention does not consult query scores, but future sparse
    // steps still need every cached key.
    const bool need_index_query=!sync_only && start_pos+B>cfg_.indexer_budget;
    const int qk_first = !need_index_query ? idx_nh * idx_d : 0;
    pool_.parallel_for(iqk_rows - qk_first, 32, [&](int r0, int r1) {
        gemm_bf16_rows_batch(L.idx_qk_bf16, x_batch, iqk_b.data(), iqk_rows,
                             nullptr, B, r0 + qk_first, r1 + qk_first, cfg_.hidden_size, false);
    });

    std::vector<float> iq_all(static_cast<size_t>(B) * idx_nh * idx_d);
    for (int t = 0; t < B; ++t) {
        int pos = start_pos + t;
        int rpos = rope_start_pos + t;
        const float* cos_p = cos_table_.data() + static_cast<size_t>(rpos) * static_cast<size_t>(rot_half_);
        const float* sin_p = sin_table_.data() + static_cast<size_t>(rpos) * static_cast<size_t>(rot_half_);

        const float* iqk_t = iqk_b.data() + static_cast<size_t>(t) * iqk_rows;
        float* iq_t = iq_all.data() + static_cast<size_t>(t) * idx_nh * idx_d;
        for (int h = 0; need_index_query && h < idx_nh; ++h) {
            qwen4_rms_norm_f32(iqk_t + h * idx_d, L.idx_q_norm.data(), iq_t + h * idx_d, idx_d, idx_d, cfg_.rms_norm_eps);
            spec_apply_rope(iq_t + h * idx_d, cos_p, sin_p, rot_dim_);
        }
        const float* ik = iqk_t + idx_nh * idx_d;
        std::memcpy(fc.qsa_k_raw.data() + static_cast<size_t>(pos % 8) * idx_d, ik, static_cast<size_t>(idx_d) * sizeof(float));
        if (mtp_qsa_hist != nullptr) {
            std::memcpy(mtp_qsa_hist->data() + static_cast<size_t>(pos & (NativeMtpBundle::kMtpRawRing - 1)) * idx_d,
                        ik, static_cast<size_t>(idx_d) * sizeof(float));
        }
        if (record_verify) {
            std::memcpy(vrb_.fa_qsa_ik_hist[L.layer_idx].data() + static_cast<size_t>(t) * idx_d,
                        ik, static_cast<size_t>(idx_d) * sizeof(float));
        }

        if ((pos + 1) % gs == 0) {
            int gid = pos / gs;
            int gstart = gid * gs;
            int grstart = gstart + rope_delta;
            alignas(64) float mean_k[128] = {0};
            for (int k = 0; k < gs; ++k) {
                const float* rk = fc.qsa_k_raw.data() + static_cast<size_t>((gstart + k) % 8) * idx_d;
                for (int i = 0; i < idx_d; ++i) mean_k[i] += rk[i];
            }
            float inv_gs = 1.0f / static_cast<float>(gs);
            for (int i = 0; i < idx_d; ++i) mean_k[i] *= inv_gs;
            alignas(64) float cmp_f32[128];
            qwen4_rms_norm_f32(mean_k, L.idx_k_norm.data(), cmp_f32, idx_d, idx_d, cfg_.rms_norm_eps);
            spec_apply_rope(cmp_f32,
                            cos_table_.data() + static_cast<size_t>(grstart) * static_cast<size_t>(rot_half_),
                            sin_table_.data() + static_cast<size_t>(grstart) * static_cast<size_t>(rot_half_),
                            rot_dim_);
            quantize_q8_blk32_f16(cmp_f32,
                                  fc.qsa_k_cmp_q8.data() + static_cast<size_t>(gid) * idx_d,
                                  fc.qsa_k_cmp_sc.data() + static_cast<size_t>(gid) * (idx_d / 32), idx_d);
        }
    }

    auto write_kv = [&]() {
        std::vector<float> k_raw(static_cast<size_t>(B) * kv_dim);
        std::vector<float> v_raw(static_cast<size_t>(B) * kv_dim);
        run_linear_batch(L.k_proj, x_batch, k_raw.data(), kv_dim, B, false, nullptr);
        run_linear_batch(L.v_proj, x_batch, v_raw.data(), kv_dim, B, false, nullptr);
        for (int t = 0; t < B; ++t) {
            int pos = start_pos + t;
            int rpos = rope_start_pos + t;
            const float* cos_p = cos_table_.data() + static_cast<size_t>(rpos) * rot_half_;
            const float* sin_p = sin_table_.data() + static_cast<size_t>(rpos) * rot_half_;
            const float* kr_t = k_raw.data() + static_cast<size_t>(t) * kv_dim;
            const float* vr_t = v_raw.data() + static_cast<size_t>(t) * kv_dim;
            for (int h = 0; h < n_kvh; ++h) {
                alignas(64) float kh[256];
                qwen4_rms_norm_f32(kr_t + h * hd, L.k_norm.data(), kh, hd, hd, cfg_.rms_norm_eps);
                spec_apply_rope(kh, cos_p, sin_p, rot_dim_);
                quantize_q8_blk32_f16(kh, fc.stage_k_ptr(pos, h), fc.k_sc_ptr(pos, h), hd);
                quantize_q8_blk32_f16(vr_t + h * hd, fc.stage_v_ptr(pos, h), fc.v_sc_ptr(pos, h), hd);
            }
        }
    };
    if (sync_only) {
        write_kv();
        return;
    }

    // Build attended token lists + deduplicated union of committed cold KV groups across all B tokens
    std::vector<std::vector<int>> attend_lists(B);
    std::vector<int> req_gids;
    std::vector<uint8_t> seen_g;
    bool dense_all = (start_pos + B <= cfg_.indexer_budget);
    if (dense_all) {
        req_gids.resize(committed_g);
        std::iota(req_gids.begin(), req_gids.end(), 0);
    } else if (committed_g > 0) {
        seen_g.assign(static_cast<size_t>(committed_g), 0);
        req_gids.reserve(std::min(committed_g, (cfg_.indexer_budget / gs) + 128));
    }

    std::vector<float> raw_scores;
    std::vector<std::pair<float, int>> gscores;
    for (int t = 0; t < B; ++t) {
        int seq_len = start_pos + t + 1;
        auto& lst = attend_lists[t];
        if (seq_len <= cfg_.indexer_budget) {
            lst.resize(seq_len);
            std::iota(lst.begin(), lst.end(), 0);
            if (!dense_all) {
                int lim = std::min(committed_g, seq_len / gs);
                for (int g = 0; g < lim; ++g) {
                    if (!seen_g[g]) { seen_g[g] = 1; req_gids.push_back(g); }
                }
            }
        } else {
            int n_cmp = seq_len / gs;
            int keep_g = std::min(cfg_.indexer_budget / gs, n_cmp);
            const float* iq_t = iq_all.data() + static_cast<size_t>(t) * idx_nh * idx_d;
            raw_scores.resize(n_cmp);
            pool_.parallel_for(n_cmp, 128, [&](int g0, int g1) {
                qsa_score_q8_sdot_neon(iq_t, fc.qsa_k_cmp_q8.data(), fc.qsa_k_cmp_sc.data(),
                                       raw_scores.data(), g0, g1, idx_nh, idx_d);
            });
            gscores.resize(n_cmp);
            for (int g = 0; g < n_cmp; ++g) gscores[g] = {raw_scores[g], -g};
            std::partial_sort(gscores.begin(), gscores.begin() + keep_g, gscores.end(),
                              [](const auto& a, const auto& b) { return a > b; });
            lst.reserve(keep_g * gs + gs);
            for (int i = 0; i < keep_g; ++i) {
                int g = -gscores[i].second;
                if (g < committed_g && !seen_g[g]) {
                    seen_g[g] = 1;
                    req_gids.push_back(g);
                }
                for (int k = 0; k < gs; ++k) lst.push_back(g * gs + k);
            }
            for (int p = n_cmp * gs; p < seq_len; ++p) lst.push_back(p);
        }
    }

    std::vector<int> pinned_slots;
    if (fc.kv_store && !req_gids.empty()) {
        fc.kv_store->prefetch_groups(fc.kv_slot, req_gids, pinned_slots);
    }
    auto tfa0 = clk::now();
    if (prof_.on && mtp_qsa_hist == nullptr) prof_.dense_fa_qsa_ms += ms(tq0, tfa0);

    // =========================================================================
    // Stage 2: Overlap Q/K/V projections + RoPE + Q8 staging with Optane KV DMA!
    // =========================================================================
    std::vector<float> q_raw(static_cast<size_t>(B) * 2 * q_dim);

    run_linear_batch(L.q_proj, x_batch, q_raw.data(), 2 * q_dim, B, false, nullptr);
    write_kv();
    auto tfa1 = clk::now();
    if (prof_.on && mtp_qsa_hist == nullptr) prof_.dense_fa_proj_ms += ms(tfa0, tfa1);

    std::vector<float> q_all(static_cast<size_t>(B) * q_dim);
    std::vector<float> gate_all(static_cast<size_t>(B) * q_dim);
    for (int t = 0; t < B; ++t) {
        int rpos = rope_start_pos + t;
        const float* cos_p = cos_table_.data() + static_cast<size_t>(rpos) * static_cast<size_t>(rot_half_);
        const float* sin_p = sin_table_.data() + static_cast<size_t>(rpos) * static_cast<size_t>(rot_half_);

        const float* qr_t = q_raw.data() + static_cast<size_t>(t) * 2 * q_dim;
        float* q_t = q_all.data() + static_cast<size_t>(t) * q_dim;
        float* g_t = gate_all.data() + static_cast<size_t>(t) * q_dim;
        for (int h = 0; h < n_qh; ++h) {
            qwen4_rms_norm_f32(qr_t + h * 2 * hd, L.q_norm.data(), q_t + h * hd, hd, hd, cfg_.rms_norm_eps);
            spec_apply_rope(q_t + h * hd, cos_p, sin_p, rot_dim_);
            std::memcpy(g_t + h * hd, qr_t + h * 2 * hd + hd, static_cast<size_t>(hd) * sizeof(float));
        }

    }

    // =========================================================================
    // Stage 3: Wait for any cold Optane KV pages & run parallel Causal GQA SDPA
    // =========================================================================
    if (fc.kv_store && !pinned_slots.empty()) {
        double kv_io_before = fc.kv_store->io_wait_ms;
        fc.kv_store->wait_prefetch();
        if (prof_.on && mtp_qsa_hist == nullptr) {
            prof_.dense_fa_kv_io_ms += (fc.kv_store->io_wait_ms - kv_io_before);
        }
    }

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> attn_cat(static_cast<size_t>(B) * q_dim);
    const DirectKvStore* kvs = fc.kv_store;
    const int kvs_layer = fc.kv_slot;

    int total_tasks = B * n_qh;
    pool_.parallel_for(total_tasks, 1, [&](int id0, int id1) {
        std::vector<float> scores;
        for (int idx = id0; idx < id1; ++idx) {
            int t = idx / n_qh;
            int qh = idx % n_qh;
            int kvh = qh / gqa_rep;
            const auto& lst = attend_lists[t];
            int n_tok = static_cast<int>(lst.size());
            scores.resize(n_tok);
            const float* qv = q_all.data() + static_cast<size_t>(t) * q_dim + qh * hd;
            const size_t kvh_pg_off = static_cast<size_t>(kvh) * 2048;

            float max_s = -1e30f;
            for (int ti = 0; ti < n_tok; ++ti) {
                int p = lst[ti];
                const int8_t* kp;
                if (p < committed_end) {
                    const uint8_t* pg = kvs->page_ptr(kvs->slot_of(kvs_layer, p >> 2));
                    kp = reinterpret_cast<const int8_t*>(pg + kvh_pg_off + static_cast<size_t>(p & 3) * hd);
                } else {
                    kp = fc.stage_k_ptr(p, kvh);
                }
                float s = dot_f32_q8_neon(qv, kp, fc.k_sc_ptr(p, kvh), hd) * scale;
                scores[ti] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int ti = 0; ti < n_tok; ++ti) {
                scores[ti] = std::exp(scores[ti] - max_s);
                sum_e += scores[ti];
            }
            float inv_s = 1.0f / sum_e;
            float* dst = attn_cat.data() + static_cast<size_t>(t) * q_dim + qh * hd;
            std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
            for (int ti = 0; ti < n_tok; ++ti) {
                float w = scores[ti] * inv_s;
                int p = lst[ti];
                const int8_t* vp;
                if (p < committed_end) {
                    const uint8_t* pg = kvs->page_ptr(kvs->slot_of(kvs_layer, p >> 2));
                    vp = reinterpret_cast<const int8_t*>(pg + kvh_pg_off + 1024 + static_cast<size_t>(p & 3) * hd);
                } else {
                    vp = fc.stage_v_ptr(p, kvh);
                }
                axpy_q8_neon(dst, w, vp, fc.v_sc_ptr(p, kvh), hd);
            }
            const float* gh = gate_all.data() + static_cast<size_t>(t) * q_dim + qh * hd;
            for (int i = 0; i < hd; ++i) dst[i] *= spec_sigmoid(gh[i]);
        }
    });

    if (fc.kv_store && !pinned_slots.empty()) {
        fc.kv_store->unpin_slots(pinned_slots);
    }

    auto tfa2 = clk::now();
    if (prof_.on && mtp_qsa_hist == nullptr) prof_.dense_fa_sdpa_ms += ms(tfa1, tfa2);
    run_linear_batch(L.o_proj, attn_cat.data(), out_batch, cfg_.hidden_size, B, false, nullptr);
    if (prof_.on && mtp_qsa_hist == nullptr) prof_.dense_fa_proj_ms += ms(tfa2, clk::now());
}

// ============================================================================
static thread_local flow::Stats flow_profile;
static bool stream_experts() {
    static const bool enable=env_float("LAMQ_WAVE",1)>0;
    return enable;
}
// The unit of work is now an expert projection, not a batch barrier.
// ============================================================================
void Qwen4Engine::run_moe_batch(const LayerWeights& L, const float* x_batch, int B, float* out_batch,
                                const std::unordered_map<std::string, QuantLutI8>& luts_i8_map,
                                const std::unordered_map<std::string, std::vector<float>>& luts_f32_map,
                                const std::unordered_map<std::string, std::vector<uint16_t>>& luts_f16_map,
                                bool has_cold, bool allow_prune, StepTiming* timing) {
    if (B == 1 && has_cold && !use_sdot_) {
        run_moe(L, x_batch, out_batch, timing);
        return;
    }
    int H = cfg_.hidden_size;
    int I = cfg_.moe_intermediate_size;
    int E = cfg_.num_experts;
    if (protect_moe_) allow_prune=false;
    // Prefill (!allow_prune) & MTP drafter (!has_cold) ALWAYS run lossless full top-8 to protect
    // prompt encoding and prevent first-token language drift!
    int K_cap = (has_cold && allow_prune && verify_top_k_ > 0 && verify_top_k_ < cfg_.num_experts_per_tok)
                ? verify_top_k_ : cfg_.num_experts_per_tok;
    const bool use_min_prob = has_cold && allow_prune && (verify_min_prob_ > 0.0f);
    const int min_k = std::max(1, std::min(K_cap, verify_min_k_));
    const bool adaptive=use_min_prob && draft_slack_>0.f && verify_keep_cached_ &&
                        K_cap==cfg_.num_experts_per_tok && cfg_.norm_topk_prob;
    static const float min_mass=std::clamp(env_float("LAMQ_ROUTE_MASS",0.60f),0.5f,1.f);
    if (B < 1 || B > 16 || E > 256 || K_cap < 1 || K_cap > 16 || K_cap > E)
        throw std::invalid_argument("invalid expert routing dimensions");

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // Launch the shared branch before the true router. Its input tensor
    // is independent of which routed experts will be needed for this batch.
    const bool shared_launched=has_cold && allow_prune && draft_slack_>0.f && !protect_moe_ &&
                               use_sdot_ && (lanes.mask()&2) && lanes.start_gate(L,x_batch,B);
    auto tm_r0 = clk::now();
    auto& plan=dispatch::controller;
    const bool schedule=has_cold && allow_prune && dispatch::enabled() &&
                        L.layer_idx>=0 && L.layer_idx<40 && B>=1 && B<=16 && H==2048 && I==512;
    auto& window=plan.window(schedule?L.layer_idx:0,B);
    bool shared_done=false;
    if(schedule)++plan.totals.batches;
    // 1. Parallel Batched Router -> zero-malloc deduplicated expert -> [(tok, rw)] map!
    std::vector<float> r_logits(static_cast<size_t>(B) * E);
    pool_.parallel_for(E, 16, [&](int r0, int r1) {
        gemm_bf16_rows_batch(L.router_bf16, x_batch, r_logits.data(), E, nullptr, B, r0, r1, H, false);
    });

    struct ExpertRoute {
        int toks[16];
        int ranks[16];
        float rws[16];
        int count = 0;
    };
    ExpertRoute routes[256];
    int hot_eids[256], cold_eids[256];
    int n_hot = 0, n_cold = 0;

    // Pass 1: Compute top-K_cap normalized probabilities for all B tokens
    //         and mark mandatory experts (rank < min_k OR prob >= verify_min_prob_)
    struct TokChoice {
        int eids[16];
        float probs[16];
        bool mandatory[16];
    };
    std::vector<TokChoice> tok_choices(B);
    bool mandatory_in_batch[256] = {};
    int active_count[16]{};

    for (int t = 0; t < B; ++t) {
        const float* rl = r_logits.data() + static_cast<size_t>(t) * E;
        std::pair<float, int> probs[256];
        if (cfg_.norm_topk_prob) {
            for (int i = 0; i < E; ++i) probs[i] = {rl[i], i};
            std::partial_sort(probs, probs + K_cap, probs + E,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float max_l = probs[0].first;
            float w_sum = 0.0f;
            for (int k = 0; k < K_cap; ++k) {
                float p = std::exp(probs[k].first - max_l);
                probs[k].first = p;
                w_sum += p;
            }
            float inv_w = 1.0f / w_sum;
            for (int k = 0; k < K_cap; ++k) probs[k].first *= inv_w;
        } else {
            float max_l = rl[0];
            for (int i = 1; i < E; ++i) if (rl[i] > max_l) max_l = rl[i];
            float sum_e = 0.0f;
            for (int i = 0; i < E; ++i) {
                float p = std::exp(rl[i] - max_l);
                sum_e += p;
                probs[i] = {p, i};
            }
            std::partial_sort(probs, probs + K_cap, probs + E,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float inv_s = 1.0f / sum_e;
            for (int k = 0; k < K_cap; ++k) probs[k].first *= inv_s;
        }

        if (prof_.on && has_cold && allow_prune) {
            int lim = std::min(K_cap, 8);
            for (int k = 0; k < lim; ++k) prof_.router_rank_prob_sum[k] += probs[k].first;
            prof_.router_rank_cnt += 1;
        }

        auto& tc = tok_choices[t];
        // Preserve the full anchor and both boundary layers. For a
        // speculative tail choose top-ranked experts shared by nearby
        // positions, then meet a minimum routing mass on each position.
        const bool anchor=adaptive && (t==0 || L.layer_idx==0 || L.layer_idx+1==cfg_.num_hidden_layers);
        for (int k = 0; k < K_cap; ++k) {
            int eid = probs[k].second;
            float p = probs[k].first;
            tc.eids[k] = eid;
            tc.probs[k] = p;
            // Share the lower-ranked projections across speculative rows.
            // The input, first proposal and boundary layers retain their usual
            // policy; the joint coverage pass must still meet the row budget.
            static const int share_from=std::clamp(int(env_float("LAMQ_SHARE_FROM",16)),2,16);
            const int floor=(adaptive && draft_slack_>=3.5f && t>=share_from && min_k==3)
                ? 2 : min_k;
            bool mand = !use_min_prob || anchor || k<floor || p>=verify_min_prob_;
            tc.mandatory[k] = mand;
            if (mand) mandatory_in_batch[eid] = true;
        }
    }

    // Count experts already needed by other positions toward coverage
    // before adding new ones. Prefer resident weights in the tail.
    const bool lean=adaptive && draft_slack_>=3.5f && verify_min_k_>=3;
    // In the lean profile, load the most useful tail expert first when
    // it serves more than one proposed token. This does not substitute an
    // unrelated expert for one picked by the actual router.
    static const bool use_coverage=env_float("LAMQ_COVERAGE",1.f)>0;
    const bool grouped=lean && B>=3 && B<=16 && K_cap==8 && use_coverage;
    if(grouped){
        static const float offset=env_float("LAMQ_COVERAGE_OFFSET",0.f);
        coverage::fill(tok_choices,B,K_cap,mandatory_in_batch,[&](int e){
            return L.gu_hot_slot[e]>=0 || cold_store_->is_cached(L.layer_idx,e);
        },offset);
    }
    if(!grouped && lean && B>2){
        int uses[256]{};
        for(int t=1;t<B;++t)for(int k=0;k<K_cap;++k)++uses[tok_choices[t].eids[k]];
        for(int t=1;t<B;++t){
            const auto& tc=tok_choices[t];
            float have=0.f;
            for(int k=0;k<K_cap;++k)if(mandatory_in_batch[tc.eids[k]])have+=tc.probs[k];
            for(int k=0;k<K_cap && have<(t==1 ? 0.64f : 0.56f);++k){
                int eid=tc.eids[k];
                if(uses[eid]>=2 && !mandatory_in_batch[eid]){
                    mandatory_in_batch[eid]=true;
                    have+=tc.probs[k];
                }
            }
        }
    }
    if(!grouped && adaptive)for(int t=1;t<B;++t) {
        auto& tc=tok_choices[t];
        float mass=0.f;
        for(int k=0;k<K_cap;++k)if(mandatory_in_batch[tc.eids[k]])mass+=tc.probs[k];
        const float want=lean ? (t==1 ? 0.65f : t==2 ? 0.56f : 0.52f) :
                          std::min(1.f,min_mass+(t==1 ? 0.10f : t==2 ? 0.02f : 0.f));
        for(int pass=0;pass<2 && mass<want;++pass) {
            for(int k=0;k<K_cap && mass<want;++k) {
                int e=tc.eids[k];
                if(mandatory_in_batch[e])continue;
                if(!pass && L.gu_hot_slot[e]<0 && !cold_store_->is_cached(L.layer_idx,e))continue;
                mandatory_in_batch[e]=true;
                mass+=tc.probs[k];
            }
        }
    }

    // Pass 2: Every shared expert is evaluated once for all its positions.
    for (int t = 0; t < B; ++t) {
        const auto& tc = tok_choices[t];
        bool keep[16];
        float kept_sum = 0.0f;
        int kept_cnt = 0;
        for (int k = 0; k < K_cap; ++k) {
            int eid = tc.eids[k];
            bool kflag = tc.mandatory[k];
            if (!kflag && verify_keep_cached_) {
                if (mandatory_in_batch[eid] || (!adaptive && (L.gu_hot_slot[eid] >= 0 ||
                    (cold_store_ && cold_store_->is_cached(L.layer_idx, eid))))) {
                    kflag = true;
                }
            }
            keep[k] = kflag;
            if (kflag) {
                kept_sum += tc.probs[k];
                ++kept_cnt;
            }
        }
        float renorm = (use_min_prob && kept_cnt < K_cap && cfg_.norm_topk_prob && kept_sum > 0.0f)
                       ? (1.0f / kept_sum) : 1.0f;
        if(adaptive && kept_cnt<K_cap && kept_sum>0.f) {
            // A full L1 renormalization can amplify a small retained set.
            // Blend it with the scale preserving squared routing weights.
            static const float blend=std::clamp(env_float("LAMQ_ENERGY",0.5f),0.f,1.f);
            float a=0.f,b=0.f;
            for(int k=0;k<K_cap;++k){
                const float z=tc.probs[k]*tc.probs[k]; a+=z;
                if(keep[k])b+=z;
            }
            if(b>0.f)renorm+=blend*(std::sqrt(a/b)-renorm);
        }
        for (int k = 0; k < K_cap; ++k) {
            if (!keep[k]) continue;
            int eid = tc.eids[k];
            if (routes[eid].count == 0) {
                if (!has_cold || L.gu_hot_slot[eid] >= 0) hot_eids[n_hot++] = eid;
                else                                      cold_eids[n_cold++] = eid;
            }
            int idx = routes[eid].count++;
            routes[eid].toks[idx] = t;
            routes[eid].ranks[idx] = active_count[t]++;
            routes[eid].rws[idx] = tc.probs[k] * renorm;
        }
        if (timing && has_cold) {
            timing->active_k_sum += static_cast<uint64_t>(kept_cnt);
            timing->active_k_cnt += 1;
            timing->pruned_experts += (K_cap - kept_cnt);
        }
    }
    if(has_cold)for(int i=0;i<n_cold;++i) {
        const int eid=cold_eids[i];
        cold_store_->record_route(L.layer_idx,eid,routes[eid].count);
    }
    // Diagnostic only, no prompt IDs, model values or responses. Replay
    // just the unique disk-cache access order for cache sizing.
    static const bool trace=std::getenv("LAMQ_ROUTE_TRACE")!=nullptr;
    if(trace && has_cold) {
        std::fprintf(stderr,"ROUTE %d %d %d %d %d",int(allow_prune),L.layer_idx,B,n_hot,n_cold);
        for(int i=0;i<n_cold;++i) {
            int e=cold_eids[i];
            std::fprintf(stderr," %d,%d,%d,%d",e,int(L.gu_fmt_ids[e]),int(L.dn_fmt_ids[e]),routes[e].count);
        }
        std::fprintf(stderr,"\n");
    }
    auto tm_sub0 = clk::now();
    if (prof_.on && has_cold) prof_.moe_router_ms += ms(tm_r0, tm_sub0);

    // 2. IMMEDIATELY fire Wave 1 of Optane io_uring O_DIRECT reads
    // One shared pool for prompt and verification reads. The IO thread
    // still throttles the hardware queue to 12 outstanding commands.
    constexpr int MAX_WAVE = 48;
    int wave1_end = has_cold ? std::min(n_cold, MAX_WAVE) : 0;
    std::vector<ColdExpertView> lru_hits;
    double io_before = has_cold ? cold_store_->io_wait_ms : 0.0;
    uint64_t bytes_before = has_cold ? cold_store_->bytes_read : 0;
    int n_inflight = 0;

    const uint64_t early_before=has_cold ? cold_store_->predicted_hits : 0;
    if (wave1_end > 0 || (has_cold && cold_store_->prefetch_pending())) {
        std::vector<std::pair<int, float>> reqs;
        reqs.reserve(wave1_end);
        for (int i = 0; i < wave1_end; ++i) reqs.push_back({cold_eids[i], 1.0f});
        n_inflight = cold_store_->submit_misses(L.layer_idx, reqs, lru_hits);
    }

    if (timing) {
        timing->hot_experts_hit += n_hot;
        int early=has_cold ? int(cold_store_->predicted_hits-early_before) : 0;
        timing->lru_experts_hit += static_cast<int>(lru_hits.size())-early;
        timing->cold_experts_read += n_inflight+early;
    }

    auto tm_s0 = clk::now();
    if(schedule && plan.issue!=dispatch::Stamp{}){
        float waited=float((cold_store_->io_wait_ms-io_before)*1000.);
        plan.totals.pre_wait+=waited;
        window.observe(dispatch::us(plan.issue,tm_sub0),waited,plan.step_offers,
                       int(cold_store_->predicted_hits-early_before));
    }

    if (prof_.on && has_cold) prof_.moe_submit_ms += ms(tm_sub0, tm_s0);

    // 3. WHILE OPTANE DMAs: compute Batched Shared Expert
    int SI = cfg_.shared_expert_intermediate_size;
    std::vector<float> sh_g(static_cast<size_t>(B) * SI);
    std::vector<float> sh_u(static_cast<size_t>(B) * SI);
    std::vector<float> sh_mid(static_cast<size_t>(B) * SI);
    std::vector<float> sh_gate_raw(B);
    auto finish_shared=[&](){
        bool accelerated=shared_launched && lanes.finish_gate(L,sh_g.data(),sh_u.data(),B);
        if(accelerated && lanes.auditing()){
            std::vector<float> rg(B*SI),ru(B*SI);
            run_linear_batch(L.shared_gate,x_batch,rg.data(),SI,B,false,nullptr);
            run_linear_batch(L.shared_up,x_batch,ru.data(),SI,B,false,nullptr);
            accelerated=lanes.inspect(L.layer_idx,sh_g.data(),sh_u.data(),rg.data(),ru.data(),B);
        }
        if(!accelerated && !(use_sdot_ && flow::twin(pool_,L.shared_gate,L.shared_up,x_batch,B,sh_g.data(),sh_u.data()))){
            run_linear_batch(L.shared_gate, x_batch, sh_g.data(), SI, B, false, nullptr);
            run_linear_batch(L.shared_up, x_batch, sh_u.data(), SI, B, false, nullptr);
        }
        silu_mul_f32_neon(sh_g.data(), sh_u.data(), sh_mid.data(), static_cast<int>(sh_mid.size()));
        run_linear_batch(L.shared_down, sh_mid.data(), out_batch, H, B, false, sh_gate_raw.data());
    };
    gemm_bf16_rows_batch(L.shared_gate_bf16, x_batch, sh_gate_raw.data(), 1, nullptr, B, 0, 1, H, false);
    for (int t = 0; t < B; ++t) sh_gate_raw[t] = spec_sigmoid(sh_gate_raw[t]);
    if(!shared_launched)finish_shared();
    auto consume_shared=[&](bool early){
        if(!shared_launched || shared_done)return;
        if(schedule){
            const float age=dispatch::us(tm_r0,clk::now());
            const double wait=lanes.calls.wait_gate;
            finish_shared();
            plan.consumed(window,early,age,float((lanes.calls.wait_gate-wait)*1000.));
        }else finish_shared();
        shared_done=true;
    };
    auto tm_h0 = clk::now();
    if (prof_.on && has_cold) prof_.moe_shared_ms += ms(tm_s0, tm_h0);

    // 4. Precompute shared gu RHT + reversed Q8 activation ONCE per token!
    int nb_h = H >> 6;
    std::vector<int8_t> xrev_q8(static_cast<size_t>(B) * H);
    std::vector<float> xrev_sc(static_cast<size_t>(B) * nb_h);
    std::vector<float> xrev_f32(use_sdot_ ? 0 : static_cast<size_t>(B) * H);
    std::vector<uint16_t> xrev_f16(!use_sdot_ && fast_f16_ ? static_cast<size_t>(B) * H : 0);
    alignas(64) float xr_tmp[2048];
    for (int t = 0; t < B; ++t) {
        rht_in_f32(x_batch + static_cast<size_t>(t) * H, L.gu_s_in, xr_tmp, H);
        if (use_sdot_) {
            prepare_x_rev_q8_blk64(xr_tmp, xrev_q8.data() + static_cast<size_t>(t) * H,
                                   xrev_sc.data() + static_cast<size_t>(t) * nb_h, H);
        } else {
            prepare_x_rev(xr_tmp, xrev_f32.data() + static_cast<size_t>(t) * H,
                          fast_f16_ ? (xrev_f16.data() + static_cast<size_t>(t) * H) : nullptr, H);
        }
    }
    if (prof_.on && has_cold) prof_.moe_rht_ms += ms(tm_h0, clk::now());

    // Round 7: Coarse-Grained Fused Batch-of-Experts execution (2 barriers per ready batch!)
    //   - Phase 1: ONE parallel_for(N * 2*I, 64) across all N ready experts' gate_up
    //   - Phase 1.5: NEON SwiGLU + RHT + Q8 prep
    //   - Phase 2: parallel writes to separate buffers, then reduce by router rank.
    struct ReadyExpert {
        int eid;
        QuantFmt gf, df;
        const uint32_t* g_codes;
        const uint16_t* g_scales;
        const uint32_t* d_codes;
        const uint16_t* d_scales;
        const uint8_t* d_sin_bits;
    };

    const int two_I = 2 * I;
    const int nb_i = I >> 6;
    std::vector<float> gu_all;
    std::vector<int8_t> dn_q8_all;
    std::vector<float> dn_sc_all;
    std::vector<const int8_t*> gu_xptrs_all, dn_xptrs_all;
    std::vector<const float*> gu_sptrs_all, dn_sptrs_all;
    std::vector<float*> gu_yptrs_all, dn_yptrs_all;
    std::vector<float> dn_rws_all;
    // Cold experts complete in different orders. Keep their contributions
    // separated until the final router-ordered reduction, including LRU hits.
    std::vector<float> weighted(use_sdot_ ? size_t(B) * K_cap * H : 0);

    auto run_experts_fused = [&](const std::vector<ReadyExpert>& ready) {
        int N = static_cast<int>(ready.size());
        if (N <= 0) return;

        if (!use_sdot_) {
            alignas(64) int8_t dn_sin[512];
            for (const auto& re : ready) {
                const auto& rt = routes[re.eid];
                const char* gfn = spec_fmt_id_to_name(static_cast<int>(re.gf));
                const char* dfn = spec_fmt_id_to_name(static_cast<int>(re.df));
                const float* glut32 = luts_f32_map.at(gfn).data();
                const uint16_t* glut16 = luts_f16_map.at(gfn).data();
                const float* dlut32 = luts_f32_map.at(dfn).data();
                const uint16_t* dlut16 = luts_f16_map.at(dfn).data();
                unpack_signs_bits(re.d_sin_bits, dn_sin, I);
                for (int k = 0; k < rt.count; ++k) {
                    int tok = rt.toks[k];
                    pool_.parallel_for(two_I, 32, [&](int r0, int r1) {
                        gemv_rtr_rows(re.g_codes, re.g_scales, glut32, glut16,
                                      xrev_f32.data() + static_cast<size_t>(tok) * H,
                                      fast_f16_ ? (xrev_f16.data() + static_cast<size_t>(tok) * H) : nullptr,
                                      scr_gu_.data(), r0, r1, H, re.gf, fast_f16_, false, 1.0f);
                    });
                    silu_mul_f32_neon(scr_gu_.data(), scr_gu_.data() + I, scr_mid_.data(), I);
                    rht_in_f32(scr_mid_.data(), dn_sin, scr_dn_rht_.data(), I);
                    prepare_x_rev(scr_dn_rht_.data(), scr_dn_rev_.data(), fast_f16_ ? scr_dn_rev_f16_.data() : nullptr, I);
                    pool_.parallel_for(H, 64, [&](int r0, int r1) {
                        gemv_rtr_rows(re.d_codes, re.d_scales, dlut32, dlut16,
                                      scr_dn_rev_.data(), scr_dn_rev_f16_.data(),
                                      out_batch + static_cast<size_t>(tok) * H, r0, r1, I, re.df, fast_f16_, true, rt.rws[k]);
                    });
                }
            }
            return;
        }

        struct FusedMeta {
            int tok_off;
            int m_tok;
            const uint8_t* glut_tbl;
            const uint16_t* gpair2;
            const uint16_t* gpair3;
            float gscale;
            const uint8_t* dlut_tbl;
            const uint16_t* dpair2;
            const uint16_t* dpair3;
            float dscale;
        };
        std::vector<FusedMeta> metas(N);
        int tot_tok = 0;
        for (int e = 0; e < N; ++e) {
            const auto& re = ready[e];
            const auto& rt = routes[re.eid];
            const char* gfn = spec_fmt_id_to_name(static_cast<int>(re.gf));
            const char* dfn = spec_fmt_id_to_name(static_cast<int>(re.df));
            const auto& glut8 = luts_i8_map.at(gfn);
            const auto& dlut8 = luts_i8_map.at(dfn);
            metas[e] = FusedMeta{
                tot_tok, rt.count,
                glut8.table.data(),
                glut8.pair_rtr2.empty() ? nullptr : glut8.pair_rtr2.data(),
                glut8.pair_rtr3.empty() ? nullptr : glut8.pair_rtr3.data(),
                glut8.scale,
                dlut8.table.data(),
                dlut8.pair_rtr2.empty() ? nullptr : dlut8.pair_rtr2.data(),
                dlut8.pair_rtr3.empty() ? nullptr : dlut8.pair_rtr3.data(),
                dlut8.scale
            };
            tot_tok += rt.count;
            if (prof_.on && has_cold) {
                if (rt.count == 1) ++prof_.moe_m1_calls; else ++prof_.moe_m2plus_calls;
                auto bump = [&](QuantFmt f) {
                    if (f == QuantFmt::RTR2) ++prof_.moe_rtr2_calls;
                    else if (f == QuantFmt::RTR3) ++prof_.moe_rtr3_calls;
                    else ++prof_.moe_rtr4_calls;
                };
                bump(re.gf);
                bump(re.df);
            }
        }

        gu_all.resize(static_cast<size_t>(tot_tok) * two_I);
        dn_q8_all.resize(static_cast<size_t>(tot_tok) * I);
        dn_sc_all.resize(static_cast<size_t>(tot_tok) * nb_i);
        gu_xptrs_all.resize(tot_tok);
        gu_sptrs_all.resize(tot_tok);
        gu_yptrs_all.resize(tot_tok);
        dn_xptrs_all.resize(tot_tok);
        dn_sptrs_all.resize(tot_tok);
        dn_yptrs_all.resize(tot_tok);
        dn_rws_all.resize(tot_tok);

        for (int e = 0; e < N; ++e) {
            const auto& rt = routes[ready[e].eid];
            int base = metas[e].tok_off;
            for (int k = 0; k < rt.count; ++k) {
                int tok = rt.toks[k];
                int slot = base + k;
                gu_xptrs_all[slot] = xrev_q8.data() + static_cast<size_t>(tok) * H;
                gu_sptrs_all[slot] = xrev_sc.data() + static_cast<size_t>(tok) * nb_h;
                gu_yptrs_all[slot] = gu_all.data() + static_cast<size_t>(slot) * two_I;
                dn_xptrs_all[slot] = dn_q8_all.data() + static_cast<size_t>(slot) * I;
                dn_sptrs_all[slot] = dn_sc_all.data() + static_cast<size_t>(slot) * nb_i;
                dn_yptrs_all[slot] = weighted.data() + (size_t(tok) * K_cap + rt.ranks[k]) * H;
                dn_rws_all[slot] = rt.rws[k];
            }
        }

        // Phase 1: ONE parallel_for across all N experts' gate_up rows [0, N * 2*I)
        auto te0 = clk::now();
        pool_.parallel_for(N * two_I, N<=2 ? 16 : 64, [&](int idx0, int idx1) {
            int cur = idx0;
            while (cur < idx1) {
                int e = cur / two_I;
                int r0 = cur - e * two_I;
                int r1 = std::min(two_I, r0 + (idx1 - cur));
                const auto& re = ready[e];
                const auto& fm = metas[e];
                gemm_rtr_sdot_rows_batch(re.g_codes, re.g_scales, fm.glut_tbl, fm.gpair2, fm.gscale,
                                         gu_xptrs_all.data() + fm.tok_off,
                                         gu_sptrs_all.data() + fm.tok_off,
                                         gu_yptrs_all.data() + fm.tok_off,
                                         nullptr, fm.m_tok, r0, r1, H, re.gf, false, fm.gpair3);
                cur += (r1 - r0);
            }
        });
        auto te1 = clk::now();

        // Phase 1.5: Vectorized NEON SwiGLU + RHT + Q8 prep across all N experts
        alignas(64) int8_t dn_sin[512];
        alignas(64) float mid_tmp[512];
        alignas(64) float dn_rht[512];
        for (int e = 0; e < N; ++e) {
            const auto& re = ready[e];
            const auto& fm = metas[e];
            unpack_signs_bits(re.d_sin_bits, dn_sin, I);
            for (int k = 0; k < fm.m_tok; ++k) {
                int slot = fm.tok_off + k;
                const float* gu_k = gu_all.data() + static_cast<size_t>(slot) * two_I;
                silu_mul_f32_neon(gu_k, gu_k + I, mid_tmp, I);
                rht_in_f32(mid_tmp, dn_sin, dn_rht, I);
                prepare_x_rev_q8_blk64(dn_rht,
                                       dn_q8_all.data() + static_cast<size_t>(slot) * I,
                                       dn_sc_all.data() + static_cast<size_t>(slot) * nb_i, I);
            }
        }
        auto te2 = clk::now();

        // Independent rows across experts. A worker stays on one weight
        // stream for a whole chunk and no output element has two writers.
        pool_.parallel_for(N * H, 128, [&](int cur, int end) {
            while (cur < end) {
                int e = cur / H;
                int r0 = cur - e * H;
                int r1 = std::min(H, r0 + end - cur);
                const auto& re = ready[e];
                const auto& fm = metas[e];
                gemm_rtr_sdot_rows_batch(re.d_codes, re.d_scales, fm.dlut_tbl, fm.dpair2, fm.dscale,
                                         dn_xptrs_all.data() + fm.tok_off,
                                         dn_sptrs_all.data() + fm.tok_off,
                                         dn_yptrs_all.data() + fm.tok_off,
                                         dn_rws_all.data() + fm.tok_off,
                                         fm.m_tok, r0, r1, I, re.df, false, fm.dpair3);
                cur += r1 - r0;
            }
        });
        auto te3 = clk::now();
        if (prof_.on && has_cold) {
            prof_.moe_fused_gu_ms += ms(te0, te1);
            prof_.moe_rht_ms += ms(te1, te2);
            prof_.moe_fused_dn_ms += ms(te2, te3);
            prof_.moe_fused_batches += 1;
            prof_.moe_fused_experts += static_cast<uint64_t>(N);
        }
    };

    // 5+6. Fuse ALL ready Hot Resident Experts + Wave 1 LRU hits into ONE coarse-grained batch!
    //      (runs while Optane Wave 1 DMAs in the background!)
    std::vector<ReadyExpert> ready_batch;
    ready_batch.reserve(static_cast<size_t>(n_hot) + lru_hits.size() + 8);
    for (int hi = 0; hi < n_hot; ++hi) {
        int eid = hot_eids[hi];
        int gf_id = L.gu_fmt_ids[eid];
        int df_id = L.dn_fmt_ids[eid];
        int gsl = L.gu_hot_slot[eid];
        int dsl = L.dn_hot_slot[eid];
        const auto& gs = L.gu_slabs.at(gf_id);
        const auto& ds = L.dn_slabs.at(df_id);
        ready_batch.push_back(ReadyExpert{
            eid, gs.fmt, ds.fmt,
            gs.codes + static_cast<size_t>(gsl) * gs.codes_stride_u32,
            gs.scales + static_cast<size_t>(gsl) * gs.scales_stride,
            ds.codes + static_cast<size_t>(dsl) * ds.codes_stride_u32,
            ds.scales + static_cast<size_t>(dsl) * ds.scales_stride,
            ds.s_in_bits + static_cast<size_t>(dsl) * ds.sin_stride
        });
    }
    for (const auto& cv : lru_hits) {
        ready_batch.push_back(ReadyExpert{
            cv.expert_id, cv.gu_fmt, cv.dn_fmt,
            cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
        });
    }
    if (stream_experts() && use_sdot_ && H==2048 && I==512 && wave1_end==n_cold && B*K_cap<=256) {
        const QuantLutI8* tbl[256]{};
        for(int fid=1;fid<=3;++fid){
            auto it=luts_i8_map.find(spec_fmt_id_to_name(fid));
            if(it!=luts_i8_map.end())tbl[fid]=&it->second;
        }
        ColdExpertView views[256];
        int nv=0;
        for(const auto& e:ready_batch){
            views[nv++]={e.eid,1.f,e.gf,e.df,e.g_codes,e.g_scales,e.d_codes,e.d_scales,e.d_sin_bits};
        }
        if(schedule){
            // Order ready CPU work by useful MACs per encoded byte. The
            // output still goes to the original (token,router rank) slot.
            float score[256]{};
            int64_t resident_bytes=0;
            int positions=0,original[256];
            for(int i=0;i<nv;++i){
                auto& v=views[i];int e=v.expert_id;
                int uses=routes[e].count;original[i]=e;
                if(uses>1)++plan.totals.shared_rows;
                positions+=uses;
                resident_bytes+=dispatch::bytes(int(v.gu_fmt),int(v.dn_fmt));
                score[e]=dispatch::intensity(int(v.gu_fmt),int(v.dn_fmt),uses);
            }
            if(nv>1){
                ++plan.totals.order;
                // Stable insertion for small lists, no allocation in the layer loop.
                for(int i=1;i<nv;++i){
                    auto v=views[i];int a=i;
                    while(a && score[views[a-1].expert_id]<score[v.expert_id]){
                        views[a]=views[a-1];--a;
                    }
                    views[a]=v;
                }
                for(int i=0;i<nv;++i)plan.totals.moved+=original[i]!=views[i].expert_id;
            }
            const float intensity=resident_bytes ? 3145728.f*positions/resident_bytes:0.f;
            if(shared_launched && plan.early(window,dispatch::us(tm_r0,clk::now()),
                              n_inflight,nv,intensity,B))consume_shared(true);
        }
        int chosen=-1;
        if(schedule && lanes.tri && shared_launched && !protect_moe_ && draft_slack_>0){
            int e=lanes.hot_ids[L.layer_idx];
            if(routes[e].count>0 && routes[e].count<=4){
                for(int i=0;i<nv;++i)if(views[i].expert_id==e){
                    chosen=e;std::swap(views[i],views[nv-1]);break;
                }
            }
        }
        flow::execute(pool_,cold_store_.get(),n_inflight,views,nv,routes,tbl,xrev_q8.data(),xrev_sc.data(),
                      weighted.data(),K_cap,prof_.on && has_cold ? &flow_profile : nullptr,has_cold ? L.layer_idx : 40,chosen);
    } else {
    run_experts_fused(ready_batch);

    // 6b. Reap Wave 1 Optane CQEs in coarse-grained ready batches (drain all completed CQEs together!)
    int reaped_w1 = 0;
    while (reaped_w1 < n_inflight) {
        ready_batch.clear();
        ColdExpertView cv = cold_store_->wait_next();
        ready_batch.push_back(ReadyExpert{
            cv.expert_id, cv.gu_fmt, cv.dn_fmt,
            cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
        });
        ++reaped_w1;
        while (reaped_w1 < n_inflight && cold_store_->try_pop_next(cv)) {
            ready_batch.push_back(ReadyExpert{
                cv.expert_id, cv.gu_fmt, cv.dn_fmt,
                cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
            });
            ++reaped_w1;
        }
        run_experts_fused(ready_batch);
    }

    // 7. Any remaining cold waves in this layer
    for (int w0 = wave1_end; has_cold && w0 < n_cold; w0 += MAX_WAVE) {
        int w1 = std::min(n_cold, w0 + MAX_WAVE);
        std::vector<std::pair<int, float>> reqs;
        reqs.reserve(w1 - w0);
        for (int i = w0; i < w1; ++i) reqs.push_back({cold_eids[i], 1.0f});
        std::vector<ColdExpertView> w_hits;
        int w_inf = cold_store_->submit_misses(L.layer_idx, reqs, w_hits);
        if (timing) {
            timing->lru_experts_hit += static_cast<int>(w_hits.size());
            timing->cold_experts_read += w_inf;
        }
        if (!w_hits.empty()) {
            ready_batch.clear();
            for (const auto& cv : w_hits) {
                ready_batch.push_back(ReadyExpert{
                    cv.expert_id, cv.gu_fmt, cv.dn_fmt,
                    cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
                });
            }
            run_experts_fused(ready_batch);
        }
        int reaped_w = 0;
        while (reaped_w < w_inf) {
            ready_batch.clear();
            ColdExpertView cv = cold_store_->wait_next();
            ready_batch.push_back(ReadyExpert{
                cv.expert_id, cv.gu_fmt, cv.dn_fmt,
                cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
            });
            ++reaped_w;
            while (reaped_w < w_inf && cold_store_->try_pop_next(cv)) {
                ready_batch.push_back(ReadyExpert{
                    cv.expert_id, cv.gu_fmt, cv.dn_fmt,
                    cv.gu_codes, cv.gu_scales, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits
                });
                ++reaped_w;
            }
            run_experts_fused(ready_batch);
        }
    }

    }
    // Shared and routed contributions are independent. Keep the NPU
    // in flight until the routed workers have produced every partial sum.
    consume_shared(false);
    if (use_sdot_) {
        for (int t = 0; t < B; ++t) {
            float* dst = out_batch + size_t(t) * H;
            for (int k = 0; k < active_count[t]; ++k) {
                const float* part = weighted.data() + (size_t(t) * K_cap + k) * H;
                for (int j = 0; j < H; ++j) dst[j] += part[j];
            }
        }
    }
    if (timing && has_cold) {
        timing->moe_io_wait_ms += (cold_store_->io_wait_ms - io_before);
        timing->cold_bytes_read += (cold_store_->bytes_read - bytes_before);
    }
}

// ============================================================================
// Batched LM Head (all 12 buckets for lossless verify, or 0..max_bucket for draft!)
// ============================================================================
void Qwen4Engine::run_lm_head_batch(const float* x_batch, int B, float* logits_batch, int max_bucket) {
    int D = cfg_.hidden_size;
    int V = cfg_.vocab_size;
    int nb = D >> 6;
    int n_bk = static_cast<int>(head_buckets_.size());
    int limit_bk = (max_bucket >= 0 && max_bucket < n_bk) ? (max_bucket + 1) : n_bk;

    if (limit_bk < n_bk) {
        std::fill_n(logits_batch, static_cast<size_t>(B) * V, -1e30f);
    }
    static thread_local std::vector<float> bucket_out_tls;
    static thread_local std::vector<int8_t> xq8_tls;
    static thread_local std::vector<float> xsc_tls;
    xq8_tls.resize(static_cast<size_t>(B) * D);
    xsc_tls.resize(static_cast<size_t>(B) * nb);
    int8_t* xq8_p = xq8_tls.data();
    float* xsc_p = xsc_tls.data();
    alignas(64) float xr_tmp[2048];

    for (int bi = 0; bi < limit_bk; ++bi) {
        const auto& bk = head_buckets_[bi];
        bucket_out_tls.resize(static_cast<size_t>(B) * bk.m);
        float* bo_p = bucket_out_tls.data();
        if (bk.fmt == QuantFmt::FP16) {
            pool_.parallel_for(bk.m, 32, [&](int r0, int r1) {
                if (bk.dense_is_bf16)
                    gemm_bf16_rows_batch(reinterpret_cast<const uint16_t*>(bk.codes), x_batch,
                                         bo_p, bk.m, nullptr, B, r0, r1, D, false);
                else
                    gemm_f16_rows_batch(reinterpret_cast<const uint16_t*>(bk.codes), x_batch,
                                        bo_p, bk.m, nullptr, B, r0, r1, D, false);
            });
        } else {
            int bits = (bk.fmt == QuantFmt::LM8) ? 8 : (bk.fmt == QuantFmt::LM6 ? 6 : (bk.fmt == QuantFmt::LM5 ? 5 : 4));
            int chunk = std::max(64, std::min(512, bk.m / 24));
            if (use_sdot_) {
                for (int t = 0; t < B; ++t) {
                    rht_in_f32(x_batch + static_cast<size_t>(t) * D, bk.s_in, xr_tmp, D);
                    quantize_x_q8_blk64(xr_tmp, xq8_p + static_cast<size_t>(t) * D,
                                        xsc_p + static_cast<size_t>(t) * nb, D);
                }
                if (bk.panel) pool_.parallel_for(bk.m/4, 32, [&](int a, int b) {
                    panel_sdot(bk.panel,bk.scales_f16,bk.lut_u8,bk.lut_i8_scale,
                               xq8_p,xsc_p,bo_p,bk.m,nullptr,B,a*4,b*4,D,5,false);
                });
                else pool_.parallel_for(bk.m, chunk, [&](int r0, int r1) {
                    gemm_lm_sdot_rows_batch(bk.codes, bk.scales_f16, bk.lut_u8, bk.lut_i8_scale,
                                            xq8_p, xsc_p, bo_p, bk.m, nullptr,
                                            B, r0, r1, D, bits, false);
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    rht_in_f32(x_batch + static_cast<size_t>(t) * D, bk.s_in, scr_rht_.data(), D);
                    if (fast_f16_) convert_f32_to_f16(scr_rht_.data(), scr_f16_.data(), D);
                    pool_.parallel_for(bk.m, chunk, [&](int r0, int r1) {
                        gemv_lm_rows(bk.codes, bk.scales_f16, bk.lut_f32, bk.lut_f16,
                                     scr_rht_.data(), scr_f16_.data(),
                                     bo_p + static_cast<size_t>(t) * bk.m,
                                     r0, r1, D, bits, fast_f16_, false, 1.0f);
                    });
                }
            }
        }
        for (int t = 0; t < B; ++t) {
            const float* src = bo_p + static_cast<size_t>(t) * bk.m;
            float* dst = logits_batch + static_cast<size_t>(t) * V;
            for (int i = 0; i < bk.m; ++i) dst[bk.rows[i]] = src[i];
        }
    }
}

// Restrict only MTP proposals. Keep the high-frequency buckets and use the
// previous target distribution to select contiguous blocks in the long tail.
// The main model always scores every vocabulary row, including stop tokens.
static constexpr int draft_block_size = 128;
void Qwen4Engine::select_draft_blocks(int max_bucket) {
    const int nb = int(head_buckets_.size());
    draft_blocks_.clear();
    if (!use_sdot_ || nb < 10 || std::getenv("LAMQ_FULL_DRAFT")) return;
    draft_blocks_.resize(nb);
    struct Block {float score; int bucket, start;};
    std::vector<Block> candidates;
    for (int i = 9; i < nb && (max_bucket < 0 || i <= max_bucket); ++i) {
        const auto& bk = head_buckets_[i];
        if (bk.fmt != QuantFmt::LM5) continue;
        for(int r=0; r<bk.m; r+=draft_block_size) {
            float mx=-1e30f, sum=0.f;
            const int end = std::min(r+draft_block_size,bk.m);
            for(int k=r; k<end; ++k) {
                float v = logits_[bk.rows[k]];
                mx=std::max(mx,v);
                sum+=v;
            }
            candidates.push_back({mx+sum/(end-r), i,r});
        }
    }
    static const int shortlist=std::clamp(int(env_float("LAMQ_DRAFT_BLOCKS",184)),32,2048);
    const size_t limit = std::min<size_t>(shortlist,candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin()+limit, candidates.end(),
                      [](const Block& a,const Block& b){return a.score>b.score;});
    for (size_t i=0; i<limit; ++i) {
        const auto& e=candidates[i];
        draft_blocks_[e.bucket].push_back(e.start);
    }
    for (auto& offsets:draft_blocks_) std::sort(offsets.begin(),offsets.end());
}

int Qwen4Engine::run_lm_head_argmax(const float* x, int max_bucket, float* margin) {
    int D = cfg_.hidden_size;
    int n_bk = static_cast<int>(head_buckets_.size());
    int limit_bk = (max_bucket >= 0 && max_bucket < n_bk) ? (max_bucket + 1) : n_bk;

    int best_tok = 0;
    float best_val = -1e30f;
    float second = -1e30f;
    std::vector<float> bucket_out;

    for (int bi = 0; bi < limit_bk; ++bi) {
        const auto& bk = head_buckets_[bi];
        bucket_out.resize(bk.m);
        if (bi>=9 && !draft_blocks_.empty() && bk.fmt==QuantFmt::LM5) {
            const auto& offsets = draft_blocks_[bi];
            if (offsets.empty()) continue;
            rht_in_f32(x, bk.s_in, scr_rht_.data(), D);
            quantize_x_q8_blk64(scr_rht_.data(), scr_q8_.data(), scr_q8_sc_.data(), D);
            pool_.parallel_for(int(offsets.size()), 2, [&](int r0, int r1) {
                for (int j=r0; j<r1; ++j) {
                    int start = offsets[j];
                    if (bk.panel)
                        panel_sdot(bk.panel,bk.scales_f16,bk.lut_u8,bk.lut_i8_scale,
                                   scr_q8_.data(),scr_q8_sc_.data(),bucket_out.data(),bk.m,nullptr,
                                   1,start,std::min(start+draft_block_size,bk.m),D,5,false);
                    else gemv_lm_sdot_rows(bk.codes, bk.scales_f16, bk.lut_u8, bk.lut_i8_scale,
                                      scr_q8_.data(), scr_q8_sc_.data(), bucket_out.data(),
                                      start,std::min(start+draft_block_size,bk.m),D,5,false,1.f);
                }
            });
            for(int start:offsets)
                for(int i=start; i<std::min(start+draft_block_size,bk.m); ++i) {
                    if (bucket_out[i]>best_val) {
                        second=best_val; best_val=bucket_out[i]; best_tok=bk.rows[i];
                    } else if(bucket_out[i]>second) second=bucket_out[i];
                }
            continue;
        }
        if (bk.fmt == QuantFmt::FP16) {
            pool_.parallel_for(bk.m, 32, [&](int r0, int r1) {
                if (bk.dense_is_bf16)
                    gemv_bf16_rows(reinterpret_cast<const uint16_t*>(bk.codes), x, bucket_out.data(), r0, r1, D);
                else
                    gemv_f16_rows(reinterpret_cast<const uint16_t*>(bk.codes), x, bucket_out.data(), r0, r1, D);
            });
        } else {
            rht_in_f32(x, bk.s_in, scr_rht_.data(), D);
            int bits = (bk.fmt == QuantFmt::LM8) ? 8 : (bk.fmt == QuantFmt::LM6 ? 6 : (bk.fmt == QuantFmt::LM5 ? 5 : 4));
            int chunk = std::max(64, std::min(512, bk.m / 24));
            if (use_sdot_) {
                quantize_x_q8_blk64(scr_rht_.data(), scr_q8_.data(), scr_q8_sc_.data(), D);
                if (bk.panel) pool_.parallel_for(bk.m/4, 32, [&](int a, int b) {
                    panel_sdot(bk.panel,bk.scales_f16,bk.lut_u8,bk.lut_i8_scale,
                               scr_q8_.data(),scr_q8_sc_.data(),bucket_out.data(),bk.m,nullptr,1,a*4,b*4,D,5,false);
                }, bk.m >= 4096 ? 3 : 0);
                else pool_.parallel_for(bk.m, chunk, [&](int r0, int r1) {
                    gemv_lm_sdot_rows(bk.codes, bk.scales_f16, bk.lut_u8, bk.lut_i8_scale,
                                      scr_q8_.data(), scr_q8_sc_.data(),
                                      bucket_out.data(), r0, r1, D, bits, false, 1.0f);
                });
            } else {
                if (fast_f16_) convert_f32_to_f16(scr_rht_.data(), scr_f16_.data(), D);
                pool_.parallel_for(bk.m, chunk, [&](int r0, int r1) {
                    gemv_lm_rows(bk.codes, bk.scales_f16, bk.lut_f32, bk.lut_f16,
                                 scr_rht_.data(), scr_f16_.data(),
                                 bucket_out.data(), r0, r1, D, bits, fast_f16_, false, 1.0f);
                });
            }
        }
        for (int i = 0; i < bk.m; ++i) {
            if (bucket_out[i] > best_val) {
                second = best_val;
                best_val = bucket_out[i];
                best_tok = bk.rows[i];
            } else if (bucket_out[i] > second) second = bucket_out[i];
        }
    }
    if (margin) *margin = best_val - second;
    return best_tok;
}

// ============================================================================
// Batched Target Forward Step (Prefill & Speculative Verification)
// ============================================================================
void Qwen4Engine::step_batch(const int* token_ids, int B,
                             bool compute_logits, bool logits_last_only, bool record_verify,
                             StepTiming* timing,
                             std::vector<float>* wide_hidden_out,
                             std::vector<float>* logits_out) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (timing) *timing = StepTiming{};
    auto t_start = clk::now();
    if(!record_verify)flush_gdn();
    cold_store_->begin_batch(B,record_verify);

    int H = cfg_.hidden_size;
    int C = cfg_.hc_count;
    int W = C * H;
    int start_pos = state_.seen_tokens;

    if (record_verify) {
        vrb_.start_pos = start_pos;
        vrb_.batch_len = B;
    }

    // 1. O_DIRECT Embeddings for all B tokens -> repeat x4 into [B, 8192]
    std::vector<float> h_wide(static_cast<size_t>(B) * W);
    alignas(64) float emb[2048];
    for (int t = 0; t < B; ++t) {
        embed_->lookup_token(token_ids[t], emb);
        for (int c = 0; c < C; ++c) {
            std::memcpy(h_wide.data() + (static_cast<size_t>(t) * C + c) * H,
                        emb, static_cast<size_t>(H) * sizeof(float));
        }
    }
    if (timing) timing->embed_ple_ms += ms(t_start, clk::now());

    // 2. 40 Decoder Layers
    std::vector<float> h_in(static_cast<size_t>(B) * H);
    std::vector<float> inj(static_cast<size_t>(B) * 8);
    std::vector<float> attn_out(static_cast<size_t>(B) * H);
    std::vector<float> moe_out(static_cast<size_t>(B) * H);

    int forecast=0;
    auto& plan=dispatch::controller;
    const bool schedule=dispatch::enabled() && record_verify && cfg_.num_hidden_layers==40 && H==2048;
    if(schedule)plan.begin(this);
    static const int forecast_max=std::clamp(int(env_float("LAMQ_HINT_WIDTH",2)),1,6);
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const auto& L = layers_[li];
        if (L.has_ple) {
            auto tp0 = clk::now();
            run_ple_batch(L, token_ids, B, h_wide.data(), record_verify);
            if (timing) timing->embed_ple_ms += ms(tp0, clk::now());
        }

        auto ta0 = clk::now();
        // The hint and the attention input share h_wide but have no dependency.
        // Start the GPU before the attention projection. Its scores may only
        // change read timing. Actual routing always uses the post-attention input.
        // Use the pre-attention residual to start likely cold reads. These
        // scores never feed the actual router or the model state.
        static const int verify_ahead=std::clamp(int(env_float("LAMQ_AHEAD",3)),0,6);
        static const int prompt_ahead=std::clamp(int(env_float("LAMQ_PROMPT_AHEAD",5)),0,12);
        static const int prune_ahead=std::clamp(int(env_float("LAMQ_PRUNE_AHEAD",2)),0,5);
        bool pruning=record_verify && verify_min_prob_>0.f && !protect_moe_;
        int max_read_ahead = !record_verify ? std::min(prompt_ahead, 2+B/2) :
                             (pruning ? prune_ahead : (B==1 ? std::min(verify_ahead,2) : verify_ahead));
        bool hinted=forecast>0;
        if(schedule){plan.issue={};plan.step_offers=0;}
        static const bool tune=env_float("LAMQ_AUTOREAD",1.f)>0;
        if(hinted && tune && record_verify && max_read_ahead>0)
            max_read_ahead=lanes.windows[int(pruning)][li].budget(pruning,B);
        if(schedule && hinted && tune){
            int cap=plan.window(li,B).cap(max_read_ahead,B);
            plan.totals.changed+=cap!=max_read_ahead;
            max_read_ahead=cap;
        }
        // v3: let dispatch::controller keep optimal max_read_ahead & hit rate
        uint64_t start_predictions=cold_store_->predicted, start_hits=cold_store_->predicted_hits;
        static const int use_gate=int(env_float("LAMQ_PRE_GATE",0));
        if (max_read_ahead>0 && use_sdot_ && li>=2 && cfg_.num_experts<=256) {
            int E=cfg_.num_experts;
            std::vector<float> storage;
            float* tmp=forecast && lanes.tri?lanes.output_view(li):nullptr;
            const bool mapped=tmp!=nullptr;
            if(!tmp){storage.resize(B*E);tmp=storage.data();}
            int nscore=forecast;
            if(!mapped && (!forecast || !lanes.finish_router(li,tmp))){
            hinted=false;
            nscore=B;
            std::vector<float> act(B*H);
            if (use_gate) run_gated_residual_batch(L.mlp_hc,h_wide.data(),B,act.data(),nullptr);
            else {
                std::vector<float> nrm(W);
                for(int t=0;t<B;++t) {
                    qwen4_rms_norm_f32(h_wide.data()+size_t(t)*W,L.mlp_hc.hc_norm_f32.data(),
                                       nrm.data(),W,H,cfg_.rms_norm_eps);
                    for(int c=0;c<C;++c) for(int h=0;h<H;++h)
                        act[t*H+h]+=nrm[c*H+h];
                }
            }
            pool_.parallel_for(E,16,[&](int lo,int hi){
                gemm_bf16_rows_batch(L.router_bf16,act.data(),tmp,E,nullptr,B,lo,hi,H,false);
            });
            }
            forecast=0;
            // Compare candidates on a common scale for long prompt batches.
            // Raw magnitudes vary with the token's residual stream.
            if (nscore>=6 || (hinted && nscore>1)) for(int t=0;t<nscore;++t){
                float* p=tmp+t*E;
                float best=*std::max_element(p,p+E);
                for(int e=0;e<E;++e)p[e]-=best;
            }
            std::pair<float,int> ranked[256];
            int count=0;
            for(int e=0;e<E;++e) {
                if(L.gu_hot_slot[e]>=0 || cold_store_->is_cached(li,e))continue;
                float v=-1e30f;
                for(int t=0;t<nscore;++t)v=std::max(v,tmp[t*E+e]);
                if(schedule && hinted){
                    int votes=0;
                    for(int t=0;t<nscore;++t)votes+=tmp[t*E+e]>=v-.7f;
                    v=plan.priority(v,votes,int(L.gu_fmt_ids[e]),int(L.dn_fmt_ids[e]));
                }
                ranked[count++]={-v,e};
            }
            int top=std::min(count,max_read_ahead);
            std::partial_sort(ranked,ranked+top,ranked+count);
            std::vector<std::pair<int,float>> preds;
            preds.reserve(top);
            for(int k=0;k<top;++k)preds.push_back({ranked[k].second,1.f});
            cold_store_->prefetch(li,preds);
            if(lanes.tri)lanes.advances+=int(cold_store_->predicted-start_predictions);
            if(schedule && hinted){
                plan.issue=dispatch::Clock::now();
                plan.step_offers=int(cold_store_->predicted-start_predictions);
                plan.totals.issued+=plan.step_offers;
                for(const auto& p:preds)plan.totals.forecast_bytes+=dispatch::bytes(
                     int(L.gu_fmt_ids[p.first]),int(L.dn_fmt_ids[p.first]));
            }
        }
        // The GPU already consumed the previous residual. Issue the read
        // before computing the attention mixture, extending useful IO overlap.
        run_gated_residual_batch(L.attn_hc,h_wide.data(),B,h_in.data(),inj.data());
        auto thc1 = clk::now();
        if (!L.is_full_attn) {
            run_gdn_batch(L, h_in.data(), B, attn_out.data(), record_verify);
        } else {
            run_full_attn_batch(L, state_.fa_cache[li], h_in.data(), B, attn_out.data(),
                                start_pos, start_pos, record_verify, nullptr);
        }
        auto thc2 = clk::now();
        for (int t = 0; t < B; ++t) {
            hc_combine_inplace_neon(h_wide.data() + static_cast<size_t>(t) * W,
                                    attn_out.data() + static_cast<size_t>(t) * H,
                                    inj.data() + static_cast<size_t>(t) * 8, C, H);
        }
        run_gated_residual_batch(L.mlp_hc, h_wide.data(), B, h_in.data(), inj.data());
        auto ta1 = clk::now();
        if (prof_.on) prof_.dense_hc_ms += ms(ta0, thc1) + ms(thc2, ta1);
        if (timing) timing->attn_hc_ms += ms(ta0, ta1);

        // At layer L the GPU forecasts disk reads for L+1 while the NPU
        // and the CPU execute the two branches of the current feed-forward.
        if((lanes.mask()&1) && li>=1 && li+1<cfg_.num_hidden_layers && max_read_ahead>0 && (lanes.tri || B<=8 || record_verify)){
            const auto& following=layers_[li+1];int take=std::min(B,forecast_max);
            alignas(64) float norm[8192], fallback_input[16*2048];
            float* forecast_input=lanes.input_view();
            if(!forecast_input)forecast_input=fallback_input;
            for(int t=0;t<take;t++){
                qwen4_rms_norm_f32(h_wide.data()+t*W,following.mlp_hc.hc_norm_f32.data(),norm,W,H,cfg_.rms_norm_eps);
                for(int j=0;j<H;++j)forecast_input[t*H+j]=(norm[j]+norm[j+H])+(norm[j+2*H]+norm[j+3*H]);
            }
            if(lanes.start_router(li+1,forecast_input,take))forecast=take;
        }
        run_moe_batch(L, h_in.data(), B, moe_out.data(), luts_i8_, luts_f32_, luts_f16_, true, record_verify, timing);
        if(hinted) {
            auto sent=cold_store_->predicted-start_predictions;
            auto hits=cold_store_->predicted_hits-start_hits;
            lanes.calls.predicted+=sent;
            lanes.calls.useful+=hits;
            if(tune && record_verify)lanes.windows[int(pruning)][li].observe(int(sent),int(hits),pruning);
        }
        for (int t = 0; t < B; ++t) {
            hc_combine_inplace_neon(h_wide.data() + static_cast<size_t>(t) * W,
                                    moe_out.data() + static_cast<size_t>(t) * H,
                                    inj.data() + static_cast<size_t>(t) * 8, C, H);
        }
        auto tm1 = clk::now();
        if (timing) timing->moe_total_ms += ms(ta1, tm1);
    }

    state_.seen_tokens = start_pos + B;
    if (!record_verify) {
        commit_all_fa_kv_groups(state_.seen_tokens);
    }

    if (wide_hidden_out != nullptr) {
        *wide_hidden_out = h_wide;
    }

    // 3. Final Mixer + Batched LM Head
    if (compute_logits) {
        auto th0 = clk::now();
        if (logits_last_only) {
            alignas(64) float h_final[2048];
            run_gated_residual(final_mixer_, h_wide.data() + static_cast<size_t>(B - 1) * W, h_final, nullptr);
            float* dst = logits_out ? (logits_out->resize(cfg_.vocab_size), logits_out->data()) : logits_.data();
            run_lm_head(h_final, dst);
        } else {
            std::vector<float> h_final(static_cast<size_t>(B) * H);
            run_gated_residual_batch(final_mixer_, h_wide.data(), B, h_final.data(), nullptr);
            float* dst = logits_out
                         ? (logits_out->resize(static_cast<size_t>(B) * cfg_.vocab_size), logits_out->data())
                         : logits_.data();
            static const int turbo_vbk = std::clamp(int(env_float("LAMQ_VERIFY_MAX_BUCKET", 10)), -1, 11);
            int vbk = (record_verify && draft_slack_ > 0.f) ? turbo_vbk : -1;
            run_lm_head_batch(h_final.data(), B, dst, vbk);
        }
        if (timing) timing->head_ms = ms(th0, clk::now());
    }
    if (timing) timing->total_ms = ms(t_start, clk::now());
}

// ============================================================================
// Exact Speculative Rollback / O(1) Commit
// ============================================================================
void Qwen4Engine::flush_gdn(){
    const int keep=vrb_.gdn_pending;
    if(keep>1){
        const int nh=cfg_.linear_num_value_heads;
        const int nk=cfg_.linear_num_key_heads;
        for(int li=0;li<cfg_.num_hidden_layers;++li) if(!cfg_.is_full_attn[li]) {
            float* state=state_.gdn_rec[li].data();
            auto* k=vrb_.gdn_k_hist.at(li).data();
            auto* d=vrb_.gdn_delta.at(li).data();
            auto* f=vrb_.gdn_dec_hist.at(li).data();
            pool_.parallel_for(nh,2,[&](int lo,int hi){
                for(int h=lo;h<hi;++h)commit::replay(state+h*128*128,k+h/(nh/nk)*128,nk*128,
                                                      f+h,nh,d+h*128,nh*128,keep);
            });
        }
    }
    vrb_.gdn_pending=0;
}

void Qwen4Engine::commit_verify(int n_keep, int B) {
    if(n_keep<=0 || n_keep>B)throw std::runtime_error("invalid accepted prefix");
    // Forward wrote position 0. Fold remaining accepted updates into the next
    // verification pass, or materialize them before a regular forward.
    vrb_.gdn_pending=n_keep;
    if (n_keep == B) {
        commit_all_fa_kv_groups(state_.seen_tokens);
        return;
    }

    int start_pos = vrb_.start_pos;
    state_.seen_tokens = start_pos + n_keep;

    // 1. Restore & replay Layer-1 PLE ctx + conv buffer for n_keep steps
    int W = cfg_.hc_count * cfg_.hidden_size;
    int st_len = (cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size;
    std::memcpy(state_.ple_ctx, vrb_.ple_ctx_before, sizeof(vrb_.ple_ctx_before));
    state_.ple_conv = vrb_.ple_conv_before;
    const auto& ple_L = layers_[cfg_.ple_layer_idx];
    for (int t = 0; t < n_keep; ++t) {
        int64_t dummy_ng[32];
        compute_qwen4_ngram_ids_single(vrb_.ple_tokens[t], state_.ple_ctx, ple_L.ple_mult,
                                       ple_L.ple_vsizes, ple_L.ple_offsets,
                                       cfg_.eos_token_id, cfg_.ngram_size, cfg_.heads_per_ngram, dummy_ng);
        float* cbuf = state_.ple_conv.data();
        if (st_len > 1) {
            std::memmove(cbuf, cbuf + W, static_cast<size_t>(st_len - 1) * W * sizeof(float));
        }
        std::memcpy(cbuf + static_cast<size_t>(st_len - 1) * W,
                    vrb_.ple_gv_norm.data() + static_cast<size_t>(t) * W,
                    static_cast<size_t>(W) * sizeof(float));
    }

    // Restore convolution history for a partially accepted draft.
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (cfg_.is_full_attn[li]) continue;
        // Conv1d shift replay
        int qkv_dim = layers_[li].in_proj_qkv.m;
        state_.gdn_conv[li] = vrb_.gdn_conv_before[li];
        float* cbuf = state_.gdn_conv[li].data();
        const float* qkv_h = vrb_.gdn_qkv_hist[li].data();
        for (int t = 0; t < n_keep; ++t) {
            std::memmove(cbuf, cbuf + qkv_dim, static_cast<size_t>(2) * qkv_dim * sizeof(float));
            std::memcpy(cbuf + static_cast<size_t>(2) * qkv_dim,
                        qkv_h + static_cast<size_t>(t) * qkv_dim,
                        static_cast<size_t>(qkv_dim) * sizeof(float));
        }
    }

    // 3. Restore & replay 10 FullAttn QSA raw rings (KV slots 0..start_pos+n_keep-1 are already exact!)
    int idx_d = cfg_.indexer_head_dim;
    int gs = cfg_.indexer_compress_ratio;
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (!cfg_.is_full_attn[li]) continue;
        auto& fc = state_.fa_cache[li];
        fc.qsa_k_raw = vrb_.fa_qsa_raw_before[li];
        const float* ik_h = vrb_.fa_qsa_ik_hist[li].data();
        for (int t = 0; t < n_keep; ++t) {
            int pos = start_pos + t;
            const float* ik = ik_h + static_cast<size_t>(t) * idx_d;
            std::memcpy(fc.qsa_k_raw.data() + static_cast<size_t>(pos % 8) * idx_d,
                        ik, static_cast<size_t>(idx_d) * sizeof(float));
            if ((pos + 1) % gs == 0) {
                int gid = pos / gs;
                int gstart = gid * gs;
                alignas(64) float mean_k[128] = {0};
                for (int k = 0; k < gs; ++k) {
                    const float* rk = fc.qsa_k_raw.data() + static_cast<size_t>((gstart + k) % 8) * idx_d;
                    for (int i = 0; i < idx_d; ++i) mean_k[i] += rk[i];
                }
                float inv_gs = 1.0f / static_cast<float>(gs);
                for (int i = 0; i < idx_d; ++i) mean_k[i] *= inv_gs;
                alignas(64) float cmp_f32[128];
                qwen4_rms_norm_f32(mean_k, layers_[li].idx_k_norm.data(), cmp_f32, idx_d, idx_d, cfg_.rms_norm_eps);
                spec_apply_rope(cmp_f32,
                                cos_table_.data() + static_cast<size_t>(gstart) * static_cast<size_t>(rot_half_),
                                sin_table_.data() + static_cast<size_t>(gstart) * static_cast<size_t>(rot_half_),
                                rot_dim_);
                quantize_q8_blk32_f16(cmp_f32,
                                      fc.qsa_k_cmp_q8.data() + static_cast<size_t>(gid) * idx_d,
                                      fc.qsa_k_cmp_sc.data() + static_cast<size_t>(gid) * (idx_d / 32), idx_d);
            }
        }
    }
    commit_all_fa_kv_groups(state_.seen_tokens);
}

// ============================================================================
// Native MTP Single/Batched Step + O(1) Truncate
// ============================================================================
void Qwen4Engine::mtp_truncate(int pos) {
    if (pos == mtp_.seen_tokens) return;
    auto& fc = mtp_.kv_cache;
    int idx_d = fc.idx_dim;
    int first = std::max(0, pos - 8);
    if (pos < 8) {
        std::memset(fc.qsa_k_raw.data() + static_cast<size_t>(pos) * idx_d, 0,
                    static_cast<size_t>(8 - pos) * idx_d * sizeof(float));
    }
    for (int p = first; p < pos; ++p) {
        std::memcpy(fc.qsa_k_raw.data() + static_cast<size_t>(p % 8) * idx_d,
                    mtp_.qsa_raw_ring.data() + static_cast<size_t>(p & (NativeMtpBundle::kMtpRawRing - 1)) * idx_d,
                    static_cast<size_t>(idx_d) * sizeof(float));
    }
    mtp_.seen_tokens = pos;
}

void Qwen4Engine::mtp_step_batch(const float* tok_embs, const float* h_wide_in, int B,
                                 bool compute_mixed, float* mixed_out, float* h_wide_out) {
    int H = cfg_.hidden_size;
    int C = cfg_.hc_count;
    int W = C * H;
    int start = mtp_.seen_tokens;
    int rope_start = start + 1;  // Native MTP slot 0 pairs with token position 1!

    // 1. Pre-FC RMSNorms + Linear Fusion: wide[t, c] = fc_emb @ en[t] + fc_hid @ hn[t, c]
    std::vector<float> en(static_cast<size_t>(B) * H);
    std::vector<float> hn(static_cast<size_t>(B) * W);
    for (int t = 0; t < B; ++t) {
        qwen4_rms_norm_f32(tok_embs + static_cast<size_t>(t) * H, mtp_.pre_fc_norm_emb.data(),
                           en.data() + static_cast<size_t>(t) * H, H, H, cfg_.rms_norm_eps);
        qwen4_rms_norm_f32(h_wide_in + static_cast<size_t>(t) * W, mtp_.pre_fc_norm_hid.data(),
                           hn.data() + static_cast<size_t>(t) * W, W, H, cfg_.rms_norm_eps);
    }

    std::vector<float> fc_e(static_cast<size_t>(B) * H);
    std::vector<float> wide(static_cast<size_t>(B) * W);
    const auto split_fc = [&](int g,int n){
        int off=std::min(g,n);
        pool_.parallel_for(H-off, 32, [&](int r0,int r1){
            r0+=off; r1+=off;
            if (r1>g) gemm_bf16_rows_batch(mtp_.fc_emb_bf16,en.data(),fc_e.data(),H,nullptr,B,std::max(g,r0),r1,H,false);
            if (r1>n) gemm_bf16_rows_batch(mtp_.fc_hid_bf16,hn.data(),wide.data(),H,nullptr,B*C,std::max(n,r0),r1,H,false);
        });
    };
    bool npu_hid_ok=false;
    if (B==1 && H==2048 && C==4 && lanes.tri && lanes.mtp_start(hn.data())) {
        // Overlap CPU fc_embedding (with 256-entry cache!) while NPU runs exact DFP16 fc_hidden!
        static thread_local std::vector<float> e_in(256*2048), e_out(256*2048);
        static thread_local std::vector<uint8_t> e_val(256, 0);
        uint32_t k4[4]; std::memcpy(k4, en.data(), 16);
        int eslot = int((k4[0]^(k4[1]>>8)^(k4[2]>>16)^k4[3]) & 255);
        if (e_val[eslot] && std::memcmp(e_in.data()+size_t(eslot)*H, en.data(), size_t(H)*4)==0) {
            std::memcpy(fc_e.data(), e_out.data()+size_t(eslot)*H, size_t(H)*4);
        } else {
            pool_.parallel_for(H, 64, [&](int r0, int r1){
                gemm_bf16_rows_batch(mtp_.fc_emb_bf16, en.data(), fc_e.data(), H, nullptr, 1, r0, r1, H, false);
            });
            std::memcpy(e_in.data()+size_t(eslot)*H, en.data(), size_t(H)*4);
            std::memcpy(e_out.data()+size_t(eslot)*H, fc_e.data(), size_t(H)*4);
            e_val[eslot] = 1;
        }
        npu_hid_ok = lanes.mtp_wait(wide.data());
        if (!npu_hid_ok) split_fc(2048, 0);
    } else if (B==1 && H==2048 && C==4 && std::getenv("LAMQ_MTP_PLUGIN")) {
        auto& f=active_fusion(mtp_.fc_emb_bf16);
        f.project(en.data(),hn.data(),fc_e.data(),wide.data(),split_fc);
    } else split_fc(0,0);
    for (int t = 0; t < B; ++t) {
        const float* fe = fc_e.data() + static_cast<size_t>(t) * H;
        for (int c = 0; c < C; ++c) {
            float* dst = wide.data() + (static_cast<size_t>(t) * C + c) * H;
            for (int i = 0; i < H; ++i) dst[i] += fe[i];
        }
    }

    // 2. Single MTP Decoder Layer (FullAttn + 256-Hot-RTR3 MoE)
    const auto& L = mtp_.layer;
    std::vector<float> h_in(static_cast<size_t>(B) * H);
    std::vector<float> inj(static_cast<size_t>(B) * 8);
    std::vector<float> attn_out(static_cast<size_t>(B) * H);
    std::vector<float> moe_out(static_cast<size_t>(B) * H);

    if (!compute_mixed && !h_wide_out) {
        run_gated_residual_batch(L.attn_hc, wide.data(), B, h_in.data(), nullptr);
        run_full_attn_batch(L, mtp_.kv_cache, h_in.data(), B, nullptr,
                            start, rope_start, false, &mtp_.qsa_raw_ring);
        mtp_.seen_tokens = start + B;
        return;
    }
    run_gated_residual_batch(L.attn_hc, wide.data(), B, h_in.data(), inj.data());
    run_full_attn_batch(L, mtp_.kv_cache, h_in.data(), B, attn_out.data(),
                        start, rope_start, false, &mtp_.qsa_raw_ring);
    for (int t = 0; t < B; ++t) {
        hc_combine_inplace_neon(wide.data() + static_cast<size_t>(t) * W,
                                attn_out.data() + static_cast<size_t>(t) * H,
                                inj.data() + static_cast<size_t>(t) * 8, C, H);
    }

    run_gated_residual_batch(L.mlp_hc, wide.data(), B, h_in.data(), inj.data());
    run_moe_batch(L, h_in.data(), B, moe_out.data(), mtp_.luts_i8, mtp_.luts_f32, mtp_.luts_f16, false, false, nullptr);
    for (int t = 0; t < B; ++t) {
        hc_combine_inplace_neon(wide.data() + static_cast<size_t>(t) * W,
                                moe_out.data() + static_cast<size_t>(t) * H,
                                inj.data() + static_cast<size_t>(t) * 8, C, H);
    }

    mtp_.seen_tokens = start + B;
    if (h_wide_out != nullptr) {
        std::memcpy(h_wide_out, wide.data(), wide.size() * sizeof(float));
    }
    if (compute_mixed && mixed_out != nullptr) {
        run_gated_residual_batch(mtp_.final_mixer, wide.data(), B, mixed_out, nullptr);
    }
}

// ============================================================================
// Batched Prefill + MTP Prefill Sync -> Returns First Sampled Token
// ============================================================================
int Qwen4Engine::prefill_and_sample(const std::vector<int>& prompt_ids, int batch_size,
                                    float temperature, int top_k, uint64_t* rng_state,
                                    StepTiming* timing) {
    reply_tokens_.clear();
    protect_rounds_=0;
    protect_moe_=false;
    int L = static_cast<int>(prompt_ids.size());
    int H = cfg_.hidden_size;
    int W = cfg_.hc_count * H;
    int bs = std::min(16, std::max(1, batch_size));

    std::vector<float> prev_h_wide;
    bool have_prev = false;
    if (mtp_.loaded && state_.seen_tokens > 0) {
        prev_h_wide = h_cur_;
        have_prev = true;
    }
    StepTiming acc_t{};

    for (int s = 0; s < L; s += bs) {
        int e = std::min(L, s + bs);
        int cur_b = e - s;
        bool is_last = (e == L);
        StepTiming ct{};
        std::vector<float> chunk_h;
        step_batch(prompt_ids.data() + s, cur_b, is_last, true, false, &ct,
                   mtp_.loaded ? &chunk_h : nullptr, nullptr);
        acc_t.total_ms += ct.total_ms;
        acc_t.embed_ple_ms += ct.embed_ple_ms;
        acc_t.attn_hc_ms += ct.attn_hc_ms;
        acc_t.moe_total_ms += ct.moe_total_ms;
        acc_t.moe_io_wait_ms += ct.moe_io_wait_ms;
        acc_t.head_ms += ct.head_ms;

        if (mtp_.loaded) {
            // Pair token i with target hidden state i-1
            int n_pair = have_prev ? cur_b : (cur_b - 1);
            if (n_pair > 0) {
                std::vector<float> embs(static_cast<size_t>(n_pair) * H);
                std::vector<float> paired_h(static_cast<size_t>(n_pair) * W);
                int tok_start = have_prev ? s : (s + 1);
                for (int k = 0; k < n_pair; ++k) {
                    embed_->lookup_token(prompt_ids[tok_start + k], embs.data() + static_cast<size_t>(k) * H);
                    if (have_prev && k == 0) {
                        std::memcpy(paired_h.data(), prev_h_wide.data(), static_cast<size_t>(W) * sizeof(float));
                    } else {
                        int hi = have_prev ? (k - 1) : k;
                        std::memcpy(paired_h.data() + static_cast<size_t>(k) * W,
                                    chunk_h.data() + static_cast<size_t>(hi) * W,
                                    static_cast<size_t>(W) * sizeof(float));
                    }
                }
                mtp_step_batch(embs.data(), paired_h.data(), n_pair, false, nullptr, nullptr);
                commit_layer_kv_groups(mtp_.kv_cache, mtp_.seen_tokens);
            }
            prev_h_wide.assign(chunk_h.data() + static_cast<size_t>(cur_b - 1) * W,
                               chunk_h.data() + static_cast<size_t>(cur_b) * W);
            have_prev = true;
        }
    }

    if (mtp_.loaded && have_prev) {
        h_cur_ = prev_h_wide;
    }
    if (timing) *timing = acc_t;
    return sample_next(temperature, top_k, rng_state);
}

int Qwen4Engine::step_and_sync_mtp(int token_id, float temperature, int top_k,
                                   uint64_t* rng_state, StepTiming* timing) {
    bool had_prev = (state_.seen_tokens > 0);
    std::vector<float> h_out;
    step_batch(&token_id, 1, true, true, false, timing, mtp_.loaded ? &h_out : nullptr, nullptr);
    if (mtp_.loaded) {
        if (had_prev) {
            alignas(64) float emb[2048];
            embed_->lookup_token(token_id, emb);
            mtp_step_batch(emb, h_cur_.data(), 1, false, nullptr, nullptr);
            commit_layer_kv_groups(mtp_.kv_cache, mtp_.seen_tokens);
        }
        h_cur_.swap(h_out);
    }
    return sample_next(temperature, top_k, rng_state);
}

// ============================================================================
// One Lossless Speculative Decode Round (Native MTP Draft + Batched Target Verify)
// ============================================================================
std::vector<int> Qwen4Engine::speculative_round(int next_id, int draft_steps, int mtp_max_bucket,
                                                int remaining_tokens, SpecRoundStats* stats,const std::vector<int>* prefix) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    SpecRoundStats st{};
    int H = cfg_.hidden_size;
    int W = cfg_.hc_count * H;
    int V = cfg_.vocab_size;

    // 1. Use the native MTP bundle and exact-match history for proposals.
    draft_steps = std::min({draft_steps, std::max(1, remaining_tokens - 1), 15});
    const bool relaxed_mode=draft_slack_>0;
    if(relaxed_mode && reply_tokens_.empty())reply_tokens_.push_back(next_id);
    protect_moe_=relaxed_mode && protect_rounds_>0;
    const float slack = protect_moe_ ? 0.f : draft_slack_;
    if(protect_moe_) { --protect_rounds_; draft_steps=std::min(draft_steps,2); }
    // Only shorten a draft. Verification still scores every target token.
    static const float min_fast=env_float("LAMQ_FAST_MIN",0.30f);
    if (remaining_tokens < 1 || draft_steps < 1) throw std::invalid_argument("empty speculative round");
    auto td0 = clk::now();
    int d_base = mtp_.seen_tokens;
    // Native proposals use at most one eight-row panel. A long exact prefix
    // match can span two panels. Never exceed the available KV/output budget.
    static const bool elastic=env_float("LAMQ_ELASTIC",0)>0;
    const bool extend=elastic && !protect_moe_ && draft_steps==5;
    static const int history_limit=std::clamp(int(env_float("LAMQ_HISTORY",7)),5,15);
    const int capacity=draft_steps==5 && (extend || !relaxed_mode || history_limit>7)
        ? std::min(history_limit,remaining_tokens-1) : draft_steps;
    std::vector<int> draft_ids(capacity);
    std::vector<float> draft_embs(static_cast<size_t>(capacity) * H);
    std::vector<float> h_d = h_cur_;
    std::vector<float> h_d_next(W);
    alignas(64) float mixed[2048];

    int t_d = next_id;
    float margins[15]{};
    int native_drafts=0;
    static const float strict_min=env_float("LAMQ_DRAFT_MIN",1.6f);
    static const float strict_extra=env_float("LAMQ_STRICT_EXTRA",2.65f);
    static const int lookup=std::clamp(int(env_float("LAMQ_LOOKUP",history_limit)),0,15);
    // Long, unambiguous continuations need no native draft head at all.
    // A lookup can only propose. No token is emitted without target scoring.
    // Stay inside the prefix of this request and do not cross control tokens.
    bool from_history=false;
    if(lookup>=3 && draft_steps>=3 && prefix && prefix->size()>=12 && !protect_moe_){
        const auto& seq=*prefix;
        const int n=int(seq.size());
        int best=0,pos=-1;
        int agree=capacity;
        for(int i=n-4;i>=std::max(5,n-4096);--i){
            if(seq[i]!=next_id || seq[i-1]!=seq[n-1] || seq[i-2]!=seq[n-2])continue;
            int len=3;
            while(len<std::min(24,i+1) && seq[i-len]<cfg_.eos_token_id &&
                  seq[i-len]==seq[n-len])++len;
            if(len<6)continue;
            if(len>best){best=len;pos=i+1;agree=capacity;}
            else if(len==best){
                int a=0;
                while(a<agree && pos+a<n && i+1+a<n && seq[i+1+a]==seq[pos+a])++a;
                agree=std::min(agree,a);
            }
        }
        if(pos>=0 && agree>=3){
            int count=0;
            const int span=best>=11 ? history_limit : best>=8 ? 7 : 4;
            int limit=std::min({capacity,agree,lookup,n-pos,span});
            while(count<limit && seq[pos+count]<cfg_.eos_token_id){
                draft_ids[count]=seq[pos+count];
                ++count;
            }
            if(count>=3){
                draft_steps=count;
                from_history=true;
                // Synchronize the guaranteed input token exactly once.
                embed_->lookup_token(next_id,draft_embs.data());
                mtp_step_batch(draft_embs.data(),h_d.data(),1,false,nullptr,nullptr);
            }
        }
    }
    if(!from_history)select_draft_blocks(mtp_max_bucket);
    for (int s = 0; !from_history && s < draft_steps; ++s) {
        float* emb_s = draft_embs.data() + static_cast<size_t>(s) * H;
        embed_->lookup_token(t_d, emb_s);
        mtp_step_batch(emb_s, h_d.data(), 1, true, mixed, h_d_next.data());
        h_d.swap(h_d_next);
        t_d = run_lm_head_argmax(mixed, mtp_max_bucket, &margins[s]);
        draft_ids[s] = t_d;
        native_drafts=s+1;
        if (cfg_.is_stop_token(t_d)) {
            draft_steps=s+1;
            break;
        }
        // Search a virtual suffix containing prior input and *all* native
        // proposals. Require at least two previously seen following tokens.
        // Copied rows are never eligible for approximate acceptance.
        if(lookup && s+3<=capacity && prefix && prefix->size()>=9){
            const auto& seq=*prefix;
            const int n=int(seq.size());
            auto at=[&](int j){return j<n?seq[j]:j==n?next_id:draft_ids[j-n-1];};
            int best=0,pos=-1;
            bool ambiguous=false;
            for(int i=n-3;i>=std::max(3,n-4096);--i) {
                if(seq[i]!=t_d || seq[i-1]!=at(n+s))continue;
                int len=2;
                while(len<std::min(i+1,24) && seq[i-len]==at(n+s+1-len) &&
                      seq[i-len]<cfg_.eos_token_id)++len;
                if(len<(s==0?4:6))continue;
                if(len>best){best=len;pos=i+1;ambiguous=false;}
                else if(len==best && (seq[i+1]!=seq[pos]||seq[i+2]!=seq[pos+1]))ambiguous=true;
            }
            if(pos>=0 && !ambiguous && (s==0 || margins[s]>=1.6f)) {
                int begin=s+1;
                int stop=std::min({capacity,lookup,begin+n-pos,best>=11?history_limit:best>=7?7:begin+3});
                int k=begin;
                for(;k<stop && seq[pos+k-begin]<cfg_.eos_token_id;++k)draft_ids[k]=seq[pos+k-begin];
                if(k>=begin+2){draft_steps=k;break;}
            }
        }
        // Forecast the useful depth from the actual margin sequence.
        // A clear suffix can justify the extra two rows, even if its first
        // token was ambiguous. Uncertain continuations stay short.
        const bool turbo_el = (slack >= 3.5f);
        const bool pass_s3 = turbo_el ? (margins[0]>=2.0f && margins[1]>=1.4f && margins[2]>=1.4f)
                                      : (margins[0]>=4.f && margins[1]>=3.f && margins[2]>=3.f);
        if(extend && s>=3 && (!relaxed_mode || pass_s3)){
            float recent=std::min(margins[s],margins[s-1]);
            float sum=margins[s-2]+margins[s-1]+margins[s];
            bool confident=turbo_el ? (recent>=1.1f && sum>=5.5f)
                         : slack>0  ? (recent>=1.6f && sum>=7.f)
                                    : (recent>=2.65f && sum>=11.f);
            if(!confident){draft_steps=s+1;break;}
            if(s==4 && (turbo_el ? (recent>=2.0f && sum>=8.5f) : (recent>=3.5f && sum>=13.f)))
                draft_steps=std::min(7,capacity);
            if(s==6 && turbo_el && recent>=3.0f && sum>=11.5f)
                draft_steps=std::min(8,capacity);
            continue;
        }
        const float floor=turbo_el ? (s==0 ? 0.45f : s>=3 ? 1.15f : 0.35f) :
                          slack>0.f ? min_fast+(s>=3 ? 0.85f : 0.f)
                                    : (s==0 ? strict_min : strict_extra);
        if(margins[s]<floor || (s>=2 && slack<=0 && margins[0]<2.5f) ||
           (s==3 && !pass_s3)){
            draft_steps=s+1;
            break;
        }
    }
    // A very uncertain first proposal can cost more than its chance of
    // saving a round. Score the guaranteed position alone in that case.
    static const float single_margin=env_float("LAMQ_SINGLE_MARGIN",0.85f);
    if(!relaxed_mode && draft_steps==1 && margins[0]<single_margin &&
       !cfg_.is_stop_token(t_d)) draft_steps=0;
    st.n_drafted = draft_steps;
    st.draft_ms = ms(td0, clk::now());

    // 2. Single Batched Target Verify for [next_id, draft_0, ..., draft_{k_d-1}]
    auto tv0 = clk::now();
    // A predicted stop is either rejected or ends the reply. Its successor
    // cannot be consumed. No target row or KV slot is needed for that suffix.
    const bool terminal=draft_steps>0 && cfg_.is_stop_token(draft_ids[draft_steps-1]);
    int B = draft_steps + 1 - int(terminal);
    std::vector<int> verify_ids(B);
    verify_ids[0] = next_id;
    for (int s = 1; s < B; ++s) verify_ids[s] = draft_ids[s-1];

    std::vector<float> v_h_wide;
    std::vector<float> v_logits;
    step_batch(verify_ids.data(), B, true, false, true, &st.verify_timing, &v_h_wide, &v_logits);
    st.verify_ms = ms(tv0, clk::now());
    protect_moe_=false;

    // 3. Strict greedy by default. Optional relaxed acceptance in fast mode.
    auto tr0 = clk::now();
    std::vector<int> accepted;
    accepted.reserve(B);
    int n_match = 0;
    bool hit_eos = false;
    int n_relaxed = 0;
    static const int rank_limit=std::clamp(int(env_float("LAMQ_RANK",6)),1,64);
    // Digit tokens carry values and dates. Do not replace a target digit
    // with a different draft, or accept a digit absent from the target.
    auto digit=[](int t){return t>=15 && t<=24;};
    // Guard only approximate answers, only within the current completion.
    // A repeating suffix first switches to full verification. If a long
    // cycle would complete again, use the best non-looping target token.
    auto cycle=[&](int token,bool emerging){
        if(!relaxed_mode || cfg_.is_stop_token(token))return false;
        const int n=int(reply_tokens_.size()+accepted.size());
        auto at=[&](int i){
            if(i==n)return token;
            return i<int(reply_tokens_.size()) ? reply_tokens_[i] : accepted[i-reply_tokens_.size()];
        };
        for(int p=1;p<=std::min(40,(n+1)/2);++p) {
            int needed=emerging ? std::max(3,std::min(p,6)) : std::max(6,p+std::min(4,p));
            if(n+1<p+needed || at(n-p)!=token)continue;
            int i=1;
            for(;i<needed && at(n-i)==at(n-i-p);++i){}
            if(i==needed)return true;
        }
        return false;
    };
    auto guarded_argmax=[&](const float* row){
        int t=argmax_f32(row,V);
        if(!cycle(t,true))return t;
        // A repeated short phrase gets one full round. Prolong protection
        // only when the continuation would actually close a long cycle.
        protect_rounds_=std::max(protect_rounds_,1);
        if(!cycle(t,false))return t;
        protect_rounds_=6;
        float best=-1e30f;int id=t;
        for(int i=0;i<V;++i) {
            if(row[i]>best && (i<cfg_.eos_token_id || cfg_.is_stop_token(i)) && !cycle(i,false)){
                best=row[i];id=i;
            }
        }
        return id;
    };
    float spent=0.f;
    for (int j = 0; j < draft_steps; ++j) {
        const float* row = v_logits.data() + static_cast<size_t>(j) * V;
        int tgt = guarded_argmax(row);
        if (slack > 0 && j<native_drafts && !protect_rounds_ && tgt != draft_ids[j] && !cfg_.is_stop_token(tgt) &&
            !cfg_.is_stop_token(draft_ids[j]) && tgt < cfg_.eos_token_id &&
            draft_ids[j] < cfg_.eos_token_id && !digit(tgt) && !digit(draft_ids[j]) && row[tgt] - row[draft_ids[j]] <= slack &&
            !cycle(draft_ids[j],true)) {
            float value=row[draft_ids[j]];
            float cost=row[tgt]-value;
            int rank=1;
            for(int i=0;i<V && rank<=rank_limit;++i)rank+=row[i]>value;
            // If the target places most of the mass on one token, keep
            // it. More flexible acceptance is for ambiguous continuations.
            // This check only runs for proposals outside the tight range.
            bool uncertain=true;
            if(rank<=rank_limit && (rank>3 || cost>1.8f)) {
                const float first=row[tgt];
                float z=0.f;
                for(int i=0;i<V && z<2.f;++i) if(row[i]>first-8.f)z+=std::exp(row[i]-first);
                uncertain=z>=((slack>=3.5f && rank<=4 && margins[j]>=1.5f) ? 1.35f : 1.65f);
                // Give factual spans from this conversation extra weight.
                if(prefix && tgt>=128 && prefix->size()>=3) {
                    const int n=int(prefix->size());
                    const int prev=j ? draft_ids[j-1] : next_id;
                    for(int i=n-1;i>std::max(0,n-2048);--i)
                        if((*prefix)[i]==tgt && (*prefix)[i-1]==prev){uncertain=false;break;}
                }
            }
            if(uncertain && rank<=rank_limit && spent+cost<=std::min(slack>=3.5f ? 4.5f : 4.f,slack*1.6f)) {
                spent+=cost;
                ++n_relaxed;
                tgt=draft_ids[j];
            }
        }
        accepted.push_back(tgt);
        if (cfg_.is_stop_token(tgt)) {
            hit_eos = true;
            break;
        }
        if (tgt == draft_ids[j]) {
            ++n_match;
        } else {
            break;
        }
    }
    if (!hit_eos && !terminal && n_match == draft_steps && static_cast<int>(accepted.size()) < remaining_tokens) {
        int bonus = guarded_argmax(v_logits.data() + static_cast<size_t>(draft_steps) * V);
        accepted.push_back(bonus);
    }
    if (static_cast<int>(accepted.size()) > remaining_tokens) {
        accepted.resize(remaining_tokens);
    }

    // Exact prefix-caching invariant: accepted.size() == n_keep tokens of verify_ids committed,
    // leaving accepted.back() as the single unfed pending token!
    int n_keep = static_cast<int>(accepted.size());
    commit_verify(n_keep, B);
    if(relaxed_mode) reply_tokens_.insert(reply_tokens_.end(),accepted.begin(),accepted.end());
    if (from_history || !draft_blocks_.empty() || slack>0) std::copy_n(v_logits.data()+size_t(n_keep-1)*V, V, logits_.data());

    // Update target wide hidden state to the last accepted position
    std::memcpy(h_cur_.data(), v_h_wide.data() + static_cast<size_t>(n_keep - 1) * W,
                static_cast<size_t>(W) * sizeof(float));

    // 4. Sync Native MTP KV cache with true target wide hidden states
    mtp_truncate(d_base + 1);
    if (n_keep > 1) {
        int n_sync = n_keep - 1;
        std::vector<float> acc_embs(static_cast<size_t>(n_sync) * H);
        for (int i = 0; i < n_sync; ++i) {
            int vi = i + 1;
            if (vi < native_drafts) {
                std::memcpy(acc_embs.data() + static_cast<size_t>(i) * H,
                            draft_embs.data() + static_cast<size_t>(vi) * H,
                            static_cast<size_t>(H) * sizeof(float));
            } else {
                embed_->lookup_token(verify_ids[vi], acc_embs.data() + static_cast<size_t>(i) * H);
            }
        }
        mtp_step_batch(acc_embs.data(), v_h_wide.data(), n_sync, false, nullptr, nullptr);
    }
    commit_layer_kv_groups(mtp_.kv_cache, mtp_.seen_tokens);
    st.n_matched = n_match;
    st.n_relaxed = n_relaxed;
    st.n_emitted = static_cast<int>(accepted.size());
    st.rollback_sync_ms = ms(tr0, clk::now());
    if (std::getenv("LAMQ_MEASURE_ROUNDS")) {
        std::fprintf(stderr, "MATCH %d %d %.3f %.3f %.3f %.3f %.3f %llu", draft_steps, n_match,
            st.draft_ms, st.verify_ms, st.rollback_sync_ms, st.verify_timing.moe_total_ms,
            st.verify_timing.moe_io_wait_ms, (unsigned long long)st.verify_timing.cold_bytes_read);
        for (int i=0;i<draft_steps;++i) std::fprintf(stderr," %.3f",margins[i]);
        std::fprintf(stderr," history=%d",int(from_history));
        std::fprintf(stderr," pre=%llu/%llu",(unsigned long long)cold_store_->predicted_hits,
                     (unsigned long long)cold_store_->predicted);
        std::fprintf(stderr, " relaxed=%d head=%.1f dense=%.1f\n", n_relaxed, st.verify_timing.head_ms, st.verify_timing.attn_hc_ms);
    }

    if(lanes.tri && std::getenv("LAMQ_MEASURE_ROUNDS"))
        std::fprintf(stderr,"TRI rows=%d draft=%d hot=%d hot_cpu=%d draft_cpu=%d ahead=%d\n",
           lanes.full_rows,lanes.mtp_runs,lanes.hot_runs,lanes.hot_back,lanes.mtp_back,lanes.advances);
    if(dispatch::enabled())dispatch::controller.totals.trace();
    if (stats) *stats = st;
    return accepted;
}

void Qwen4Engine::dump_profile(int rounds) const {
    if (!prof_.on || rounds <= 0) return;
    double inv = 1.0 / static_cast<double>(rounds);
    std::fprintf(stderr, "\n=== DETAILED SUB-STAGE PROFILE (avg ms/round over %d rounds) ===\n", rounds);
    std::fprintf(stderr, "  [Dense] HC(80x lm8+combine): %6.1f ms | GDN proj(lm6/8): %6.1f ms | GDN conv/norm: %5.1f ms | GDN rec(30L): %5.1f ms\n",
                 prof_.dense_hc_ms * inv, prof_.dense_gdn_proj_ms * inv,
                 prof_.dense_gdn_conv_ms * inv, prof_.dense_gdn_rec_ms * inv);
    std::fprintf(stderr, "  [Dense] FullAttn proj(10L):  %6.1f ms | QSA Index: %5.1f ms | SDPA: %5.1f ms | KV-IO: %5.1f ms\n",
                 prof_.dense_fa_proj_ms * inv, prof_.dense_fa_qsa_ms * inv,
                 prof_.dense_fa_sdpa_ms * inv, prof_.dense_fa_kv_io_ms * inv);
    if (kv_store_) {
        std::fprintf(stderr, "  [KV]    Pool: %d/%d pages (%.1f MiB, swap=%s) | hits=%llu misses=%llu written=%llu (read=%.1fMB, wr=%.1fMB, wait=%.1fms)\n",
                     kv_store_->used_slots(), kv_store_->num_slots(),
                     static_cast<double>(kv_store_->ram_pool_bytes()) / (1024.0 * 1024.0),
                     kv_store_->has_swap() ? "Optane" : "RAM-only",
                     static_cast<unsigned long long>(kv_store_->page_hits),
                     static_cast<unsigned long long>(kv_store_->page_misses),
                     static_cast<unsigned long long>(kv_store_->pages_written),
                     static_cast<double>(kv_store_->bytes_read) / 1e6,
                     static_cast<double>(kv_store_->bytes_written) / 1e6,
                     kv_store_->io_wait_ms);
    }
    std::fprintf(stderr, "  [MoE]   Router: %5.1f ms | SubmitIO: %5.1f ms | Shared(lm8): %5.1f ms | RHT/SiLU: %5.1f ms\n",
                 prof_.moe_router_ms * inv, prof_.moe_submit_ms * inv, prof_.moe_shared_ms * inv, prof_.moe_rht_ms * inv);
    double avg_batch_exp = prof_.moe_fused_batches ? (static_cast<double>(prof_.moe_fused_experts) / prof_.moe_fused_batches) : 0.0;
    std::fprintf(stderr, "  [MoE]   Fused(gu=%5.1f ms, dn=%5.1f ms, %llu batches/rnd, avg %.2f exp/batch) | calls[r2=%llu r3=%llu r4=%llu]\n",
                 prof_.moe_fused_gu_ms * inv, prof_.moe_fused_dn_ms * inv,
                 static_cast<unsigned long long>(prof_.moe_fused_batches / rounds), avg_batch_exp,
                 static_cast<unsigned long long>(prof_.moe_rtr2_calls / rounds),
                 static_cast<unsigned long long>(prof_.moe_rtr3_calls / rounds),
                 static_cast<unsigned long long>(prof_.moe_rtr4_calls / rounds));
    uint64_t tot_m = prof_.moe_m1_calls + prof_.moe_m2plus_calls;
    std::fprintf(stderr, "  [MoE]   Expert batching: m_tok==1: %llu (%.1f%%) | m_tok>=2: %llu (%.1f%%)\n",
                 static_cast<unsigned long long>(prof_.moe_m1_calls / rounds),
                 tot_m ? 100.0 * prof_.moe_m1_calls / tot_m : 0.0,
                 static_cast<unsigned long long>(prof_.moe_m2plus_calls / rounds),
                 tot_m ? 100.0 * prof_.moe_m2plus_calls / tot_m : 0.0);
    if (prof_.router_rank_cnt > 0) {
        double inv_rc = 1.0 / static_cast<double>(prof_.router_rank_cnt);
        std::fprintf(stderr, "  [MoE]   Mean top-8 router prob: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                     prof_.router_rank_prob_sum[0] * inv_rc, prof_.router_rank_prob_sum[1] * inv_rc,
                     prof_.router_rank_prob_sum[2] * inv_rc, prof_.router_rank_prob_sum[3] * inv_rc,
                     prof_.router_rank_prob_sum[4] * inv_rc, prof_.router_rank_prob_sum[5] * inv_rc,
                     prof_.router_rank_prob_sum[6] * inv_rc, prof_.router_rank_prob_sum[7] * inv_rc);
    }
    pool_.dump_profile();
    if (flow_profile.waves) {
        auto& x=flow_profile;
        fprintf(stderr,"[stream] per round %.2f ms (master blocked %.2f ms), %.1f dispatches, %.1f experts, %.1f DMA and %.1f blocking polls\n",x.time_ms*inv,x.idle_ms*inv,x.waves*inv,x.expert*inv,x.pending*inv,x.late*inv);
        flow_profile={};
    }
}

}  // namespace lamq
