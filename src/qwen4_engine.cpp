#include "qwen4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace lamq {

static std::vector<float> load_tv_f32(const TensorView& tv) {
    int64_t n = tv.numel();
    std::vector<float> out(n);
    if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.data, static_cast<size_t>(n) * 4);
    } else if (tv.dtype == "BF16") {
        convert_bf16_to_f32(tv.ptr<uint16_t>(), out.data(), static_cast<int>(n));
    } else if (tv.dtype == "F16") {
        convert_f16_to_f32(tv.ptr<uint16_t>(), out.data(), static_cast<int>(n));
    } else {
        throw std::runtime_error("Unsupported float dtype: " + tv.dtype);
    }
    return out;
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

static const char* fmt_id_to_name(int fid) {
    switch (fid) {
        case 0: return "rtr1"; case 1: return "rtr2"; case 2: return "rtr3"; case 3: return "rtr4";
        case 4: return "lm4";  case 5: return "lm5";  case 6: return "lm6";  case 7: return "lm8";
        case 8: return "nvfp4r"; case 9: return "fp16"; case 10: return "mean";
        case 11: return "rtr1p5"; case 12: return "rtr2p25"; case 13: return "rtr2p5";
        case 14: return "rtr2p75"; case 15: return "rtr3p5"; case 16: return "rtr5";
        default: throw std::runtime_error("Unknown fmt_id");
    }
}

// ============================================================================
// Construction & Model Loading
// ============================================================================
Qwen4Engine::Qwen4Engine(const std::string& model_dir,
                         const std::string& router_mode,
                         int num_threads,
                         size_t cold_cache_mb,
                         size_t ple_ram_mb,
                         bool fast_f16,
                         bool use_sdot,
                         int max_seq,
                         size_t kv_cache_mb,
                         const std::string& kv_swap_path,
                         size_t kv_pool_pages)
    : fast_f16_(fast_f16),
      use_sdot_(use_sdot),
      active_router_mode_(router_mode),
      pool_(num_threads) {

    // 1. Parse config.json
    std::ifstream cf(model_dir + "/config.json");
    if (!cf.is_open()) throw std::runtime_error("Cannot open config.json");
    auto cj = nlohmann::json::parse(cf);
    const auto& tc = cj.contains("text_config") ? cj["text_config"] : cj;

    cfg_.vocab_size = tc.value("vocab_size", 248320);
    cfg_.hidden_size = tc.value("hidden_size", 2048);
    cfg_.num_hidden_layers = tc.value("num_hidden_layers", 40);
    cfg_.num_attention_heads = tc.value("num_attention_heads", 16);
    cfg_.num_key_value_heads = tc.value("num_key_value_heads", 2);
    cfg_.head_dim = tc.value("head_dim", 256);
    cfg_.hc_count = tc.value("hc_count", 4);
    cfg_.hc_lowrank = tc.value("hc_lowrank", 256);
    cfg_.linear_conv_kernel_dim = tc.value("linear_conv_kernel_dim", 4);
    cfg_.linear_key_head_dim = tc.value("linear_key_head_dim", 128);
    cfg_.linear_value_head_dim = tc.value("linear_value_head_dim", 128);
    cfg_.linear_num_key_heads = tc.value("linear_num_key_heads", 16);
    cfg_.linear_num_value_heads = tc.value("linear_num_value_heads", 32);
    cfg_.gate_sigmoid = (tc.value("output_gate_type", std::string("sigmoid")) == "sigmoid");
    cfg_.num_experts = tc.value("num_experts", 256);
    cfg_.num_experts_per_tok = tc.value("num_experts_per_tok", 8);
    cfg_.moe_intermediate_size = tc.value("moe_intermediate_size", 512);
    cfg_.shared_expert_intermediate_size = tc.value("shared_expert_intermediate_size", 512);
    cfg_.norm_topk_prob = tc.value("norm_topk_prob", true);
    cfg_.rms_norm_eps = tc.value("rms_norm_eps", 1e-6f);
    if (tc.contains("rope_parameters")) {
        cfg_.partial_rotary_factor = tc["rope_parameters"].value("partial_rotary_factor", 0.25f);
        cfg_.rope_theta = tc["rope_parameters"].value("rope_theta", 10000000.0f);
    } else {
        cfg_.partial_rotary_factor = tc.value("partial_rotary_factor", 0.25f);
        cfg_.rope_theta = tc.value("rope_theta", 10000000.0f);
    }
    cfg_.indexer_budget = tc.value("indexer_budget", 2048);
    cfg_.indexer_compress_ratio = tc.value("indexer_compress_ratio", 4);
    cfg_.indexer_head_dim = tc.value("indexer_head_dim", 128);
    cfg_.indexer_kv_heads = tc.value("indexer_kv_heads", 1);
    cfg_.indexer_n_heads = tc.value("indexer_n_heads", 4);
    cfg_.ple_embed_dim = tc.value("ple_embed_dim", 2048);
    cfg_.ple_conv_kernel_size = tc.value("ple_conv_kernel_size", 4);
    cfg_.ngram_size = tc.value("ngram_size", 3);
    cfg_.heads_per_ngram = tc.value("heads_per_ngram", 8);
    if (tc.contains("eos_token_id")) {
        if (tc["eos_token_id"].is_array()) cfg_.eos_token_id = tc["eos_token_id"][0].get<int64_t>();
        else cfg_.eos_token_id = tc["eos_token_id"].get<int64_t>();
    }
    // Load chat generation stop tokens (e.g. <|im_end|>=248046, <|endoftext|>=248044)
    // without altering cfg_.eos_token_id which PLE n-gram hashing depends on!
    cfg_.stop_token_ids.clear();
    {
        std::ifstream gf(model_dir + "/generation_config.json");
        if (gf.is_open()) {
            try {
                auto gj = nlohmann::json::parse(gf);
                if (gj.contains("eos_token_id")) {
                    if (gj["eos_token_id"].is_array()) {
                        for (const auto& v : gj["eos_token_id"]) cfg_.stop_token_ids.push_back(v.get<int>());
                    } else {
                        cfg_.stop_token_ids.push_back(gj["eos_token_id"].get<int>());
                    }
                }
            } catch (...) {}
        }
    }
    if (cfg_.stop_token_ids.empty()) {
        cfg_.stop_token_ids = {248046, static_cast<int>(cfg_.eos_token_id)};
    } else if (!cfg_.is_stop_token(static_cast<int>(cfg_.eos_token_id))) {
        cfg_.stop_token_ids.push_back(static_cast<int>(cfg_.eos_token_id));
    }
    if (tc.contains("ple_layer_ids") && !tc["ple_layer_ids"].empty()) {
        cfg_.ple_layer_idx = tc["ple_layer_ids"][0].get<int>() - 1;
    }

    cfg_.is_full_attn.assign(cfg_.num_hidden_layers, false);
    if (tc.contains("layer_types")) {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            cfg_.is_full_attn[i] = (tc["layer_types"][i].get<std::string>() == "full_attention");
        }
    } else {
        int interval = tc.value("full_attention_interval", 4);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            cfg_.is_full_attn[i] = ((i + 1) % interval == 0);
        }
    }

    // 2. Load shared LUTs & steering
    load_luts(model_dir);
    steering_st_.open(model_dir + "/steering.safetensors", true);

    // 3. Open O_DIRECT streaming embedding, PLE, and Optane cold expert store
    embed_ = std::make_unique<DirectEmbedding>(model_dir);
    ple_ = std::make_unique<DirectPLEReader>(model_dir, luts_f32_, ple_ram_mb * 1024ULL * 1024ULL);
    cold_store_ = std::make_unique<DirectColdStore>(model_dir, cfg_.num_hidden_layers,
                                                    cold_cache_mb * 1024ULL * 1024ULL, 48);

    // 4. Load LM Head & all 40 layers (zero-copy mmap!)
    load_head(model_dir);
    load_layers(model_dir);

    // 5. Final mixer
    final_mixer_.hc_count = cfg_.hc_count;
    final_mixer_.hidden_size = cfg_.hidden_size;
    final_mixer_.use_combine = false;
    final_mixer_.is_dense_bf16 = true;
    final_mixer_.hc_norm_f32 = load_tv_f32(steering_st_.get("model.language_model.hyper_connection_mixer.hc_norm.weight"));
    final_mixer_.dense_down_bf16 = steering_st_.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").ptr<uint16_t>();
    final_mixer_.dense_up_bf16   = steering_st_.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").ptr<uint16_t>();

    // 6. RoPE & Tiered 4KB Paged KV Store & State & Scratch allocation
    rot_dim_ = static_cast<int>(cfg_.head_dim * cfg_.partial_rotary_factor);
    rot_half_ = rot_dim_ / 2;
    init_rope(max_seq + 32);

    int n_fa_slots = 0;
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (cfg_.is_full_attn[li]) {
            fa_layer_to_kv_slot_[li] = n_fa_slots++;
        }
    }
    int gs = cfg_.indexer_compress_ratio;
    int cap = ((max_seq + gs - 1) / gs) * gs;
    // +1 extra slot reserved for Native MTP FullAttn layer!
    size_t kv_ram_bytes = (kv_pool_pages > 0)
                          ? (kv_pool_pages * DirectKvStore::kPageBytes)
                          : (kv_cache_mb * 1024ULL * 1024ULL);
    kv_store_ = std::make_unique<DirectKvStore>(
        kv_swap_path, n_fa_slots + 1, cap / gs, kv_ram_bytes);

    state_.max_seq = max_seq;
    reset_state();

    logits_.resize(cfg_.vocab_size);
    int wide_h = cfg_.hc_count * cfg_.hidden_size;
    scr_h_.resize(wide_h);
    scr_hnorm_.resize(wide_h);
    scr_rht_.resize(wide_h);
    scr_xrev_.resize(wide_h);
    scr_f16_.resize(wide_h);
    scr_xrev_f16_.resize(wide_h);
    scr_qkv_.resize(wide_h);
    scr_z_.resize(cfg_.linear_num_value_heads * cfg_.linear_value_head_dim);
    scr_attn_out_.resize(cfg_.hidden_size);
    scr_moe_out_.resize(cfg_.hidden_size);
    scr_sh_g_.resize(cfg_.shared_expert_intermediate_size);
    scr_sh_u_.resize(cfg_.shared_expert_intermediate_size);
    scr_sh_mid_.resize(cfg_.shared_expert_intermediate_size);
    scr_gu_.resize(2 * cfg_.moe_intermediate_size);
    scr_mid_.resize(cfg_.moe_intermediate_size);
    scr_dn_rht_.resize(cfg_.moe_intermediate_size);
    scr_dn_rev_.resize(cfg_.moe_intermediate_size);
    scr_dn_rev_f16_.resize(cfg_.moe_intermediate_size);
    scr_q8_.resize(wide_h);
    scr_q8_sc_.resize(wide_h / 64 + 1);
    scr_xrev_q8_.resize(wide_h);
    scr_xrev_sc_.resize(wide_h / 64 + 1);
    scr_dn_rev_q8_.resize(cfg_.moe_intermediate_size);
    scr_dn_rev_sc_.resize(cfg_.moe_intermediate_size / 64 + 1);
}

void Qwen4Engine::load_luts(const std::string& model_dir) {
    luts_st_.open(model_dir + "/luts.safetensors", true);
    for (const auto& kv : luts_st_.all()) {
        auto f32 = load_tv_f32(kv.second);
        std::vector<uint16_t> f16(f32.size());
        convert_f32_to_f16(f32.data(), f16.data(), static_cast<int>(f32.size()));
        auto qi8 = quantize_lut_i8(f32.data(), static_cast<int>(f32.size()));
        luts_f32_.emplace(kv.first, std::move(f32));
        luts_f16_.emplace(kv.first, std::move(f16));
        luts_i8_.emplace(kv.first, std::move(qi8));
    }
}

static std::string panel_dir(const std::string& model_dir) {
    const char* d=std::getenv("LAMQ_PANEL_DIR");
    return d ? d : model_dir + "/.lamq-panel-v1";
}

void Qwen4Engine::load_head(const std::string& model_dir) {
    std::ifstream hf(model_dir + "/head_meta.json");
    if (!hf.is_open()) throw std::runtime_error("Cannot open head_meta.json");
    auto meta = nlohmann::json::parse(hf);
    const auto d=panel_dir(model_dir);
    const bool use_panel = use_sdot_ && !d.empty() &&
        head_panel_.open(d+"/head.panel",model_dir+"/head_packed.safetensors",nullptr);
    head_st_.open(model_dir + "/head_packed.safetensors", !use_panel);
    for (const auto& bm : meta.at("buckets")) {
        int kb = bm.at("bucket").get<int>();
        std::string fmt_s = bm.at("fmt").get<std::string>();
        HeadBucket hb;
        hb.fmt = parse_fmt(fmt_s.c_str());
        hb.m = bm.at("rows").get<int>();
        hb.rows = head_st_.get("b" + std::to_string(kb) + ".rows").ptr<int32_t>();
        if (hb.fmt == QuantFmt::FP16) {
            const auto& tv = head_st_.get("b" + std::to_string(kb) + ".dense");
            hb.codes = tv.data;
            hb.dense_is_bf16 = (tv.dtype == "BF16");
        } else {
            hb.codes = head_st_.get("b" + std::to_string(kb) + ".codes").data;
            if (use_panel && hb.fmt==QuantFmt::LM5 && hb.m%4==0 && cfg_.hidden_size%64==0)
                hb.panel=head_panel_.lookup(head_st_.byte_offset(hb.codes),
                    size_t(hb.m)*cfg_.hidden_size*5/8,8*cfg_.hidden_size+5);
            hb.scales_f16 = head_st_.get("b" + std::to_string(kb) + ".scales").ptr<uint16_t>();
            hb.s_in = head_st_.get("b" + std::to_string(kb) + ".s_in").ptr<int8_t>();
            hb.lut_f32 = luts_f32_.at(fmt_s).data();
            hb.lut_f16 = luts_f16_.at(fmt_s).data();
            hb.lut_u8 = luts_i8_.at(fmt_s).table.data();
            hb.lut_i8_scale = luts_i8_.at(fmt_s).scale;
        }
        head_buckets_.push_back(hb);
    }
}

void Qwen4Engine::load_layers(const std::string& model_dir) {
    const char* dir = std::getenv("LAMQ_LM8_DIR");
    const std::string cache_dir = dir ? dir : model_dir + "/.lamq-lm8-v1";
    int cached_layers = 0;
    const std::string panels=panel_dir(model_dir);
    const char* quad=std::getenv("LAMQ_QUAD");
    int packed_layers=0, quad_layers=0;
    layers_.resize(cfg_.num_hidden_layers);
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        auto& L = layers_[li];
        L.layer_idx = li;
        L.is_full_attn = cfg_.is_full_attn[li];
        L.has_ple = (li == cfg_.ple_layer_idx);

        char mname[64], pname[64], rname[64];
        std::snprintf(mname, sizeof(mname), "/layer_%02d_meta.json", li);
        std::snprintf(pname, sizeof(pname), "/layer_%02d_packed.safetensors", li);
        std::ifstream mf(model_dir + mname);
        auto lmeta = nlohmann::json::parse(mf);
        L.packed_st.open(model_dir + pname, false);  // lazy page-in to keep startup instant
        if (use_sdot_ && !cache_dir.empty() && luts_i8_.count("lm8") &&
            luts_i8_.at("lm8").table.size() == 256) {
            char name[64];
            std::snprintf(name, sizeof(name), "/layer_%02d.q8", li);
            auto cache = std::make_unique<Lm8Cache>();
            if (cache->open(cache_dir + name, model_dir + pname, luts_i8_.at("lm8").table.data())) {
                L.lm8_cache = std::move(cache);
                ++cached_layers;
                if (quad && *quad) {
                    char qname[64];
                    std::snprintf(qname,sizeof(qname),"/layer_%02d.quad",li);
                    auto q=std::make_unique<Lm8Cache>();
                    if (q->open(std::string(quad)+qname,cache_dir+name,nullptr)) {
                        L.quad_cache=std::move(q);
                        ++quad_layers;
                    }
                }
            }
        }
        if (use_sdot_ && !panels.empty()) {
            char name[64];
            std::snprintf(name,sizeof(name),"/layer_%02d.panel",li);
            auto cache=std::make_unique<Lm8Cache>();
            if (cache->open(panels+name,model_dir+pname,nullptr)) {
                L.panel_cache=std::move(cache);
                ++packed_layers;
            }
        }
        if (li + 1 == cfg_.num_hidden_layers && use_sdot_)
            std::fprintf(stderr,"[lamq-opi] SDOT panel %d/%d layers\n",packed_layers,cfg_.num_hidden_layers);
        if (li + 1 == cfg_.num_hidden_layers && use_sdot_)
            std::fprintf(stderr, "[lamq-opi] SDOT LM8 cache %d/%d layers\n", cached_layers, cfg_.num_hidden_layers);

        if (li+1==cfg_.num_hidden_layers && quad)
            std::fprintf(stderr,"[lamq-opi] quad LM8 %d/%d layers\n",quad_layers,cfg_.num_hidden_layers);
        std::string pref = "model.language_model.layers." + std::to_string(li);

        auto mk_lin = [&](const std::string& sub) -> PackedLinear {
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
                if (L.panel_cache && pl.fmt==QuantFmt::LM6 && pl.m%4==0 && pl.n%64==0)
                    pl.panel=L.panel_cache->lookup(L.packed_st.byte_offset(pl.codes),size_t(pl.m)*pl.n*6/8,8*pl.n+6);
                if (L.lm8_cache && pl.fmt == QuantFmt::LM8)
                    pl.cached_lm8 = L.lm8_cache->lookup(L.packed_st.byte_offset(pl.codes), size_t(pl.m) * pl.n);
                if (L.quad_cache && pl.cached_lm8 && pl.m%4==0 && pl.n%64==0)
                    pl.panel=L.quad_cache->lookup(L.lm8_cache->offset_of(pl.cached_lm8),size_t(pl.m)*pl.n,8*pl.n+8);
                pl.scales_f16 = L.packed_st.get(kp + "scales").ptr<uint16_t>();
                if (L.packed_st.has(kp + "s_in")) pl.s_in = L.packed_st.get(kp + "s_in").ptr<int8_t>();
                pl.lut_f32 = luts_f32_.at(fmt_s).data();
                pl.lut_f16 = luts_f16_.at(fmt_s).data();
                pl.lut_u8 = luts_i8_.at(fmt_s).table.data();
                pl.lut_i8_scale = luts_i8_.at(fmt_s).scale;
            }
            return pl;
        };

        auto init_hc = [&](GatedResidual& hc, const std::string& name) {
            hc.hc_count = cfg_.hc_count;
            hc.hidden_size = cfg_.hidden_size;
            hc.use_combine = true;
            hc.hc_norm_f32 = load_tv_f32(steering_st_.get(pref + "." + name + ".hc_norm.weight"));
            hc.block_inject_bf16 = steering_st_.get(pref + "." + name + ".block_inject_weight.weight").ptr<uint16_t>();
            hc.down = mk_lin(name + ".input_mix_weight_down");
            hc.up   = mk_lin(name + ".input_mix_weight_up");
        };
        init_hc(L.attn_hc, "attn_hyper_connection");
        init_hc(L.mlp_hc,  "mlp_hyper_connection");

        if (L.has_ple) {
            L.ple_key_proj = mk_lin("ple.key_proj");
            L.ple_value_proj = mk_lin("ple.value_proj");
            L.ple_norm_key   = load_tv_f32(steering_st_.get(pref + ".ple.norm_key.weight"));
            L.ple_norm_query = load_tv_f32(steering_st_.get(pref + ".ple.norm_query.weight"));
            L.ple_norm_conv  = load_tv_f32(steering_st_.get(pref + ".ple.norm_conv.weight"));
            auto cw_raw = load_tv_f32(steering_st_.get(pref + ".ple.conv1d.weight")); // [C, 1, 4]
            int C = cfg_.hc_count * cfg_.hidden_size;
            L.ple_conv_w.resize(4 * C);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < 4; ++k)
                    L.ple_conv_w[k * C + c] = cw_raw[c * 4 + k];
            const auto& tm = steering_st_.get(pref + ".ple.ple_embedding.layer_multipliers");
            const auto& tv = steering_st_.get(pref + ".ple.ple_embedding.ngram_heads_vocab_sizes");
            const auto& to = steering_st_.get(pref + ".ple.ple_embedding.ngram_heads_offsets");
            std::memcpy(L.ple_mult, tm.data, tm.nbytes);
            std::memcpy(L.ple_vsizes, tv.data, tv.nbytes);
            std::memcpy(L.ple_offsets, to.data, to.nbytes);
        }

        if (!L.is_full_attn) {
            L.in_proj_qkv = mk_lin("linear_attn.in_proj_qkv");
            L.in_proj_z   = mk_lin("linear_attn.in_proj_z");
            L.out_proj    = mk_lin("linear_attn.out_proj");
            L.in_proj_a_bf16 = steering_st_.get(pref + ".linear_attn.in_proj_a.weight").ptr<uint16_t>();
            L.in_proj_b_bf16 = steering_st_.get(pref + ".linear_attn.in_proj_b.weight").ptr<uint16_t>();
            auto cw_raw = load_tv_f32(steering_st_.get(pref + ".linear_attn.conv1d.weight")); // [C, 1, 4]
            int C = L.in_proj_qkv.m;
            L.conv_w.resize(4 * C);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < 4; ++k)
                    L.conv_w[k * C + c] = cw_raw[c * 4 + k];
            auto alog = load_tv_f32(steering_st_.get(pref + ".linear_attn.A_log"));
            L.A_exp_neg.resize(alog.size());
            for (size_t i = 0; i < alog.size(); ++i) L.A_exp_neg[i] = -std::exp(alog[i]);
            L.dt_bias = load_tv_f32(steering_st_.get(pref + ".linear_attn.dt_bias"));
            L.gdn_norm_w = load_tv_f32(steering_st_.get(pref + ".linear_attn.norm.weight"));
        } else {
            L.q_proj = mk_lin("self_attn.q_proj");
            L.k_proj = mk_lin("self_attn.k_proj");
            L.v_proj = mk_lin("self_attn.v_proj");
            L.o_proj = mk_lin("self_attn.o_proj");
            L.q_norm = load_tv_f32(steering_st_.get(pref + ".self_attn.q_norm.weight"));
            L.k_norm = load_tv_f32(steering_st_.get(pref + ".self_attn.k_norm.weight"));
            L.idx_qk_bf16 = steering_st_.get(pref + ".self_attn.indexer.index_qk_proj.weight").ptr<uint16_t>();
            L.idx_q_norm = load_tv_f32(steering_st_.get(pref + ".self_attn.indexer.q_layernorm.weight"));
            L.idx_k_norm = load_tv_f32(steering_st_.get(pref + ".self_attn.indexer.k_layernorm.weight"));
        }

        // MoE
        std::snprintf(rname, sizeof(rname), "split.routers.%s.layer_%02d", active_router_mode_.c_str(), li);
        if (steering_st_.has(rname)) {
            L.router_bf16 = steering_st_.get(rname).ptr<uint16_t>();
        } else {
            L.router_bf16 = steering_st_.get(pref + ".mlp.gate.weight").ptr<uint16_t>();
        }
        L.shared_gate_bf16 = steering_st_.get(pref + ".mlp.shared_expert_gate.weight").ptr<uint16_t>();
        L.shared_gate = mk_lin("mlp.shared_expert.gate_proj");
        L.shared_up   = mk_lin("mlp.shared_expert.up_proj");
        L.shared_down = mk_lin("mlp.shared_expert.down_proj");

        L.gu_s_in     = L.packed_st.get("exp.gu.s_in").ptr<int8_t>();
        L.gu_fmt_ids  = L.packed_st.get("exp.gu.fmt").ptr<uint8_t>();
        L.dn_fmt_ids  = L.packed_st.get("exp.dn.fmt").ptr<uint8_t>();
        L.gu_hot_slot = L.packed_st.get("exp.gu.hot_slot").ptr<int32_t>();
        L.dn_hot_slot = L.packed_st.get("exp.dn.hot_slot").ptr<int32_t>();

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
                sl.lut_f32 = luts_f32_.at(fname).data();
                sl.lut_f16 = luts_f16_.at(fname).data();
                dst.emplace(static_cast<int>(sl.fmt), sl);
            }
        };
        load_slabs("gu", 2 * I, H, L.gu_slabs);
        load_slabs("dn", H, I, L.dn_slabs);
    }
}

void Qwen4Engine::set_router_mode(const std::string& mode) {
    active_router_mode_ = mode;
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        char rname[64];
        std::snprintf(rname, sizeof(rname), "split.routers.%s.layer_%02d", mode.c_str(), li);
        if (steering_st_.has(rname)) {
            layers_[li].router_bf16 = steering_st_.get(rname).ptr<uint16_t>();
        } else {
            char pref[64];
            std::snprintf(pref, sizeof(pref), "model.layers.%d.mlp.gate.weight", li);
            layers_[li].router_bf16 = steering_st_.get(pref).ptr<uint16_t>();
        }
    }
}

void Qwen4Engine::init_rope(int max_len) {
    rot_half_ = rot_dim_ / 2;
    cos_table_.resize(static_cast<size_t>(max_len) * static_cast<size_t>(rot_half_));
    sin_table_.resize(static_cast<size_t>(max_len) * static_cast<size_t>(rot_half_));
    std::vector<double> inv_freq(rot_half_);
    for (int i = 0; i < rot_half_; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                     static_cast<double>(2 * i) / static_cast<double>(rot_dim_));
    }
    for (int pos = 0; pos < max_len; ++pos) {
        float* c = cos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(rot_half_);
        float* s = sin_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(rot_half_);
        for (int i = 0; i < rot_half_; ++i) {
            double ang = static_cast<double>(pos) * inv_freq[i];
            c[i] = static_cast<float>(std::cos(ang));
            s[i] = static_cast<float>(std::sin(ang));
        }
    }
}

void Qwen4Engine::commit_layer_kv_groups(FullAttnLayerCache& fc, int committed_tokens) {
    if (!fc.kv_store || fc.kv_slot < 0) return;
    int target_groups = committed_tokens / fc.gs;
    if (target_groups <= fc.committed_groups) return;
    alignas(64) uint8_t page[DirectKvStore::kPageBytes];
    const int hd = fc.head_dim;
    const int n_kvh = fc.n_kv_heads;
    for (int gid = fc.committed_groups; gid < target_groups; ++gid) {
        int base_pos = gid * fc.gs;
        // Exact 4KB page layout: for kvh in {0,1}: K[4 x 256B] then V[4 x 256B]
        for (int kvh = 0; kvh < n_kvh; ++kvh) {
            uint8_t* dst_k = page + static_cast<size_t>(kvh) * 2048;
            uint8_t* dst_v = dst_k + 1024;
            for (int lane = 0; lane < fc.gs; ++lane) {
                int p = base_pos + lane;
                std::memcpy(dst_k + static_cast<size_t>(lane) * hd, fc.stage_k_ptr(p, kvh), static_cast<size_t>(hd));
                std::memcpy(dst_v + static_cast<size_t>(lane) * hd, fc.stage_v_ptr(p, kvh), static_cast<size_t>(hd));
            }
        }
        fc.kv_store->commit_group(fc.kv_slot, gid, page);
    }
    fc.committed_groups = target_groups;
}

void Qwen4Engine::commit_all_fa_kv_groups(int committed_tokens) {
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (cfg_.is_full_attn[li]) {
            commit_layer_kv_groups(state_.fa_cache[li], committed_tokens);
        }
    }
}

void Qwen4Engine::reset_state() {
    vrb_.gdn_pending=0;
    state_.seen_tokens = 0;
    if (kv_store_) kv_store_->reset();
    for (int i = 0; i < cfg_.ngram_size - 1; ++i) state_.ple_ctx[i] = cfg_.eos_token_id;
    int ple_st = (cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size;
    state_.ple_conv.assign(static_cast<size_t>(ple_st) * cfg_.hc_count * cfg_.hidden_size, 0.0f);

    int qkv_dim = 2 * cfg_.linear_num_key_heads * cfg_.linear_key_head_dim
                + cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
    int gs = cfg_.indexer_compress_ratio;
    int cap = ((state_.max_seq + gs - 1) / gs) * gs;

    auto init_fa = [&](FullAttnLayerCache& fc, int kv_slot) {
        fc.cap = cap;
        fc.n_kv_heads = cfg_.num_key_value_heads;
        fc.head_dim = cfg_.head_dim;
        fc.idx_dim = cfg_.indexer_head_dim;
        fc.gs = gs;
        fc.kv_slot = kv_slot;
        fc.committed_groups = 0;
        fc.kv_store = kv_store_.get();
        size_t stage_bytes = static_cast<size_t>(FullAttnLayerCache::kStageSlots) *
                             static_cast<size_t>(fc.n_kv_heads) * 2ULL * static_cast<size_t>(fc.head_dim);
        fc.stage_kv.assign(stage_bytes, 0);
        // Reset dynamic scale & QSA Q8 buffers lazily (only allocate initial 512 tokens)
        fc.sc_alloc_tokens = 0;
        fc.cmp_alloc_groups = 0;
        fc.k_sc.clear();
        fc.v_sc.clear();
        fc.qsa_k_cmp_q8.clear();
        fc.qsa_k_cmp_sc.clear();
        fc.qsa_k_raw.assign(static_cast<size_t>(8) * fc.idx_dim, 0.0f);
        fc.ensure_token_capacity(0);
    };

    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (!cfg_.is_full_attn[li]) {
            state_.gdn_conv[li].assign(static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * qkv_dim, 0.0f);
            state_.gdn_rec[li].assign(static_cast<size_t>(cfg_.linear_num_value_heads) * cfg_.linear_key_head_dim * cfg_.linear_value_head_dim, 0.0f);
        } else {
            init_fa(state_.fa_cache[li], fa_layer_to_kv_slot_.at(li));
        }
    }
    if (mtp_.loaded) {
        mtp_.seen_tokens = 0;
        init_fa(mtp_.kv_cache, static_cast<int>(fa_layer_to_kv_slot_.size()));
        mtp_.qsa_raw_ring.assign(static_cast<size_t>(NativeMtpBundle::kMtpRawRing) * cfg_.indexer_head_dim, 0.0f);
    }
    h_cur_.assign(static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size, 0.0f);
}

// ============================================================================
// Linear Projection Dispatch
// ============================================================================
void Qwen4Engine::run_linear(const PackedLinear& lin, const float* x, float* y, bool accumulate, float wmul) {
    if (lin.fmt == QuantFmt::FP16) {
        int chunk = std::max(8, std::min(64, lin.m / 32));
        pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
            if (lin.dense_is_bf16)
                gemv_bf16_rows(reinterpret_cast<const uint16_t*>(lin.codes), x, y, r0, r1, lin.n, accumulate, wmul);
            else
                gemv_f16_rows(reinterpret_cast<const uint16_t*>(lin.codes), x, y, r0, r1, lin.n, accumulate, wmul);
        });
        return;
    }
    rht_in_f32(x, lin.s_in, scr_rht_.data(), lin.n);
    if (use_sdot_ && (lin.n % 64 == 0)) {
        int chunk = std::max(16, std::min(64, lin.m / 24));
        if (lin.fmt == QuantFmt::LM4 || lin.fmt == QuantFmt::LM5 || lin.fmt == QuantFmt::LM6 || lin.fmt == QuantFmt::LM8) {
            quantize_x_q8_blk64(scr_rht_.data(), scr_q8_.data(), scr_q8_sc_.data(), lin.n);
            if (lin.panel) {
                const int pbits = (lin.fmt == QuantFmt::LM8) ? 8 : 6;
                const size_t pbytes = size_t(lin.m) * size_t(lin.n);
                const int lim = (pbytes >= (4u << 20)) ? (pbits == 8 ? 2 : 4) : 0;
                pool_.parallel_for(lin.m/4, lin.n>=8192 ? 2 : lin.n<=512 ? 32 : 8, [&](int a,int b) {
                    panel_sdot(lin.panel,lin.scales_f16,lin.lut_u8,lin.lut_i8_scale,
                               scr_q8_.data(),scr_q8_sc_.data(),y,lin.m,&wmul,1,a*4,b*4,lin.n,pbits,accumulate);
                }, lim);
                return;
            }
            if (lin.cached_lm8 || lin.fmt == QuantFmt::LM6) {
                if (!lin.cached_lm8) shuffle_lm6_x(scr_q8_.data(), lin.n);
                pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
                    dense_sdot(lin.cached_lm8 ? lin.cached_lm8 : lin.codes, lin.scales_f16,
                               lin.cached_lm8 ? nullptr : lin.lut_u8, lin.lut_i8_scale,
                               scr_q8_.data(), scr_q8_sc_.data(), y, lin.m, &wmul, 1, r0, r1, lin.n, accumulate);
                });
                return;
            }
            int bits = (lin.fmt == QuantFmt::LM8) ? 8 : (lin.fmt == QuantFmt::LM6 ? 6 : (lin.fmt == QuantFmt::LM5 ? 5 : 4));
            pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
                gemv_lm_sdot_rows(lin.codes, lin.scales_f16, lin.lut_u8, lin.lut_i8_scale,
                                  scr_q8_.data(), scr_q8_sc_.data(), y, r0, r1, lin.n, bits, accumulate, wmul);
            });
            return;
        }
    }
    if (fast_f16_) convert_f32_to_f16(scr_rht_.data(), scr_f16_.data(), lin.n);
    run_linear_prerot(lin, scr_rht_.data(), scr_f16_.data(), y, accumulate, wmul);
}

void Qwen4Engine::run_linear_prerot(const PackedLinear& lin, const float* xr, const uint16_t* xr_f16,
                                    float* y, bool accumulate, float wmul) {
    int chunk = std::max(16, std::min(64, lin.m / 24));
    if (lin.fmt == QuantFmt::LM4 || lin.fmt == QuantFmt::LM5 || lin.fmt == QuantFmt::LM6 || lin.fmt == QuantFmt::LM8) {
        int bits = (lin.fmt == QuantFmt::LM8) ? 8 : (lin.fmt == QuantFmt::LM6 ? 6 : (lin.fmt == QuantFmt::LM5 ? 5 : 4));
        pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
            gemv_lm_rows(lin.codes, lin.scales_f16, lin.lut_f32, lin.lut_f16,
                         xr, xr_f16, y, r0, r1, lin.n, bits, fast_f16_, accumulate, wmul);
        });
    } else {
        prepare_x_rev(xr, scr_xrev_.data(), fast_f16_ ? scr_xrev_f16_.data() : nullptr, lin.n);
        pool_.parallel_for(lin.m, chunk, [&](int r0, int r1) {
            gemv_rtr_rows(reinterpret_cast<const uint32_t*>(lin.codes), lin.scales_f16,
                          lin.lut_f32, lin.lut_f16,
                          scr_xrev_.data(), scr_xrev_f16_.data(),
                          y, r0, r1, lin.n, lin.fmt, fast_f16_, accumulate, wmul);
        });
    }
}

// ============================================================================
// Gated Residual (4-stream Hyper-Connections)
// ============================================================================
void Qwen4Engine::run_gated_residual(const GatedResidual& hc, const float* h_in,
                                     float* mixed_out, float* inj_out) {
    int C = hc.hc_count;
    int H = hc.hidden_size;
    int W = C * H;
    float inv_c = 1.0f / static_cast<float>(C);

    qwen4_rms_norm_f32(h_in, hc.hc_norm_f32.data(), scr_hnorm_.data(), W, H, cfg_.rms_norm_eps);

    alignas(64) float low[512];
    alignas(64) float up_out[8192];
    if (hc.is_dense_bf16) {
        pool_.parallel_for(cfg_.hc_lowrank, 16, [&](int r0, int r1) {
            gemv_bf16_rows(hc.dense_down_bf16, scr_hnorm_.data(), low, r0, r1, W);
        });
        hc_silu_scale_inplace_neon(low, cfg_.hc_lowrank, inv_c);
        pool_.parallel_for(W, 128, [&](int r0, int r1) {
            gemv_bf16_rows(hc.dense_up_bf16, low, up_out, r0, r1, cfg_.hc_lowrank);
        });
    } else {
        run_linear(hc.down, scr_hnorm_.data(), low);
        hc_silu_scale_inplace_neon(low, hc.down.m, inv_c);
        run_linear(hc.up, low, up_out);
        if (hc.use_combine && inj_out != nullptr) {
            float inj_raw[8];
            gemv_bf16_rows(hc.block_inject_bf16, scr_hnorm_.data(), inj_raw, 0, C, W);
            for (int c = 0; c < C; ++c) inj_out[c] = 2.0f * sigmoid_f32(inj_raw[c] * inv_c);
        }
    }

    hc_gated_mix_neon(scr_hnorm_.data(), up_out, mixed_out, C, H);
}

static inline void hc_combine_inplace(float* h_wide, const float* delta, const float* inj, int C, int H) {
    hc_combine_inplace_neon(h_wide, delta, inj, C, H);
}

// ============================================================================
// Layer-1 PLE (N-Gram O_DIRECT Lookup + Dilated Conv1D)
// ============================================================================
void Qwen4Engine::run_ple(const LayerWeights& L, int token_id, float* h_wide) {
    int n_ng = (cfg_.ngram_size - 1) * cfg_.heads_per_ngram;
    int64_t ng_ids[32];
    compute_qwen4_ngram_ids_single(token_id, state_.ple_ctx, L.ple_mult, L.ple_vsizes, L.ple_offsets,
                                   cfg_.eos_token_id, cfg_.ngram_size, cfg_.heads_per_ngram, ng_ids);

    alignas(64) float emb[2048];
    ple_->lookup_rows(ng_ids, n_ng, emb);

    int C = cfg_.hc_count;
    int H = cfg_.hidden_size;
    int W = C * H;
    alignas(64) float k_raw[8192], val[2048], k_norm[8192], q_norm[8192], gv[8192], gv_norm[8192];
    run_linear(L.ple_key_proj, emb, k_raw);
    run_linear(L.ple_value_proj, emb, val);

    qwen4_rms_norm_f32(k_raw, L.ple_norm_key.data(), k_norm, W, H, cfg_.rms_norm_eps);
    qwen4_rms_norm_f32(h_wide, L.ple_norm_query.data(), q_norm, W, H, cfg_.rms_norm_eps);

    float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    for (int c = 0; c < C; ++c) {
        float dot = 0.0f;
        for (int i = 0; i < H; ++i) dot += k_norm[c * H + i] * q_norm[c * H + i];
        float g = dot * inv_sqrt_h;
        float g_signed = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
        float sg = sigmoid_f32(g_signed);
        for (int i = 0; i < H; ++i) gv[c * H + i] = sg * val[i];
    }

    qwen4_rms_norm_f32(gv, L.ple_norm_conv.data(), gv_norm, W, H, cfg_.rms_norm_eps);

    int k_c = cfg_.ple_conv_kernel_size;
    int dil = cfg_.ngram_size;
    int st_len = (k_c - 1) * dil;
    float* cbuf = state_.ple_conv.data();
    const float* cw = L.ple_conv_w.data();

    for (int i = 0; i < W; ++i) {
        float acc = gv_norm[i] * cw[(k_c - 1) * W + i];
        for (int ti = 0; ti < k_c - 1; ++ti) {
            acc += cbuf[(ti * dil) * W + i] * cw[ti * W + i];
        }
        h_wide[i] += gv[i] + silu_f32(acc);
    }
    if (st_len > 1) {
        std::memmove(cbuf, cbuf + W, static_cast<size_t>(st_len - 1) * W * sizeof(float));
    }
    std::memcpy(cbuf + static_cast<size_t>(st_len - 1) * W, gv_norm, static_cast<size_t>(W) * sizeof(float));
}

// ============================================================================
// GatedDeltaNet (30 linear_attention layers)
// ============================================================================
void Qwen4Engine::run_gdn(const LayerWeights& L, const float* x, float* out) {
    int qkv_dim = L.in_proj_qkv.m;
    int n_kh = cfg_.linear_num_key_heads;
    int n_vh = cfg_.linear_num_value_heads;
    int dk = cfg_.linear_key_head_dim;
    int dv = cfg_.linear_value_head_dim;
    int key_dim = n_kh * dk;
    int rep = n_vh / n_kh;

    // 1. Projections: qkv, z, a, b
    run_linear(L.in_proj_qkv, x, scr_qkv_.data());
    run_linear(L.in_proj_z, x, scr_z_.data());
    alignas(64) float a_raw[64], b_raw[64];
    gemv_bf16_rows(L.in_proj_a_bf16, x, a_raw, 0, n_vh, cfg_.hidden_size);
    gemv_bf16_rows(L.in_proj_b_bf16, x, b_raw, 0, n_vh, cfg_.hidden_size);

    // 2. Conv1d (kernel=4) + SiLU (NEON)
    float* cbuf = state_.gdn_conv[L.layer_idx].data(); // [3, qkv_dim]
    const float* cw = L.conv_w.data();                 // [4, qkv_dim]
    alignas(64) float conv_y[8192];
    gdn_conv_silu_neon(cbuf, cw, scr_qkv_.data(), conv_y, qkv_dim);

    // 3. L2-normalize Q and K per key head
    float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(dk));
    alignas(64) float q_norm[2048], k_norm[2048];
    for (int kh = 0; kh < n_kh; ++kh) {
        const float* qr = conv_y + kh * dk;
        const float* kr = conv_y + key_dim + kh * dk;
        float sq = 0.0f, sk = 0.0f;
        for (int i = 0; i < dk; ++i) { sq += qr[i] * qr[i]; sk += kr[i] * kr[i]; }
        float iq = inv_sqrt_dk / std::sqrt(sq + 1e-6f);
        float ik = 1.0f / std::sqrt(sk + 1e-6f);
        for (int i = 0; i < dk; ++i) {
            q_norm[kh * dk + i] = qr[i] * iq;
            k_norm[kh * dk + i] = kr[i] * ik;
        }
    }

    // 4. Parallel 32-head NEON delta-rule state update + gated RMSNorm
    float* S_all = state_.gdn_rec[L.layer_idx].data();
    const float* v_all = conv_y + 2 * key_dim;
    alignas(64) float core[4096];

    pool_.parallel_for(n_vh, 2, [&](int h0, int h1) {
        alignas(64) float out_v[256];
        for (int h = h0; h < h1; ++h) {
            int kh = h / rep;
            float dec = std::exp(L.A_exp_neg[h] * softplus_f32(a_raw[h] + L.dt_bias[h]));
            float beta = sigmoid_f32(b_raw[h]);
            gdn_head_step_neon(S_all + static_cast<size_t>(h) * dk * dv,
                               q_norm + kh * dk, k_norm + kh * dk, v_all + h * dv,
                               dec, beta, out_v, dk);
            // Gated RMSNorm: (o / rms(o)) * gdn_norm_w * gate(z)  (NO 1+ !)
            float ss = 0.0f;
            for (int i = 0; i < dv; ++i) ss += out_v[i] * out_v[i];
            float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dv) + cfg_.rms_norm_eps);
            const float* zh = scr_z_.data() + h * dv;
            float* ch = core + h * dv;
            for (int i = 0; i < dv; ++i) {
                float g = cfg_.gate_sigmoid ? sigmoid_f32(zh[i]) : silu_f32(zh[i]);
                ch[i] = out_v[i] * inv_rms * L.gdn_norm_w[i] * g;
            }
        }
    });

    run_linear(L.out_proj, core, out);
}

// ============================================================================
// Full Attention + Q8_0 KV Cache + QSA Sparse Indexer (10 layers)
// ============================================================================
static inline void apply_partial_rope_vec(float* v, const float* cos_p, const float* sin_p, int rot_dim) {
    int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        float x0 = v[i], x1 = v[i + half];
        float cv = cos_p[i], sv = sin_p[i];
        v[i]        = x0 * cv - x1 * sv;
        v[i + half] = x1 * cv + x0 * sv;
    }
}

static inline float dot_f32_q8(const float* q, const int8_t* k_q8, const uint16_t* k_sc_f16, int dim) {
    return dot_f32_q8_neon(q, k_q8, k_sc_f16, dim);
}

static inline void axpy_q8(float* out, float weight, const int8_t* v_q8, const uint16_t* v_sc_f16, int dim) {
    axpy_q8_neon(out, weight, v_q8, v_sc_f16, dim);
}

void Qwen4Engine::run_full_attn(const LayerWeights& L, const float* x, float* out, int pos) {
    int n_qh = cfg_.num_attention_heads;
    int n_kvh = cfg_.num_key_value_heads;
    int hd = cfg_.head_dim;
    int gs = cfg_.indexer_compress_ratio;
    int gqa_rep = n_qh / n_kvh;
    int idx_d = cfg_.indexer_head_dim;
    int idx_nh = cfg_.indexer_n_heads;

    auto& fc = state_.fa_cache[L.layer_idx];
    fc.ensure_token_capacity(pos);

    const float* cos_p = cos_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(rot_half_);
    const float* sin_p = sin_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(rot_half_);

    // Stage 1 (MFlashKV-style reorder): QSA Indexer FIRST -> immediately fire async Optane 4K KV prefetch!
    alignas(64) float iqk[640], iq[512];
    int iqk_rows = (idx_nh + 1) * idx_d;
    pool_.parallel_for(iqk_rows, 32, [&](int r0, int r1) {
        gemv_bf16_rows(L.idx_qk_bf16, x, iqk, r0, r1, cfg_.hidden_size);
    });
    for (int h = 0; h < idx_nh; ++h) {
        qwen4_rms_norm_f32(iqk + h * idx_d, L.idx_q_norm.data(), iq + h * idx_d, idx_d, idx_d, cfg_.rms_norm_eps);
        apply_partial_rope_vec(iq + h * idx_d, cos_p, sin_p, rot_dim_);
    }
    const float* ik = iqk + idx_nh * idx_d;
    std::memcpy(fc.qsa_k_raw.data() + static_cast<size_t>(pos % 8) * idx_d, ik, static_cast<size_t>(idx_d) * sizeof(float));

    if ((pos + 1) % gs == 0) {
        int gid = pos / gs;
        int gstart = gid * gs;
        alignas(64) float mean_k[128] = {0};
        for (int t = 0; t < gs; ++t) {
            const float* rk = fc.qsa_k_raw.data() + static_cast<size_t>((gstart + t) % 8) * idx_d;
            for (int i = 0; i < idx_d; ++i) mean_k[i] += rk[i];
        }
        float inv_gs = 1.0f / static_cast<float>(gs);
        for (int i = 0; i < idx_d; ++i) mean_k[i] *= inv_gs;
        alignas(64) float cmp_f32[128];
        qwen4_rms_norm_f32(mean_k, L.idx_k_norm.data(), cmp_f32, idx_d, idx_d, cfg_.rms_norm_eps);
        apply_partial_rope_vec(cmp_f32,
                               cos_table_.data() + static_cast<size_t>(gstart) * static_cast<size_t>(rot_half_),
                               sin_table_.data() + static_cast<size_t>(gstart) * static_cast<size_t>(rot_half_),
                               rot_dim_);
        quantize_q8_blk32_f16(cmp_f32,
                              fc.qsa_k_cmp_q8.data() + static_cast<size_t>(gid) * idx_d,
                              fc.qsa_k_cmp_sc.data() + static_cast<size_t>(gid) * (idx_d / 32), idx_d);
    }

    // Build attended token list & committed cold group list
    std::vector<int> attend_tokens;
    std::vector<int> req_gids;
    int seq_len = pos + 1;
    int committed_g = fc.committed_groups;
    int committed_end = committed_g * gs;

    if (seq_len <= cfg_.indexer_budget) {
        attend_tokens.resize(seq_len);
        std::iota(attend_tokens.begin(), attend_tokens.end(), 0);
        req_gids.resize(committed_g);
        std::iota(req_gids.begin(), req_gids.end(), 0);
    } else {
        int n_cmp = seq_len / gs;
        int keep_g = std::min(cfg_.indexer_budget / gs, n_cmp);
        std::vector<float> raw_scores(n_cmp);
        pool_.parallel_for(n_cmp, 128, [&](int g0, int g1) {
            qsa_score_q8_sdot_neon(iq, fc.qsa_k_cmp_q8.data(), fc.qsa_k_cmp_sc.data(),
                                   raw_scores.data(), g0, g1, idx_nh, idx_d);
        });
        std::vector<std::pair<float, int>> gscores(n_cmp);
        for (int g = 0; g < n_cmp; ++g) gscores[g] = {raw_scores[g], -g};
        std::partial_sort(gscores.begin(), gscores.begin() + keep_g, gscores.end(),
                          [](const auto& a, const auto& b) { return a > b; });
        attend_tokens.reserve(keep_g * gs + gs);
        req_gids.reserve(keep_g);
        for (int i = 0; i < keep_g; ++i) {
            int g = -gscores[i].second;
            if (g < committed_g) req_gids.push_back(g);
            for (int t = 0; t < gs; ++t) attend_tokens.push_back(g * gs + t);
        }
        for (int t = n_cmp * gs; t < seq_len; ++t) attend_tokens.push_back(t);
    }

    std::vector<int> pinned_slots;
    if (fc.kv_store && !req_gids.empty()) {
        fc.kv_store->prefetch_groups(fc.kv_slot, req_gids, pinned_slots);
    }

    // Stage 2: Overlap Q/K/V projections + RoPE + Q8 quantize with Optane 4K KV reads!
    alignas(64) float q_raw[8192], k_raw[512], v_raw[512];
    run_linear(L.q_proj, x, q_raw);
    run_linear(L.k_proj, x, k_raw);
    run_linear(L.v_proj, x, v_raw);

    alignas(64) float q[4096], gate[4096];
    for (int h = 0; h < n_qh; ++h) {
        qwen4_rms_norm_f32(q_raw + h * 2 * hd, L.q_norm.data(), q + h * hd, hd, hd, cfg_.rms_norm_eps);
        apply_partial_rope_vec(q + h * hd, cos_p, sin_p, rot_dim_);
        std::memcpy(gate + h * hd, q_raw + h * 2 * hd + hd, static_cast<size_t>(hd) * sizeof(float));
    }

    for (int h = 0; h < n_kvh; ++h) {
        alignas(64) float kh[256];
        qwen4_rms_norm_f32(k_raw + h * hd, L.k_norm.data(), kh, hd, hd, cfg_.rms_norm_eps);
        apply_partial_rope_vec(kh, cos_p, sin_p, rot_dim_);
        quantize_q8_blk32_f16(kh, fc.stage_k_ptr(pos, h), fc.k_sc_ptr(pos, h), hd);
        quantize_q8_blk32_f16(v_raw + h * hd, fc.stage_v_ptr(pos, h), fc.v_sc_ptr(pos, h), hd);
    }

    // Stage 3: Wait for any cold Optane KV pages & run parallel SDPA
    if (fc.kv_store && !pinned_slots.empty()) {
        fc.kv_store->wait_prefetch();
    }

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    alignas(64) float attn_cat[4096];
    int n_tok = static_cast<int>(attend_tokens.size());
    const DirectKvStore* kvs = fc.kv_store;
    const int kvs_layer = fc.kv_slot;

    pool_.parallel_for(n_qh, 1, [&](int h0, int h1) {
        std::vector<float> scores(n_tok);
        for (int qh = h0; qh < h1; ++qh) {
            int kvh = qh / gqa_rep;
            const float* qv = q + qh * hd;
            const size_t kvh_pg_off = static_cast<size_t>(kvh) * 2048;
            float max_s = -1e30f;
            for (int ti = 0; ti < n_tok; ++ti) {
                int p = attend_tokens[ti];
                const int8_t* kp;
                if (p < committed_end) {
                    const uint8_t* pg = kvs->page_ptr(kvs->slot_of(kvs_layer, p >> 2));
                    kp = reinterpret_cast<const int8_t*>(pg + kvh_pg_off + static_cast<size_t>(p & 3) * hd);
                } else {
                    kp = fc.stage_k_ptr(p, kvh);
                }
                float s = dot_f32_q8(qv, kp, fc.k_sc_ptr(p, kvh), hd) * scale;
                scores[ti] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int ti = 0; ti < n_tok; ++ti) {
                scores[ti] = std::exp(scores[ti] - max_s);
                sum_e += scores[ti];
            }
            float inv_s = 1.0f / sum_e;
            float* dst = attn_cat + qh * hd;
            std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
            for (int ti = 0; ti < n_tok; ++ti) {
                float w = scores[ti] * inv_s;
                int p = attend_tokens[ti];
                const int8_t* vp;
                if (p < committed_end) {
                    const uint8_t* pg = kvs->page_ptr(kvs->slot_of(kvs_layer, p >> 2));
                    vp = reinterpret_cast<const int8_t*>(pg + kvh_pg_off + 1024 + static_cast<size_t>(p & 3) * hd);
                } else {
                    vp = fc.stage_v_ptr(p, kvh);
                }
                axpy_q8(dst, w, vp, fc.v_sc_ptr(p, kvh), hd);
            }
            const float* gh = gate + qh * hd;
            for (int i = 0; i < hd; ++i) dst[i] *= sigmoid_f32(gh[i]);
        }
    });

    if (fc.kv_store && !pinned_slots.empty()) {
        fc.kv_store->unpin_slots(pinned_slots);
    }
    commit_layer_kv_groups(fc, pos + 1);

    run_linear(L.o_proj, attn_cat, out);
}

// ============================================================================
// MoE with Overlapped Optane io_uring Prefetch + Hot/Shared Overlap!
// ============================================================================
void Qwen4Engine::run_moe(const LayerWeights& L, const float* x, float* out, StepTiming* timing) {
    int H = cfg_.hidden_size;
    int I = cfg_.moe_intermediate_size;
    int E = cfg_.num_experts;
    int K = verify_top_k();

    // 1. Router FIRST (so we can fire Optane io_uring O_DIRECT reads IMMEDIATELY!)
    alignas(64) float r_logits[256];
    gemv_bf16_rows(L.router_bf16, x, r_logits, 0, E, H);
    float max_l = r_logits[0];
    for (int i = 1; i < E; ++i) if (r_logits[i] > max_l) max_l = r_logits[i];
    float sum_e = 0.0f;
    std::pair<float, int> probs[256];
    for (int i = 0; i < E; ++i) {
        float p = std::exp(r_logits[i] - max_l);
        sum_e += p;
        probs[i] = {p, i};
    }
    std::partial_sort(probs, probs + K, probs + E,
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) { probs[k].first /= sum_e; w_sum += probs[k].first; }
    if (cfg_.norm_topk_prob) {
        for (int k = 0; k < K; ++k) probs[k].first /= w_sum;
    }

    // Optional dynamic probability threshold pruning on single-token decode
    bool keep[16];
    float kept_sum = 0.0f;
    int kept_cnt = 0;
    const int min_k = std::max(1, std::min(K, verify_min_k_));
    for (int k = 0; k < K; ++k) {
        int eid = probs[k].second;
        bool kflag = (verify_min_prob_ <= 0.0f) || (k < min_k) || (probs[k].first >= verify_min_prob_);
        if (!kflag && verify_keep_cached_) {
            if (L.gu_hot_slot[eid] >= 0 || (cold_store_ && cold_store_->is_cached(L.layer_idx, eid))) {
                kflag = true;
            }
        }
        keep[k] = kflag;
        if (kflag) { kept_sum += probs[k].first; ++kept_cnt; }
    }
    float renorm = (verify_min_prob_ > 0.0f && kept_cnt < K && cfg_.norm_topk_prob && kept_sum > 0.0f)
                   ? (1.0f / kept_sum) : 1.0f;

    // Partition kept experts into resident hot experts vs cold Optane experts
    std::vector<std::pair<int, float>> hot_reqs, cold_reqs;
    hot_reqs.reserve(kept_cnt); cold_reqs.reserve(kept_cnt);
    for (int k = 0; k < K; ++k) {
        if (!keep[k]) continue;
        int eid = probs[k].second;
        float rw = probs[k].first * renorm;
        if (L.gu_hot_slot[eid] >= 0) hot_reqs.push_back({eid, rw});
        else                         cold_reqs.push_back({eid, rw});
    }
    if (timing) {
        timing->active_k_sum += static_cast<uint64_t>(kept_cnt);
        timing->active_k_cnt += 1;
        timing->pruned_experts += (K - kept_cnt);
    }

    // 2. IMMEDIATELY fire ONE batch io_uring O_DIRECT wave to Intel Optane!
    std::vector<ColdExpertView> lru_hits;
    double io_before = cold_store_->io_wait_ms;
    uint64_t bytes_before = cold_store_->bytes_read;
    int n_inflight = cold_reqs.empty() ? 0 : cold_store_->submit_misses(L.layer_idx, cold_reqs, lru_hits);

    if (timing) {
        timing->hot_experts_hit += static_cast<int>(hot_reqs.size());
        timing->lru_experts_hit += static_cast<int>(lru_hits.size());
        timing->cold_experts_read += n_inflight;
    }

    // 3. WHILE OPTANE IS DMA-ING COLD EXPERTS IN PARALLEL:
    //    (a) Compute Shared Expert
    run_linear(L.shared_gate, x, scr_sh_g_.data());
    run_linear(L.shared_up, x, scr_sh_u_.data());
    for (int i = 0; i < cfg_.shared_expert_intermediate_size; ++i) {
        scr_sh_mid_[i] = silu_f32(scr_sh_g_[i]) * scr_sh_u_[i];
    }
    float sh_gate_raw = 0.0f;
    gemv_bf16_rows(L.shared_gate_bf16, x, &sh_gate_raw, 0, 1, H);
    run_linear(L.shared_down, scr_sh_mid_.data(), out, false, sigmoid_f32(sh_gate_raw));

    //    (b) Compute shared gu RHT + reversed activation ONCE for all 8 routed experts!
    rht_in_f32(x, L.gu_s_in, scr_rht_.data(), H);
    if (use_sdot_) {
        prepare_x_rev_q8_blk64(scr_rht_.data(), scr_xrev_q8_.data(), scr_xrev_sc_.data(), H);
    } else {
        prepare_x_rev(scr_rht_.data(), scr_xrev_.data(), fast_f16_ ? scr_xrev_f16_.data() : nullptr, H);
    }

    auto run_expert_raw = [&](QuantFmt gf, const uint32_t* g_codes, const uint16_t* g_scales,
                              QuantFmt df, const uint32_t* d_codes, const uint16_t* d_scales,
                              const uint8_t* d_sin_bits, float rw) {
        const char* gfn = fmt_id_to_name(static_cast<int>(gf));
        const char* dfn = fmt_id_to_name(static_cast<int>(df));

        if (use_sdot_) {
            const auto& glut8 = luts_i8_.at(gfn);
            const auto& dlut8 = luts_i8_.at(dfn);
            const uint16_t* gpair = glut8.pair_rtr2.empty() ? nullptr : glut8.pair_rtr2.data();
            const uint16_t* dpair = dlut8.pair_rtr2.empty() ? nullptr : dlut8.pair_rtr2.data();
            const uint16_t* gpair3 = glut8.pair_rtr3.empty() ? nullptr : glut8.pair_rtr3.data();
            const uint16_t* dpair3 = dlut8.pair_rtr3.empty() ? nullptr : dlut8.pair_rtr3.data();
            pool_.parallel_for(2 * I, 32, [&](int r0, int r1) {
                gemv_rtr_sdot_rows(g_codes, g_scales, glut8.table.data(), glut8.scale,
                                   scr_xrev_q8_.data(), scr_xrev_sc_.data(),
                                   scr_gu_.data(), r0, r1, H, gf, false, 1.0f, gpair, gpair3);
            });
            for (int i = 0; i < I; ++i) {
                scr_mid_[i] = silu_f32(scr_gu_[i]) * scr_gu_[I + i];
            }
            alignas(64) int8_t dn_sin[512];
            unpack_signs_bits(d_sin_bits, dn_sin, I);
            rht_in_f32(scr_mid_.data(), dn_sin, scr_dn_rht_.data(), I);
            prepare_x_rev_q8_blk64(scr_dn_rht_.data(), scr_dn_rev_q8_.data(), scr_dn_rev_sc_.data(), I);
            pool_.parallel_for(H, 64, [&](int r0, int r1) {
                gemv_rtr_sdot_rows(d_codes, d_scales, dlut8.table.data(), dlut8.scale,
                                   scr_dn_rev_q8_.data(), scr_dn_rev_sc_.data(),
                                   out, r0, r1, I, df, true, rw, dpair, dpair3);
            });
        } else {
            const float* glut32 = luts_f32_.at(gfn).data();
            const uint16_t* glut16 = luts_f16_.at(gfn).data();
            const float* dlut32 = luts_f32_.at(dfn).data();
            const uint16_t* dlut16 = luts_f16_.at(dfn).data();

            pool_.parallel_for(2 * I, 32, [&](int r0, int r1) {
                gemv_rtr_rows(g_codes, g_scales, glut32, glut16,
                              scr_xrev_.data(), scr_xrev_f16_.data(),
                              scr_gu_.data(), r0, r1, H, gf, fast_f16_, false, 1.0f);
            });
            for (int i = 0; i < I; ++i) {
                scr_mid_[i] = silu_f32(scr_gu_[i]) * scr_gu_[I + i];
            }
            alignas(64) int8_t dn_sin[512];
            unpack_signs_bits(d_sin_bits, dn_sin, I);
            rht_in_f32(scr_mid_.data(), dn_sin, scr_dn_rht_.data(), I);
            prepare_x_rev(scr_dn_rht_.data(), scr_dn_rev_.data(), fast_f16_ ? scr_dn_rev_f16_.data() : nullptr, I);

            pool_.parallel_for(H, 64, [&](int r0, int r1) {
                gemv_rtr_rows(d_codes, d_scales, dlut32, dlut16,
                              scr_dn_rev_.data(), scr_dn_rev_f16_.data(),
                              out, r0, r1, I, df, fast_f16_, true, rw);
            });
        }
    };

    //    (c) Compute Hot Resident Experts (still overlapping with Optane DMA!)
    for (const auto& hr : hot_reqs) {
        int e = hr.first;
        float rw = hr.second;
        int gf_id = L.gu_fmt_ids[e];
        int df_id = L.dn_fmt_ids[e];
        int gsl = L.gu_hot_slot[e];
        int dsl = L.dn_hot_slot[e];
        const auto& gs = L.gu_slabs.at(gf_id);
        const auto& ds = L.dn_slabs.at(df_id);
        run_expert_raw(gs.fmt,
                       gs.codes + static_cast<size_t>(gsl) * gs.codes_stride_u32,
                       gs.scales + static_cast<size_t>(gsl) * gs.scales_stride,
                       ds.fmt,
                       ds.codes + static_cast<size_t>(dsl) * ds.codes_stride_u32,
                       ds.scales + static_cast<size_t>(dsl) * ds.scales_stride,
                       ds.s_in_bits + static_cast<size_t>(dsl) * ds.sin_stride,
                       rw);
    }

    //    (d) Compute LRU-cached cold experts (still overlapping with Optane DMA!)
    for (const auto& cv : lru_hits) {
        run_expert_raw(cv.gu_fmt, cv.gu_codes, cv.gu_scales,
                       cv.dn_fmt, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits, cv.router_weight);
    }

    // 4. Stream-reap Optane CQE completions ONE BY ONE and compute immediately!
    for (int i = 0; i < n_inflight; ++i) {
        ColdExpertView cv = cold_store_->wait_next();
        run_expert_raw(cv.gu_fmt, cv.gu_codes, cv.gu_scales,
                       cv.dn_fmt, cv.dn_codes, cv.dn_scales, cv.dn_sin_bits, cv.router_weight);
    }

    if (timing) {
        timing->moe_io_wait_ms += (cold_store_->io_wait_ms - io_before);
        timing->cold_bytes_read += (cold_store_->bytes_read - bytes_before);
    }
}

// ============================================================================
// Bucketed LM Head (248,320 rows, 12 buckets, 8-core NEON)
// ============================================================================
void Qwen4Engine::run_lm_head(const float* x, float* logits) {
    int D = cfg_.hidden_size;
    std::vector<float> bucket_out;
    for (const auto& bk : head_buckets_) {
        bucket_out.resize(bk.m);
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
            logits[bk.rows[i]] = bucket_out[i];
        }
    }
}

// ============================================================================
// Single-Token Forward Step
// ============================================================================
const std::vector<float>& Qwen4Engine::step(int token_id, bool compute_logits, StepTiming* timing) {
    flush_gdn();
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (timing) *timing = StepTiming{};
    auto t_start = clk::now();

    int H = cfg_.hidden_size;
    int C = cfg_.hc_count;
    int pos = state_.seen_tokens;

    // 1. O_DIRECT Embedding (4KB Optane read) -> repeat x4 into 4-stream HC
    alignas(64) float emb[2048];
    embed_->lookup_token(token_id, emb);
    for (int c = 0; c < C; ++c) {
        std::memcpy(scr_h_.data() + c * H, emb, static_cast<size_t>(H) * sizeof(float));
    }
    auto t_emb = clk::now();
    if (timing) timing->embed_ple_ms += ms(t_start, t_emb);

    // 2. 40 Decoder Layers
    alignas(64) float h_in[2048], inj[8];
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const auto& L = layers_[li];
        if (L.has_ple) {
            auto tp0 = clk::now();
            run_ple(L, token_id, scr_h_.data());
            if (timing) timing->embed_ple_ms += ms(tp0, clk::now());
        }

        auto ta0 = clk::now();
        run_gated_residual(L.attn_hc, scr_h_.data(), h_in, inj);
        if (!L.is_full_attn) {
            run_gdn(L, h_in, scr_attn_out_.data());
        } else {
            run_full_attn(L, h_in, scr_attn_out_.data(), pos);
        }
        hc_combine_inplace(scr_h_.data(), scr_attn_out_.data(), inj, C, H);
        run_gated_residual(L.mlp_hc, scr_h_.data(), h_in, inj);
        auto ta1 = clk::now();
        if (timing) timing->attn_hc_ms += ms(ta0, ta1);

        run_moe(L, h_in, scr_moe_out_.data(), timing);
        hc_combine_inplace(scr_h_.data(), scr_moe_out_.data(), inj, C, H);
        auto tm1 = clk::now();
        if (timing) timing->moe_total_ms += ms(ta1, tm1);
    }

    state_.seen_tokens = pos + 1;

    // 3. Final Mixer + LM Head
    if (compute_logits) {
        auto th0 = clk::now();
        alignas(64) float h_final[2048];
        run_gated_residual(final_mixer_, scr_h_.data(), h_final, nullptr);
        run_lm_head(h_final, logits_.data());
        if (timing) timing->head_ms = ms(th0, clk::now());
    }
    if (timing) timing->total_ms = ms(t_start, clk::now());
    return logits_;
}

int Qwen4Engine::sample_next(float temperature, int top_k, uint64_t* rng_state) const {
    int V = cfg_.vocab_size;
    if (temperature <= 1e-5f) {
        int best = 0;
        float best_v = logits_[0];
        for (int i = 1; i < V; ++i) {
            if (logits_[i] > best_v) { best_v = logits_[i]; best = i; }
        }
        return best;
    }
    int k = std::max(1, std::min(top_k, V));
    std::vector<std::pair<float, int>> top(V);
    for (int i = 0; i < V; ++i) top[i] = {logits_[i], i};
    std::partial_sort(top.begin(), top.begin() + k, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) / temperature);
        sum += probs[i];
    }
    uint64_t st = rng_state ? *rng_state : 0x123456789ABCDEFULL;
    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
    if (rng_state) *rng_state = st;
    float u = static_cast<float>((st * 0x2545F4914F6CDD1DULL) >> 40) / static_cast<float>(1ULL << 24);
    float cdf = 0.0f;
    for (int i = 0; i < k; ++i) {
        cdf += probs[i] / sum;
        if (u <= cdf) return top[i].second;
    }
    return top[0].second;
}

// ============================================================================
// 1:1 40-Layer Optane O_DIRECT/io_uring + ARM64 NEON End-to-End Microbenchmark
//   Simulates exact Qwen4-35B-A3B (3.5-17.1GB) geometry & cold miss ratios!
// ============================================================================
void Qwen4Engine::run_synthetic_optane_benchmark(const std::string& optane_dir,
                                                 int num_threads,
                                                 bool fast_f16,
                                                 bool use_sdot,
                                                 const std::string& mode) {
    HeteroThreadPool pool(num_threads);
    const int H = 2048, I = 512, W = 8192, n_layers = 40;
    int cold_per_layer = (mode == "stock") ? 5 : (mode == "balanced" ? 3 : 2);
    int hot_per_layer  = 8 - cold_per_layer;

    std::string blob_path = optane_dir + "/_bench_cold_64m.bin";
    const size_t exp_bytes = 794624;
    const int n_slots_file = 80;
    {
        int wfd = ::open(blob_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        std::vector<uint8_t> chunk(exp_bytes, 0x3A);
        for (int i = 0; i < n_slots_file; ++i) {
            if (::write(wfd, chunk.data(), exp_bytes) != static_cast<ssize_t>(exp_bytes)) break;
        }
        ::fsync(wfd);
        ::close(wfd);
    }

    int fd = ::open(blob_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) throw std::runtime_error("Cannot open Optane bench blob O_DIRECT");
    uint8_t* io_buf = nullptr;
    if (::posix_memalign(reinterpret_cast<void**>(&io_buf), 4096, exp_bytes * 8) != 0) throw std::bad_alloc();
    struct io_uring ring{};
    ::io_uring_queue_init(32, &ring, 0);

    // Allocate exact-size resident buffers (1 layer reused to test pure compute + Optane I/O)
    std::vector<float> lut_rtr(4096, 0.01f), lut_lm8(256, 0.01f), lut_lm6(64, 0.01f), lut_lm5(32, 0.01f);
    std::vector<uint16_t> lut_rtr16(4096), lut_lm8_16(256), lut_lm6_16(64), lut_lm5_16(32);
    convert_f32_to_f16(lut_rtr.data(), lut_rtr16.data(), 4096);
    convert_f32_to_f16(lut_lm8.data(), lut_lm8_16.data(), 256);
    convert_f32_to_f16(lut_lm6.data(), lut_lm6_16.data(), 64);
    convert_f32_to_f16(lut_lm5.data(), lut_lm5_16.data(), 32);
    auto qlut_rtr = quantize_lut_i8(lut_rtr.data(), 4096);
    auto qlut_lm8 = quantize_lut_i8(lut_lm8.data(), 256);
    auto qlut_lm6 = quantize_lut_i8(lut_lm6.data(), 64);
    auto qlut_lm5 = quantize_lut_i8(lut_lm5.data(), 32);

    std::vector<uint8_t> lm6_qkv(8192 * 2048 * 3 / 4, 0x55);
    std::vector<uint8_t> lm6_z(4096 * 2048 * 3 / 4, 0x55);
    std::vector<uint8_t> lm6_o(2048 * 4096 * 3 / 4, 0x55);
    std::vector<uint8_t> lm8_hc(8192 * 256, 0x22);
    std::vector<uint8_t> lm8_sh(512 * 2048, 0x22);
    std::vector<uint8_t> lm5_head(248320ULL * 2048 * 5 / 8, 0x44);
    std::vector<uint16_t> scales(248320, 0x3C00);
    std::vector<uint32_t> hot_gu(1024 * 128, 0x12345678u), hot_dn(2048 * 32, 0x87654321u);
    std::vector<float> gdn_S(32 * 128 * 128, 0.0f);

    std::vector<float> x(W, 0.1f), xr(W), xrev(W), y(248320), gu(1024), mid(512), dn_r(512), dn_rev(512);
    std::vector<uint16_t> xf16(W), xrev16(W), dn_rev16(512);
    std::vector<int8_t> xq8(W), xrev_q8(W), dn_rev_q8(512);
    std::vector<float> xsc(W / 64 + 1), xrev_sc(W / 64 + 1), dn_rev_sc(512 / 64 + 1);
    std::vector<int8_t> signs(W, 1);

    auto run_lm = [&](const uint8_t* codes, const float* lut32, const uint16_t* lut16, const QuantLutI8& qlut,
                      const float* in_r, int m, int n, int bits, float* dst, int chunk) {
        if (use_sdot) {
            quantize_x_q8_blk64(in_r, xq8.data(), xsc.data(), n);
            pool.parallel_for(m, chunk, [&](int r0, int r1) {
                gemv_lm_sdot_rows(codes, scales.data(), qlut.table.data(), qlut.scale,
                                  xq8.data(), xsc.data(), dst, r0, r1, n, bits, false, 1.0f);
            });
        } else {
            if (fast_f16) convert_f32_to_f16(in_r, xf16.data(), n);
            pool.parallel_for(m, chunk, [&](int r0, int r1) {
                gemv_lm_rows(codes, scales.data(), lut32, lut16, in_r, xf16.data(),
                             dst, r0, r1, n, bits, fast_f16, false, 1.0f);
            });
        }
    };

    auto run_one_token = [&](double& t_dense, double& t_moe, double& t_iowait, double& t_head) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        t_dense = t_moe = t_iowait = t_head = 0.0;

        for (int li = 0; li < n_layers; ++li) {
            auto d0 = clk::now();
            for (int hc = 0; hc < 2; ++hc) {
                rht_in_f32(x.data(), signs.data(), xr.data(), W);
                run_lm(lm8_hc.data(), lut_lm8.data(), lut_lm8_16.data(), qlut_lm8, xr.data(), 256, W, 8, y.data(), 16);
                rht_in_f32(y.data(), signs.data(), xr.data(), 256);
                run_lm(lm8_hc.data(), lut_lm8.data(), lut_lm8_16.data(), qlut_lm8, xr.data(), W, 256, 8, y.data(), 128);
            }
            rht_in_f32(x.data(), signs.data(), xr.data(), H);
            run_lm(lm6_qkv.data(), lut_lm6.data(), lut_lm6_16.data(), qlut_lm6, xr.data(), 8192, H, 6, y.data(), 64);
            if ((li + 1) % 4 != 0) {
                run_lm(lm6_z.data(), lut_lm6.data(), lut_lm6_16.data(), qlut_lm6, xr.data(), 4096, H, 6, y.data(), 64);
                pool.parallel_for(32, 2, [&](int h0, int h1) {
                    float ov[128];
                    for (int h = h0; h < h1; ++h)
                        gdn_head_step_neon(gdn_S.data() + h * 16384, x.data(), x.data(), x.data(), 0.99f, 0.1f, ov, 128);
                });
            }
            rht_in_f32(y.data(), signs.data(), xr.data(), 4096);
            run_lm(lm6_o.data(), lut_lm6.data(), lut_lm6_16.data(), qlut_lm6, xr.data(), H, 4096, 6, y.data(), 32);
            auto m0 = clk::now();
            t_dense += ms(d0, m0);

            for (int c = 0; c < cold_per_layer; ++c) {
                int slot_in_file = (li * 13 + c * 17) % n_slots_file;
                struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
                ::io_uring_prep_read(sqe, fd, io_buf + c * exp_bytes, exp_bytes, slot_in_file * exp_bytes);
                ::io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(c));
            }
            if (cold_per_layer > 0) ::io_uring_submit(&ring);

            rht_in_f32(x.data(), signs.data(), xr.data(), H);
            run_lm(lm8_sh.data(), lut_lm8.data(), lut_lm8_16.data(), qlut_lm8, xr.data(), 512, H, 8, mid.data(), 32);
            run_lm(lm8_sh.data(), lut_lm8.data(), lut_lm8_16.data(), qlut_lm8, xr.data(), 512, H, 8, mid.data(), 32);
            run_lm(lm8_sh.data(), lut_lm8.data(), lut_lm8_16.data(), qlut_lm8, mid.data(), H, I, 8, y.data(), 32);

            if (use_sdot) prepare_x_rev_q8_blk64(xr.data(), xrev_q8.data(), xrev_sc.data(), H);
            else          prepare_x_rev(xr.data(), xrev.data(), fast_f16 ? xrev16.data() : nullptr, H);

            auto run_exp = [&](const uint32_t* g_c, const uint32_t* d_c) {
                if (use_sdot) {
                    pool.parallel_for(2 * I, 32, [&](int r0, int r1) {
                        gemv_rtr_sdot_rows(g_c, scales.data(), qlut_rtr.table.data(), qlut_rtr.scale,
                                           xrev_q8.data(), xrev_sc.data(), gu.data(), r0, r1, H, QuantFmt::RTR2, false, 1.0f);
                    });
                    for (int i = 0; i < I; ++i) mid[i] = silu_f32(gu[i]) * gu[I + i];
                    rht_in_f32(mid.data(), signs.data(), dn_r.data(), I);
                    prepare_x_rev_q8_blk64(dn_r.data(), dn_rev_q8.data(), dn_rev_sc.data(), I);
                    pool.parallel_for(H, 64, [&](int r0, int r1) {
                        gemv_rtr_sdot_rows(d_c, scales.data(), qlut_rtr.table.data(), qlut_rtr.scale,
                                           dn_rev_q8.data(), dn_rev_sc.data(), y.data(), r0, r1, I, QuantFmt::RTR2, true, 0.125f);
                    });
                } else {
                    pool.parallel_for(2 * I, 32, [&](int r0, int r1) {
                        gemv_rtr_rows(g_c, scales.data(), lut_rtr.data(), lut_rtr16.data(),
                                      xrev.data(), xrev16.data(), gu.data(), r0, r1, H, QuantFmt::RTR2, fast_f16, false, 1.0f);
                    });
                    for (int i = 0; i < I; ++i) mid[i] = silu_f32(gu[i]) * gu[I + i];
                    rht_in_f32(mid.data(), signs.data(), dn_r.data(), I);
                    prepare_x_rev(dn_r.data(), dn_rev.data(), fast_f16 ? dn_rev16.data() : nullptr, I);
                    pool.parallel_for(H, 64, [&](int r0, int r1) {
                        gemv_rtr_rows(d_c, scales.data(), lut_rtr.data(), lut_rtr16.data(),
                                      dn_rev.data(), dn_rev16.data(), y.data(), r0, r1, I, QuantFmt::RTR2, fast_f16, true, 0.125f);
                    });
                }
            };

            for (int h = 0; h < hot_per_layer; ++h) run_exp(hot_gu.data(), hot_dn.data());
            for (int c = 0; c < cold_per_layer; ++c) {
                auto w0 = clk::now();
                struct io_uring_cqe* cqe = nullptr;
                ::io_uring_wait_cqe(&ring, &cqe);
                int idx = static_cast<int>(::io_uring_cqe_get_data64(cqe));
                ::io_uring_cqe_seen(&ring, cqe);
                t_iowait += ms(w0, clk::now());
                const uint8_t* ptr = io_buf + idx * exp_bytes;
                run_exp(reinterpret_cast<const uint32_t*>(ptr),
                        reinterpret_cast<const uint32_t*>(ptr + 524288 + 2048));
            }
            t_moe += ms(m0, clk::now());
        }

        auto h0 = clk::now();
        rht_in_f32(x.data(), signs.data(), xr.data(), H);
        run_lm(lm5_head.data(), lut_lm5.data(), lut_lm5_16.data(), qlut_lm5, xr.data(), 248320, H, 5, y.data(), 512);
        t_head = ms(h0, clk::now());
    };

    double td, tm, tw, th;
    run_one_token(td, tm, tw, th);
    double sum_tot = 0, sum_d = 0, sum_m = 0, sum_w = 0, sum_h = 0;
    const int N_RUNS = 3;
    for (int it = 0; it < N_RUNS; ++it) {
        run_one_token(td, tm, tw, th);
        double tot = td + tm + th;
        sum_tot += tot; sum_d += td; sum_m += tm; sum_w += tw; sum_h += th;
    }
    double avg_tot = sum_tot / N_RUNS;
    double cold_mb = static_cast<double>(n_layers * cold_per_layer) * exp_bytes / 1e6;
    std::printf("[SYNTH 40L %s | threads=%d | sdot=%d fast_f16=%d | cold=%d/L (%.1f MB/tok)]\n",
                mode.c_str(), num_threads, use_sdot ? 1 : 0, fast_f16 ? 1 : 0, cold_per_layer, cold_mb);
    std::printf("  Total: %.1f ms/tok (%.2f tok/s) | Dense+GDN: %.1f ms | MoE: %.1f ms (exposed Optane wait: %.1f ms) | LMHead(248K): %.1f ms\n",
                avg_tot, 1000.0 / avg_tot, sum_d / N_RUNS, sum_m / N_RUNS, sum_w / N_RUNS, sum_h / N_RUNS);

    ::io_uring_queue_exit(&ring);
    std::free(io_buf);
    ::close(fd);
    ::unlink(blob_path.c_str());
}

}  // namespace lamq
