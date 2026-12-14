// HakuEngine: Host C ABI + Dynamic CUDA Driver Launcher + OpenMP CPU Backend + JAX XLA FFI
// Zero compile/link conflict across CUDA 12.x (JAX) and CUDA 13.x (PyTorch).

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fstream>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Third-party jaxlib headers emit -Wattributes / -Wreturn-type noise under g++; keep our own TU warning-clean.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#pragma GCC diagnostic ignored "-Wreturn-type"
#include "xla/ffi/api/ffi.h"
#pragma GCC diagnostic pop

#include "haku_types.h"
#include "haku_shanten_yaku.h"
#include "haku_logic.h"
#include "haku_observe_v7.h"
#include "haku_exact_math.h"

using namespace haku;

namespace {

// -----------------------------------------------------------------------------
// Minimal Dynamic CUDA Driver API (libcuda.so.1)
// -----------------------------------------------------------------------------
using CUresult = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;

struct CudaDriverAPI {
    void* handle = nullptr;
    bool ok = false;

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetLimit)(size_t*, int) = nullptr;
    CUresult (*cuCtxSetLimit)(int, size_t) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**) = nullptr;

    bool init() {
        if (ok) return true;
        handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
        if (!handle) return false;
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, name));
            return fn != nullptr;
        };
        ok = load(cuInit, "cuInit") &&
             load(cuCtxGetCurrent, "cuCtxGetCurrent") &&
             load(cuCtxGetLimit, "cuCtxGetLimit") &&
             load(cuCtxSetLimit, "cuCtxSetLimit") &&
             load(cuMemAlloc_v2, "cuMemAlloc_v2") &&
             load(cuMemFree_v2, "cuMemFree_v2") &&
             load(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") &&
             load(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2") &&
             load(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2") &&
             load(cuModuleLoadData, "cuModuleLoadData") &&
             load(cuModuleGetFunction, "cuModuleGetFunction") &&
             load(cuLaunchKernel, "cuLaunchKernel");
        if (ok) cuInit(0);
        return ok;
    }
};

static std::mutex g_mtx;
static CudaDriverAPI g_cu;

// Host LUT storage
static std::vector<uint32_t> g_host_shanten;
static std::vector<uint32_t> g_host_hand;
static std::vector<uint32_t> g_host_yaku;
static HakuLUTs g_host_luts{nullptr, nullptr, nullptr};
static bool g_host_luts_ready = false;

// Device LUT + Cubin module (associated with current active CUcontext)
static std::vector<uint8_t> g_cubin_bytes;
static CUcontext g_gpu_ctx = nullptr;
static CUmodule g_gpu_mod = nullptr;
static CUdeviceptr g_d_shanten = 0;
static CUdeviceptr g_d_hand = 0;
static CUdeviceptr g_d_yaku = 0;
static HakuLUTs g_gpu_luts{nullptr, nullptr, nullptr};

static CUfunction g_fn_reset = nullptr;
static CUfunction g_fn_obs_f32 = nullptr;
static CUfunction g_fn_obs_f16 = nullptr;
static CUfunction g_fn_step_only = nullptr;
static CUfunction g_fn_step_obs_f32 = nullptr;
static CUfunction g_fn_step_obs_f16 = nullptr;
static CUfunction g_fn_rollout = nullptr;
static CUfunction g_fn_reset_ctx = nullptr;
static CUfunction g_fn_extract_ctx = nullptr;
static CUfunction g_fn_math_f32 = nullptr;
static CUfunction g_fn_math_f16 = nullptr;
static CUfunction g_fn_crn_rollout = nullptr;

static constexpr size_t N_SHANTEN_U32 = 2031250;
static constexpr size_t N_HAND_U32 = 61036;
static constexpr size_t N_YAKU_U32 = 1953125 * 3;

bool ensure_gpu_ready_locked() {
    if (!g_host_luts_ready || g_cubin_bytes.empty()) return false;
    if (!g_cu.init()) return false;
    CUcontext cur_ctx = nullptr;
    if (g_cu.cuCtxGetCurrent(&cur_ctx) != 0 || cur_ctx == nullptr) return false;
    if (cur_ctx == g_gpu_ctx && g_gpu_mod != nullptr) return true;

    // Upload LUTs & load cubin into this CUDA context
    if (g_cu.cuMemAlloc_v2(&g_d_shanten, N_SHANTEN_U32 * sizeof(uint32_t)) != 0) return false;
    if (g_cu.cuMemAlloc_v2(&g_d_hand, N_HAND_U32 * sizeof(uint32_t)) != 0) return false;
    if (g_cu.cuMemAlloc_v2(&g_d_yaku, N_YAKU_U32 * sizeof(uint32_t)) != 0) return false;

    if (g_cu.cuMemcpyHtoD_v2(g_d_shanten, g_host_shanten.data(), N_SHANTEN_U32 * sizeof(uint32_t)) != 0) return false;
    if (g_cu.cuMemcpyHtoD_v2(g_d_hand, g_host_hand.data(), N_HAND_U32 * sizeof(uint32_t)) != 0) return false;
    if (g_cu.cuMemcpyHtoD_v2(g_d_yaku, g_host_yaku.data(), N_YAKU_U32 * sizeof(uint32_t)) != 0) return false;

    g_gpu_luts.shanten_packed = reinterpret_cast<const uint32_t*>(g_d_shanten);
    g_gpu_luts.hand_cache = reinterpret_cast<const uint32_t*>(g_d_hand);
    g_gpu_luts.yaku_cache = reinterpret_cast<const uint32_t*>(g_d_yaku);

    if (g_cu.cuModuleLoadData(&g_gpu_mod, g_cubin_bytes.data()) != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_reset, g_gpu_mod, "haku_reset_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_obs_f32, g_gpu_mod, "haku_observe_v7_f32_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_obs_f16, g_gpu_mod, "haku_observe_v7_f16_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_step_only, g_gpu_mod, "haku_step_only_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_step_obs_f32, g_gpu_mod, "haku_step_and_observe_v7_f32_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_step_obs_f16, g_gpu_mod, "haku_step_and_observe_v7_f16_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_rollout, g_gpu_mod, "haku_parallel_rollout_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_reset_ctx, g_gpu_mod, "haku_reset_with_context_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_extract_ctx, g_gpu_mod, "haku_extract_context_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_math_f32, g_gpu_mod, "haku_exact_math_from_obs_v7_f32_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_math_f16, g_gpu_mod, "haku_exact_math_from_obs_v7_f16_kernel") != 0) return false;
    if (g_cu.cuModuleGetFunction(&g_fn_crn_rollout, g_gpu_mod, "haku_crn_rollout_kernel") != 0) return false;

    size_t cur_stack = 0;
    if (g_cu.cuCtxGetLimit(&cur_stack, /*CU_LIMIT_STACK_SIZE=*/0x00) == 0 && cur_stack < 8192) {
        g_cu.cuCtxSetLimit(/*CU_LIMIT_STACK_SIZE=*/0x00, 8192);
    }

    g_gpu_ctx = cur_ctx;
    return true;
}

inline bool ensure_gpu_ready() {
    // Fast lock-free check when context hasn't changed
    CUcontext cur_ctx = nullptr;
    if (g_gpu_mod != nullptr && g_cu.ok && g_cu.cuCtxGetCurrent(&cur_ctx) == 0 && cur_ctx == g_gpu_ctx) {
        return true;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    return ensure_gpu_ready_locked();
}

inline void unpack_mask_host(const Mask87& m, uint8_t* out87, const Mask87* blk = nullptr) {
    Mask87 eff = (blk != nullptr) ? (m & (~(*blk))) : m;
    for (int a = 0; a < 64; ++a) out87[a] = (uint8_t)((eff.lo >> a) & 1ULL);
    for (int a = 64; a < 87; ++a) out87[a] = (uint8_t)((eff.hi >> (a - 64)) & 1u);
}

} // namespace

// =============================================================================
// Thin C ABI (CPU & GPU)
// =============================================================================
extern "C" {

size_t haku_sizeof_table_state() { return sizeof(TableState); }
size_t haku_sizeof_rule_config() { return sizeof(RuleConfig); }

void haku_default_rule_config(RuleConfig* out_cfg, int round_mode, int round_end) {
    *out_cfg = RuleConfig::mahjax_red_4p((uint8_t)round_mode, (uint8_t)round_end);
}

int haku_init_assets(const char* luts_bin_path, const char* cubin_path) {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (!g_host_luts_ready) {
        std::ifstream f(luts_bin_path, std::ios::binary);
        if (!f) return -1;
        uint32_t magic = 0, ver = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&ver), 4);
        if (magic != 0x554B4148u || ver != 1u) return -2; // "HAKU" v1

        g_host_shanten.resize(N_SHANTEN_U32);
        g_host_hand.resize(N_HAND_U32);
        g_host_yaku.resize(N_YAKU_U32);
        f.read(reinterpret_cast<char*>(g_host_shanten.data()), N_SHANTEN_U32 * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(g_host_hand.data()), N_HAND_U32 * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(g_host_yaku.data()), N_YAKU_U32 * sizeof(uint32_t));
        if (!f) return -3;

        g_host_luts.shanten_packed = g_host_shanten.data();
        g_host_luts.hand_cache = g_host_hand.data();
        g_host_luts.yaku_cache = g_host_yaku.data();
        g_host_luts_ready = true;
    }

    if (cubin_path != nullptr && cubin_path[0] != '\0' && g_cubin_bytes.empty()) {
        std::ifstream cf(cubin_path, std::ios::binary | std::ios::ate);
        if (!cf) return -4;
        std::streamsize sz = cf.tellg();
        cf.seekg(0, std::ios::beg);
        g_cubin_bytes.resize((size_t)sz);
        if (!cf.read(reinterpret_cast<char*>(g_cubin_bytes.data()), sz)) return -5;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// OpenMP Multi-Core CPU Functions
// -----------------------------------------------------------------------------
void haku_cpu_reset(int num_envs, const RuleConfig* cfg, TableState* states, const uint64_t* seeds) {
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        uint64_t sd = seeds ? seeds[b] : (0x20261213ULL + (uint64_t)b * 0x9E3779B97F4A7C15ULL);
        reset_table(g_host_luts, states[b], *cfg, sd);
    }
}

void haku_cpu_reset_from_decks(
    int num_envs,
    const RuleConfig* cfg,
    TableState* states,
    const int8_t* dealers,
    const int8_t* decks136
) {
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        reset_table_from_deck(g_host_luts, states[b], *cfg, dealers[b], decks136 + b * 136, (uint64_t)(b + 1));
    }
}

void haku_cpu_inject_next_decks(int num_envs, TableState* states, const int8_t* decks136) {
    for (int b = 0; b < num_envs; ++b) {
        states[b].has_injected_next_deck = 1;
        memcpy(states[b].injected_next_deck, decks136 + b * 136, 136);
    }
}

void haku_cpu_step(
    int num_envs,
    const RuleConfig* cfg,
    int skip_forced,
    int auto_reset_after,
    TableState* states,
    const int32_t* actions,
    float* rewards_out,
    uint8_t* done_out,
    uint8_t* legal_mask_out,
    int8_t* cur_player_out
) {
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        TableState& st = states[b];
        float rew[4];
        if (skip_forced) {
            step_skip_forced_table(g_host_luts, st, *cfg, actions[b], rew, 16);
        } else {
            step_table(g_host_luts, st, *cfg, actions[b]);
            for (int p = 0; p < 4; ++p) rew[p] = st.rewards[p];
        }
        uint8_t term = st.terminated;
        if (rewards_out) {
            for (int p = 0; p < 4; ++p) rewards_out[b * 4 + p] = rew[p];
        }
        if (done_out) done_out[b] = term;

        if (term && auto_reset_after) {
            uint64_t next_sd = splitmix64_next(st.rng_state);
            reset_table(g_host_luts, st, *cfg, next_sd);
            if (skip_forced) {
                for (int i = 0; i < 16 && !st.terminated && st.legal_mask.popcount() == 1; ++i) {
                    step_table(g_host_luts, st, *cfg, st.legal_mask.first_action());
                }
            }
        }
        if (legal_mask_out) unpack_mask_host(st.legal_mask, legal_mask_out + (size_t)b * 87);
        if (cur_player_out) cur_player_out[b] = st.current_player;
    }
}

void haku_cpu_observe_v7(
    int num_envs,
    int guard_mode,
    const TableState* states,
    float* tile_feat,
    float* glob_feat,
    float* tok_feat,
    int32_t* tok_tile_id,
    float* tok_valid,
    float* priv_feat,
    uint8_t* legal_mask,
    int8_t* cur_player,
    uint8_t* terminated,
    int32_t* cs_cur_out,
    int32_t* cs_after5_out,
    uint8_t* cs_legal5_out
) {
    bool want_cs = (guard_mode > 0) || (cs_cur_out != nullptr);
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        CallShantenOut cs{};
        observe_v7_table<float>(
            g_host_luts, states[b],
            tile_feat + (size_t)b * (34 * 63),
            glob_feat + (size_t)b * 76,
            want_cs ? &cs : nullptr);

        if (tok_feat && tok_tile_id && tok_valid) {
            observe_river_tokens_table<float>(
                states[b],
                tok_feat + (size_t)b * (96 * 31),
                tok_tile_id + (size_t)b * 96,
                tok_valid + (size_t)b * 96);
        }
        if (priv_feat) {
            observe_privileged_table<float>(states[b], priv_feat + (size_t)b * 244);
        }
        if (legal_mask) {
            if (guard_mode > 0) {
                Mask87 blk = compute_call_guard_blocked(states[b], cs, guard_mode);
                unpack_mask_host(states[b].legal_mask, legal_mask + (size_t)b * 87, &blk);
            } else {
                unpack_mask_host(states[b].legal_mask, legal_mask + (size_t)b * 87, nullptr);
            }
        }
        if (cur_player) cur_player[b] = states[b].current_player;
        if (terminated) terminated[b] = states[b].terminated;
        if (cs_cur_out) cs_cur_out[b] = cs.cur_sh;
        if (cs_after5_out) {
            for (int k = 0; k < 5; ++k) cs_after5_out[b * 5 + k] = cs.after_sh[k];
        }
        if (cs_legal5_out) {
            for (int k = 0; k < 5; ++k) cs_legal5_out[b * 5 + k] = cs.legal[k];
        }
    }
}

// -----------------------------------------------------------------------------
// Single-Round Context Injection / Extraction (CPU)
// -----------------------------------------------------------------------------
// seeds [B] u64 (nullable), scores_rel [B,4] i32 (dealer-relative), round_idx/honba/kyotaku [B] i32,
// reset_mask [B] u8 (nullable -> all). Tables with reset_mask[b] == 0 are left untouched.
void haku_cpu_reset_with_context(
    int num_envs,
    const RuleConfig* cfg,
    int skip_forced,
    TableState* states,
    const uint64_t* seeds,
    const int32_t* scores_rel,
    const int32_t* round_idx,
    const int32_t* honba,
    const int32_t* kyotaku,
    const uint8_t* reset_mask
) {
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        if (reset_mask != nullptr && reset_mask[b] == 0) continue;
        uint64_t sd = seeds ? seeds[b] : (0x20261213ULL + (uint64_t)b * 0x9E3779B97F4A7C15ULL);
        reset_table(g_host_luts, states[b], *cfg, sd);
        apply_single_round_context(states[b], scores_rel + (size_t)b * 4, round_idx[b], honba[b], kyotaku[b]);
        if (skip_forced) skip_forced_after_reset(g_host_luts, states[b], *cfg, 16);
    }
}

// Deterministic-deck twin (parity tests vs Mahjax): dealers [B] i8, decks136 [B,136] i8.
void haku_cpu_reset_from_decks_with_context(
    int num_envs,
    const RuleConfig* cfg,
    int skip_forced,
    TableState* states,
    const int8_t* dealers,
    const int8_t* decks136,
    const int32_t* scores_rel,
    const int32_t* round_idx,
    const int32_t* honba,
    const int32_t* kyotaku,
    const uint8_t* reset_mask
) {
    #pragma omp parallel for if(num_envs >= 16) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        if (reset_mask != nullptr && reset_mask[b] == 0) continue;
        reset_table_from_deck(g_host_luts, states[b], *cfg, dealers[b], decks136 + (size_t)b * 136, (uint64_t)(b + 1));
        apply_single_round_context(states[b], scores_rel + (size_t)b * 4, round_idx[b], honba[b], kyotaku[b]);
        if (skip_forced) skip_forced_after_reset(g_host_luts, states[b], *cfg, 16);
    }
}

// ctx_out [B,12] f32 == phase2_ab_trainer.ctx_of(state)
void haku_cpu_extract_context(int num_envs, const TableState* states, float* ctx_out) {
    #pragma omp parallel for if(num_envs >= 256) schedule(static)
    for (int b = 0; b < num_envs; ++b) write_context_f32(states[b], ctx_out + (size_t)b * 12);
}

// phi_after inputs: next_ctx [B,12] f32, final_score [B,4] f32, game_end [B] u8 (all nullable)
void haku_cpu_extract_phi_inputs(
    int num_envs, const TableState* states, float* next_ctx_out, float* final_score_out, uint8_t* game_end_out
) {
    #pragma omp parallel for if(num_envs >= 256) schedule(static)
    for (int b = 0; b < num_envs; ++b) {
        write_phi_inputs_f32(
            states[b],
            next_ctx_out ? next_ctx_out + (size_t)b * 12 : nullptr,
            final_score_out ? final_score_out + (size_t)b * 4 : nullptr,
            game_end_out ? game_end_out + b : nullptr);
    }
}

// -----------------------------------------------------------------------------
// GPU CUDA Functions (Stream & CUDAGraph Compatible)
// -----------------------------------------------------------------------------
static constexpr unsigned int BLOCK_THREADS = 128;
// One env per thread and no shared memory / __syncthreads in the env kernels, so the CTA size is free.
// The step/observe kernels are register-heavy and latency-bound: at small batches 128-thread CTAs leave most SMs
// idle (B=512 -> 4 CTAs -> 4 of 80 SMs on an RTX 3080 Ti). One warp per CTA up to 2048 envs spreads the work
// over up to 64 SMs; above that 128-thread CTAs already fill the device.
static constexpr unsigned int SMALL_BATCH_BLOCK_THREADS = 32;
static constexpr int SMALL_BATCH_MAX_ENVS = 2048;
static inline unsigned int env_block_threads(int num_envs) {
    return num_envs <= SMALL_BATCH_MAX_ENVS ? SMALL_BATCH_BLOCK_THREADS : BLOCK_THREADS;
}

int haku_gpu_reset(int num_envs, const RuleConfig* cfg, void* d_states, const void* d_seeds, void* stream) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {&num_envs, &l, &c, &d_states, const_cast<void**>(&d_seeds)};
    unsigned int grid = ((unsigned int)num_envs + BLOCK_THREADS - 1u) / BLOCK_THREADS;
    return (int)g_cu.cuLaunchKernel(g_fn_reset, grid, 1, 1, BLOCK_THREADS, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_observe_v7(
    int num_envs,
    int use_fp16,
    int guard_mode,
    const void* d_states,
    void* d_tile_feat,
    void* d_glob_feat,
    void* d_tok_feat,
    void* d_tok_tile_id,
    void* d_tok_valid,
    void* d_priv_feat,
    void* d_legal_mask,
    void* d_cur_player,
    void* d_terminated,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_envs, &l, &guard_mode, const_cast<void**>(&d_states),
        &d_tile_feat, &d_glob_feat, &d_tok_feat, &d_tok_tile_id, &d_tok_valid,
        &d_priv_feat, &d_legal_mask, &d_cur_player, &d_terminated
    };
    const unsigned int bt = env_block_threads(num_envs);
    unsigned int grid = ((unsigned int)num_envs + bt - 1u) / bt;
    CUfunction fn = use_fp16 ? g_fn_obs_f16 : g_fn_obs_f32;
    return (int)g_cu.cuLaunchKernel(fn, grid, 1, 1, bt, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_step_only(
    int num_envs,
    const RuleConfig* cfg,
    int skip_forced,
    int auto_reset_after,
    void* d_states,
    const void* d_actions,
    void* d_rewards_out,
    void* d_done_out,
    void* d_legal_mask_out,
    void* d_cur_player_out,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_envs, &l, &c, &skip_forced, &auto_reset_after,
        &d_states, const_cast<void**>(&d_actions),
        &d_rewards_out, &d_done_out, &d_legal_mask_out, &d_cur_player_out
    };
    const unsigned int bt = env_block_threads(num_envs);
    unsigned int grid = ((unsigned int)num_envs + bt - 1u) / bt;
    return (int)g_cu.cuLaunchKernel(g_fn_step_only, grid, 1, 1, bt, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_step_and_observe_v7(
    int num_envs,
    int use_fp16,
    const RuleConfig* cfg,
    int skip_forced,
    int auto_reset_after,
    int guard_mode,
    void* d_states,
    const void* d_actions,
    void* d_rewards_out,
    void* d_done_out,
    void* d_tile_feat,
    void* d_glob_feat,
    void* d_tok_feat,
    void* d_tok_tile_id,
    void* d_tok_valid,
    void* d_priv_feat,
    void* d_legal_mask,
    void* d_cur_player,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_envs, &l, &c, &skip_forced, &auto_reset_after, &guard_mode,
        &d_states, const_cast<void**>(&d_actions),
        &d_rewards_out, &d_done_out,
        &d_tile_feat, &d_glob_feat, &d_tok_feat, &d_tok_tile_id, &d_tok_valid,
        &d_priv_feat, &d_legal_mask, &d_cur_player
    };
    const unsigned int bt = env_block_threads(num_envs);
    unsigned int grid = ((unsigned int)num_envs + bt - 1u) / bt;
    CUfunction fn = use_fp16 ? g_fn_step_obs_f16 : g_fn_step_obs_f32;
    return (int)g_cu.cuLaunchKernel(fn, grid, 1, 1, bt, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_parallel_rollout(
    int num_roots,
    int branches_per_root,
    int max_steps,
    int stop_on_round_end,
    const RuleConfig* cfg,
    const void* d_root_states,
    const void* d_first_actions,
    void* d_cum_rewards_out,
    void* d_steps_taken_out,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_roots, &branches_per_root, &max_steps, &stop_on_round_end,
        &l, &c, const_cast<void**>(&d_root_states), const_cast<void**>(&d_first_actions),
        &d_cum_rewards_out, &d_steps_taken_out
    };
    int total = num_roots * branches_per_root;
    unsigned int grid = ((unsigned int)total + BLOCK_THREADS - 1u) / BLOCK_THREADS;
    return (int)g_cu.cuLaunchKernel(g_fn_rollout, grid, 1, 1, BLOCK_THREADS, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_reset_with_context(
    int num_envs,
    const RuleConfig* cfg,
    int skip_forced,
    void* d_states,
    const void* d_seeds,
    const void* d_scores_rel,
    const void* d_round_idx,
    const void* d_honba,
    const void* d_kyotaku,
    const void* d_reset_mask,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_envs, &l, &c, &skip_forced, &d_states,
        const_cast<void**>(&d_seeds), const_cast<void**>(&d_scores_rel), const_cast<void**>(&d_round_idx),
        const_cast<void**>(&d_honba), const_cast<void**>(&d_kyotaku), const_cast<void**>(&d_reset_mask)
    };
    unsigned int grid = ((unsigned int)num_envs + BLOCK_THREADS - 1u) / BLOCK_THREADS;
    return (int)g_cu.cuLaunchKernel(g_fn_reset_ctx, grid, 1, 1, BLOCK_THREADS, 1, 1, 0, stream, args, nullptr);
}

static int launch_extract_context(
    int num_envs, const void* d_states, void* d_ctx, void* d_next_ctx, void* d_final_score, void* d_game_end, void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    void* args[] = {&num_envs, const_cast<void**>(&d_states), &d_ctx, &d_next_ctx, &d_final_score, &d_game_end};
    unsigned int grid = ((unsigned int)num_envs + BLOCK_THREADS - 1u) / BLOCK_THREADS;
    return (int)g_cu.cuLaunchKernel(g_fn_extract_ctx, grid, 1, 1, BLOCK_THREADS, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_extract_context(int num_envs, const void* d_states, void* d_ctx_out, void* stream) {
    return launch_extract_context(num_envs, d_states, d_ctx_out, nullptr, nullptr, nullptr, stream);
}

int haku_gpu_extract_phi_inputs(
    int num_envs, const void* d_states, void* d_next_ctx_out, void* d_final_score_out, void* d_game_end_out, void* stream
) {
    return launch_extract_context(num_envs, d_states, nullptr, d_next_ctx_out, d_final_score_out, d_game_end_out, stream);
}

// -----------------------------------------------------------------------------
// HakuSolver v8: Exact Math DP + Shared-World CRN Rollouts + Consistent World Sampler
// -----------------------------------------------------------------------------
void haku_cpu_exact_math_from_obs_v7(
    int batch_size,
    const float* tile_feat,      // [B, 34, 63]
    const float* glob_feat,      // [B, 76]
    const uint8_t* legal_mask,   // [B, 87]
    float* out_tile_math,        // [B, 34, 16]
    float* out_glob_math         // [B, 36]
) {
    #pragma omp parallel for if(batch_size >= 16) schedule(static)
    for (int b = 0; b < batch_size; ++b) {
        compute_exact_math_from_obs_v7_one<float>(
            g_host_luts,
            tile_feat + (size_t)b * (34 * OBS_V7_TILE_CH),
            glob_feat + (size_t)b * OBS_V7_GLOB_DIM,
            legal_mask + (size_t)b * 87,
            out_tile_math + (size_t)b * (34 * EXACT_MATH_TILE_CH),
            out_glob_math + (size_t)b * EXACT_MATH_GLOB_DIM);
    }
}

int haku_gpu_exact_math_from_obs_v7(
    int batch_size,
    int use_fp16,
    const void* d_tile_feat,
    const void* d_glob_feat,
    const void* d_legal_mask,
    void* d_out_tile_math,
    void* d_out_glob_math,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &batch_size, &l,
        const_cast<void**>(&d_tile_feat),
        const_cast<void**>(&d_glob_feat),
        const_cast<void**>(&d_legal_mask),
        &d_out_tile_math, &d_out_glob_math
    };
    const unsigned int bt = env_block_threads(batch_size);
    unsigned int grid = ((unsigned int)batch_size + bt - 1u) / bt;
    CUfunction fn = use_fp16 ? g_fn_math_f16 : g_fn_math_f32;
    return (int)g_cu.cuLaunchKernel(fn, grid, 1, 1, bt, 1, 1, 0, stream, args, nullptr);
}

int haku_gpu_crn_rollout(
    int num_roots,
    int num_candidates,
    int num_worlds,
    int max_steps,
    int stop_on_round_end,
    const RuleConfig* cfg,
    const void* d_root_states,
    const void* d_candidate_actions,
    void* d_cum_rewards_out,
    void* d_steps_taken_out,
    void* d_next_ctx_out,
    void* d_final_score_out,
    void* d_game_end_out,
    void* stream
) {
    if (!ensure_gpu_ready()) return -10;
    RuleConfig c = *cfg;
    HakuLUTs l = g_gpu_luts;
    void* args[] = {
        &num_roots, &num_candidates, &num_worlds, &max_steps, &stop_on_round_end,
        &l, &c,
        const_cast<void**>(&d_root_states),
        const_cast<void**>(&d_candidate_actions),
        &d_cum_rewards_out, &d_steps_taken_out,
        &d_next_ctx_out, &d_final_score_out, &d_game_end_out
    };
    int total = num_roots * num_candidates * num_worlds;
    const unsigned int bt = env_block_threads(total);
    unsigned int grid = ((unsigned int)total + bt - 1u) / bt;
    return (int)g_cu.cuLaunchKernel(g_fn_crn_rollout, grid, 1, 1, bt, 1, 1, 0, stream, args, nullptr);
}

void haku_cpu_sample_consistent_worlds(
    const TableState* public_table_state,
    const float* opp_tile_log_odds, // [3, 34] (nullable)
    int num_worlds,
    uint64_t rng_seed,
    const RuleConfig* cfg,
    TableState* out_determinized_states
) {
    float opp_weights[3 * 34];
    const int cp = public_table_state->current_player;
    const int opps[3] = {(cp + 1) & 3, (cp + 2) & 3, (cp + 3) & 3};
    for (int r = 0; r < 3; ++r) {
        int op = opps[r];
        for (int t = 0; t < 34; ++t) {
            float lo = (opp_tile_log_odds != nullptr) ? opp_tile_log_odds[r * 34 + t] : 0.0f;
            if (lo < -6.0f) lo = -6.0f;
            if (lo > 6.0f) lo = 6.0f;
            if (((public_table_state->genbutsu_bits[op] >> t) & 1ULL) != 0ULL && opp_tile_log_odds == nullptr) {
                lo -= 0.45f;
            }
            opp_weights[r * 34 + t] = expf(lo);
        }
    }

    #pragma omp parallel for if(num_worlds >= 16) schedule(static)
    for (int m = 0; m < num_worlds; ++m) {
        uint64_t sd = rng_seed ^ ((uint64_t)(m + 1) * 0x9E3779B97F4A7C15ULL);
        sample_consistent_world_one(
            g_host_luts, *cfg, *public_table_state, opp_weights, sd, out_determinized_states[m]);
    }
}

void haku_cpu_crn_evaluate_candidates(
    int num_worlds,
    int num_candidates,
    const int32_t* candidate_acts,          // [K]
    int horizon_steps,
    int stop_on_round_end,
    const RuleConfig* cfg,
    const TableState* determinized_states,  // [M]
    float* out_cum_rewards_4,               // [K, M, 4]
    float* out_next_ctx_12,                 // [K, M, 12] (nullable)
    float* out_final_score_4,               // [K, M, 4]  (nullable)
    uint8_t* out_game_end_1                 // [K, M]     (nullable)
) {
    int total = num_candidates * num_worlds;
    RuleConfig local_cfg = *cfg;
    if (stop_on_round_end) {
        local_cfg.round_mode = 0;
        local_cfg.round_end = 0;
    }

    #pragma omp parallel for if(total >= 16) schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        int k = idx / num_worlds;
        int m = idx - k * num_worlds;
        TableState st = determinized_states[m];
        int8_t start_round = st.round;
        int32_t start_honba = st.honba;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int first_act = candidate_acts[k];

        for (int s = 0; s < horizon_steps && !st.terminated; ++s) {
            int act = (s == 0 && first_act >= 0 && st.legal_mask.get(first_act))
                ? first_act
                : select_fast_rollout_action(g_host_luts, st);
            step_table(g_host_luts, st, local_cfg, act);
            for (int p = 0; p < 4; ++p) acc[p] += st.rewards[p];
            if (stop_on_round_end && (st.round != start_round || st.honba != start_honba || st.terminated)) {
                break;
            }
        }
        for (int p = 0; p < 4; ++p) out_cum_rewards_4[(size_t)idx * 4 + p] = acc[p];

        if (out_next_ctx_12 != nullptr || out_final_score_4 != nullptr || out_game_end_1 != nullptr) {
            float* nc_ptr = out_next_ctx_12 ? (out_next_ctx_12 + (size_t)idx * 12) : nullptr;
            float* fs_ptr = out_final_score_4 ? (out_final_score_4 + (size_t)idx * 4) : nullptr;
            uint8_t* ge_ptr = out_game_end_1 ? (out_game_end_1 + idx) : nullptr;
            if (st.terminated) {
                if (cfg->round_mode == 0 || stop_on_round_end) {
                    write_phi_inputs_f32(st, nc_ptr, fs_ptr, ge_ptr);
                } else {
                    if (nc_ptr) write_context_f32(st, nc_ptr);
                    if (fs_ptr) { for (int p = 0; p < 4; ++p) fs_ptr[p] = (float)st.score[p]; }
                    if (ge_ptr) *ge_ptr = 1;
                }
            } else {
                if (nc_ptr) write_context_f32(st, nc_ptr);
                if (fs_ptr) {
                    int32_t fs[4];
                    compute_final_score(st, fs);
                    for (int p = 0; p < 4; ++p) fs_ptr[p] = (float)fs[p];
                }
                if (ge_ptr) *ge_ptr = 0;
            }
        }
    }
}

void haku_cpu_reconstruct_public_tables(
    int batch_size,
    const RuleConfig* cfg,
    const int8_t* current_player,       // [B]
    const uint8_t* legal_mask87,        // [B, 87]
    const int8_t* own_hwr37,            // [B, 37]
    const uint16_t* melds_4x4,          // [B, 4, 4]
    const int8_t* meld_counts4,         // [B, 4]
    const uint16_t* river_4x24,         // [B, 4, 24]
    const int8_t* discard_counts4,      // [B, 4]
    const uint8_t* riichi4,             // [B, 4]
    const uint8_t* riichi_declared4,    // [B, 4]
    const uint8_t* ippatsu4,            // [B, 4]
    const uint8_t* is_hand_concealed4,  // [B, 4]
    const uint8_t* furiten_by_discard4, // [B, 4]
    const uint8_t* furiten_by_pass4,    // [B, 4]
    const int8_t* action_history_3x200, // [B, 3, 200]
    const int32_t* round_step,          // [B]
    const int8_t* round_idx,            // [B]
    const int32_t* honba,               // [B]
    const int8_t* kyotaku,              // [B]
    const int8_t* dealer,               // [B]
    const int8_t* seat_wind4,           // [B, 4]
    const int32_t* score4,              // [B, 4]
    const int32_t* next_deck_ix_in,     // [B]
    const int8_t* last_deck_ix_in,      // [B]
    const int8_t* last_draw,            // [B]
    const int8_t* last_player,          // [B]
    const int8_t* target,               // [B]
    const int8_t* dora_indicators5,     // [B, 5]
    TableState* out_public_states       // [B]
) {
    #pragma omp parallel for if(batch_size >= 16) schedule(static)
    for (int b = 0; b < batch_size; ++b) {
        reconstruct_public_table_from_tracker_one(
            g_host_luts, *cfg,
            current_player[b],
            legal_mask87 + (size_t)b * 87,
            own_hwr37 + (size_t)b * 37,
            melds_4x4 + (size_t)b * 16,
            meld_counts4 + (size_t)b * 4,
            river_4x24 + (size_t)b * 96,
            discard_counts4 + (size_t)b * 4,
            riichi4 + (size_t)b * 4,
            riichi_declared4 + (size_t)b * 4,
            ippatsu4 + (size_t)b * 4,
            is_hand_concealed4 + (size_t)b * 4,
            furiten_by_discard4 + (size_t)b * 4,
            furiten_by_pass4 + (size_t)b * 4,
            action_history_3x200 + (size_t)b * 600,
            round_step[b],
            round_idx[b],
            honba[b],
            kyotaku[b],
            dealer[b],
            seat_wind4 + (size_t)b * 4,
            score4 + (size_t)b * 4,
            next_deck_ix_in[b],
            last_deck_ix_in[b],
            last_draw[b],
            last_player[b],
            target[b],
            dora_indicators5 + (size_t)b * 5,
            out_public_states[b]);
    }
}

} // extern "C"

// =============================================================================
// JAX XLA FFI Zero-Copy GPU Handlers (`jax.ffi.register_ffi_target`)
// =============================================================================
namespace xf = xla::ffi;

static xf::Error jax_ffi_reset_impl(
    void* stream,
    int64_t round_mode,
    xf::Buffer<xf::DataType::U32> seeds_u32_pairs,
    xf::Result<xf::Buffer<xf::DataType::U8>> states_out
) {
    // seeds_u32_pairs has shape [B, 2] of uint32 (standard JAX PRNGKey layout = B x uint64_t in memory!)
    int num_envs = (int)(seeds_u32_pairs.element_count() / 2);
    RuleConfig cfg = RuleConfig::mahjax_red_4p((uint8_t)round_mode, 0);
    int rc = haku_gpu_reset(num_envs, &cfg, states_out->untyped_data(), seeds_u32_pairs.untyped_data(), stream);
    if (rc != 0) return xf::Error(xf::ErrorCode::kInternal, "haku_gpu_reset failed");
    return xf::Error::Success();
}

static xf::Error jax_ffi_observe_v7_impl(
    void* stream,
    int64_t guard_mode,
    xf::Buffer<xf::DataType::U8> states,
    xf::Result<xf::Buffer<xf::DataType::F32>> tile_feat,
    xf::Result<xf::Buffer<xf::DataType::F32>> glob_feat,
    xf::Result<xf::Buffer<xf::DataType::F32>> tok_feat,
    xf::Result<xf::Buffer<xf::DataType::S32>> tok_tile_id,
    xf::Result<xf::Buffer<xf::DataType::F32>> tok_valid,
    xf::Result<xf::Buffer<xf::DataType::F32>> priv_feat,
    xf::Result<xf::Buffer<xf::DataType::U8>> legal_mask,
    xf::Result<xf::Buffer<xf::DataType::S8>> cur_player,
    xf::Result<xf::Buffer<xf::DataType::U8>> terminated
) {
    int num_envs = (int)states.dimensions()[0];
    int rc = haku_gpu_observe_v7(
        num_envs, /*use_fp16=*/0, (int)guard_mode,
        states.untyped_data(),
        tile_feat->untyped_data(), glob_feat->untyped_data(),
        tok_feat->untyped_data(), tok_tile_id->untyped_data(), tok_valid->untyped_data(),
        priv_feat->untyped_data(), legal_mask->untyped_data(),
        cur_player->untyped_data(), terminated->untyped_data(),
        stream);
    if (rc != 0) return xf::Error(xf::ErrorCode::kInternal, "haku_gpu_observe_v7 failed");
    return xf::Error::Success();
}

static xf::Error jax_ffi_step_observe_v7_impl(
    void* stream,
    int64_t round_mode,
    int64_t skip_forced,
    int64_t auto_reset_after,
    int64_t guard_mode,
    xf::Buffer<xf::DataType::U8> states_in,
    xf::Buffer<xf::DataType::S32> actions,
    xf::Result<xf::Buffer<xf::DataType::U8>> states_out,
    xf::Result<xf::Buffer<xf::DataType::F32>> rewards_out,
    xf::Result<xf::Buffer<xf::DataType::U8>> done_out,
    xf::Result<xf::Buffer<xf::DataType::F32>> tile_feat,
    xf::Result<xf::Buffer<xf::DataType::F32>> glob_feat,
    xf::Result<xf::Buffer<xf::DataType::F32>> tok_feat,
    xf::Result<xf::Buffer<xf::DataType::S32>> tok_tile_id,
    xf::Result<xf::Buffer<xf::DataType::F32>> tok_valid,
    xf::Result<xf::Buffer<xf::DataType::F32>> priv_feat,
    xf::Result<xf::Buffer<xf::DataType::U8>> legal_mask,
    xf::Result<xf::Buffer<xf::DataType::S8>> cur_player
) {
    if (!ensure_gpu_ready()) return xf::Error(xf::ErrorCode::kInternal, "GPU not ready");
    int num_envs = (int)actions.element_count();
    void* d_in = states_in.untyped_data();
    void* d_out = states_out->untyped_data();
    if (d_in != d_out) {
        g_cu.cuMemcpyDtoDAsync_v2((CUdeviceptr)d_out, (CUdeviceptr)d_in, states_in.size_bytes(), stream);
    }
    RuleConfig cfg = RuleConfig::mahjax_red_4p((uint8_t)round_mode, 0);
    int rc = haku_gpu_step_and_observe_v7(
        num_envs, /*use_fp16=*/0, &cfg, (int)skip_forced, (int)auto_reset_after, (int)guard_mode,
        d_out, actions.untyped_data(),
        rewards_out->untyped_data(), done_out->untyped_data(),
        tile_feat->untyped_data(), glob_feat->untyped_data(),
        tok_feat->untyped_data(), tok_tile_id->untyped_data(), tok_valid->untyped_data(),
        priv_feat->untyped_data(), legal_mask->untyped_data(), cur_player->untyped_data(),
        stream);
    if (rc != 0) return xf::Error(xf::ErrorCode::kInternal, "haku_gpu_step_and_observe_v7 failed");
    return xf::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    haku_jax_ffi_reset, jax_ffi_reset_impl,
    xf::Ffi::Bind()
        .Ctx<xf::PlatformStream<void*>>()
        .Attr<int64_t>("round_mode")
        .Arg<xf::Buffer<xf::DataType::U32>>()
        .Ret<xf::Buffer<xf::DataType::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    haku_jax_ffi_observe_v7, jax_ffi_observe_v7_impl,
    xf::Ffi::Bind()
        .Ctx<xf::PlatformStream<void*>>()
        .Attr<int64_t>("guard_mode")
        .Arg<xf::Buffer<xf::DataType::U8>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::S32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::U8>>()
        .Ret<xf::Buffer<xf::DataType::S8>>()
        .Ret<xf::Buffer<xf::DataType::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    haku_jax_ffi_step_observe_v7, jax_ffi_step_observe_v7_impl,
    xf::Ffi::Bind()
        .Ctx<xf::PlatformStream<void*>>()
        .Attr<int64_t>("round_mode")
        .Attr<int64_t>("skip_forced")
        .Attr<int64_t>("auto_reset_after")
        .Attr<int64_t>("guard_mode")
        .Arg<xf::Buffer<xf::DataType::U8>>()
        .Arg<xf::Buffer<xf::DataType::S32>>()
        .Ret<xf::Buffer<xf::DataType::U8>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::U8>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::S32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::F32>>()
        .Ret<xf::Buffer<xf::DataType::U8>>()
        .Ret<xf::Buffer<xf::DataType::S8>>());
