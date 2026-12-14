// HakuEngine: Native CUDA Kernels (sm_86+)
// Compiled via clang++ --cuda-device-only + ptxas -> native SASS cubin, launched via CUDA Driver API.

#include <cuda_fp16.h>
#include "haku_types.h"
#include "haku_shanten_yaku.h"
#include "haku_logic.h"
#include "haku_observe_v7.h"
#include "haku_exact_math.h"

namespace haku {
template <>
HAKU_HD HAKU_INLINE void store_val<__half>(__half* ptr, float v) {
#ifdef __CUDA_ARCH__
    *ptr = __float2half(v);
#else
    *ptr = __float2half(v);
#endif
}

template <>
HAKU_HD HAKU_INLINE float load_obs_f32<__half>(const __half* ptr) {
    return __half2float(*ptr);
}
} // namespace haku

using namespace haku;

namespace {

HAKU_D HAKU_INLINE void unpack_legal_mask_u8(const Mask87& m, uint8_t* __restrict__ out87, const Mask87* guard_blocked = nullptr) {
    Mask87 eff = (guard_blocked != nullptr) ? (m & (~(*guard_blocked))) : m;
    uint64_t lo = eff.lo;
    uint32_t hi = eff.hi;
    #pragma unroll
    for (int a = 0; a < 64; ++a) out87[a] = (uint8_t)((lo >> a) & 1ULL);
    #pragma unroll
    for (int a = 64; a < 87; ++a) out87[a] = (uint8_t)((hi >> (a - 64)) & 1u);
}

template <typename OutT>
HAKU_D inline void emit_all_obs_for_table(
    const HakuLUTs& luts,
    const TableState& st,
    int b,
    int guard_mode,
    OutT* __restrict__ tile_feat,      // [B, 34, 63]
    OutT* __restrict__ glob_feat,      // [B, 76]
    OutT* __restrict__ tok_feat,       // [B, 96, 31] (nullable)
    int32_t* __restrict__ tok_tile_id, // [B, 96]     (nullable)
    OutT* __restrict__ tok_valid,      // [B, 96]     (nullable)
    OutT* __restrict__ priv_feat,      // [B, 244]    (nullable)
    uint8_t* __restrict__ legal_mask,  // [B, 87]
    int8_t* __restrict__ cur_player,   // [B]
    uint8_t* __restrict__ terminated   // [B]
) {
    CallShantenOut cs{};
    CallShantenOut* cs_ptr = (guard_mode > 0) ? &cs : nullptr;

    observe_v7_table<OutT>(
        luts, st,
        tile_feat + (size_t)b * (34 * OBS_V7_TILE_CH),
        glob_feat + (size_t)b * OBS_V7_GLOB_DIM,
        cs_ptr);

    if (tok_feat != nullptr && tok_tile_id != nullptr && tok_valid != nullptr) {
        observe_river_tokens_table<OutT>(
            st,
            tok_feat + (size_t)b * (RIVER_TOKENS * RIVER_TOK_DIM),
            tok_tile_id + (size_t)b * RIVER_TOKENS,
            tok_valid + (size_t)b * RIVER_TOKENS);
    }

    if (priv_feat != nullptr) {
        observe_privileged_table<OutT>(st, priv_feat + (size_t)b * PRIV_DIM);
    }

    if (legal_mask != nullptr) {
        if (guard_mode > 0) {
            Mask87 blk = compute_call_guard_blocked(st, cs, guard_mode);
            unpack_legal_mask_u8(st.legal_mask, legal_mask + (size_t)b * 87, &blk);
        } else {
            unpack_legal_mask_u8(st.legal_mask, legal_mask + (size_t)b * 87, nullptr);
        }
    }
    if (cur_player != nullptr) cur_player[b] = st.current_player;
    if (terminated != nullptr) terminated[b] = st.terminated;
}

} // namespace

extern "C" {

__global__ void haku_reset_kernel(
    int num_envs,
    HakuLUTs luts,
    RuleConfig cfg,
    TableState* __restrict__ states,
    const uint64_t* __restrict__ seeds
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;
    uint64_t sd = (seeds != nullptr) ? seeds[b] : (0x20261213ULL + (uint64_t)b * 0x9E3779B97F4A7C15ULL);
    reset_table(luts, states[b], cfg, sd);
}

// Single-round context reset (exact twin of Mahjax `init_single_ctx`); reset_mask == nullptr -> all tables.
__global__ void haku_reset_with_context_kernel(
    int num_envs,
    HakuLUTs luts,
    RuleConfig cfg,
    int skip_forced,
    TableState* __restrict__ states,
    const uint64_t* __restrict__ seeds,       // [B] (nullable -> default per-env seeds)
    const int32_t* __restrict__ scores_rel,   // [B, 4] dealer-relative, 100-pt units
    const int32_t* __restrict__ round_idx,    // [B]
    const int32_t* __restrict__ honba,        // [B]
    const int32_t* __restrict__ kyotaku,      // [B]
    const uint8_t* __restrict__ reset_mask    // [B] (nullable)
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;
    if (reset_mask != nullptr && reset_mask[b] == 0) return;
    uint64_t sd = (seeds != nullptr) ? seeds[b] : (0x20261213ULL + (uint64_t)b * 0x9E3779B97F4A7C15ULL);
    TableState& st = states[b];
    reset_table(luts, st, cfg, sd);
    int32_t sc[4] = {scores_rel[b * 4 + 0], scores_rel[b * 4 + 1], scores_rel[b * 4 + 2], scores_rel[b * 4 + 3]};
    apply_single_round_context(st, sc, round_idx[b], honba[b], kyotaku[b]);
    if (skip_forced) skip_forced_after_reset(luts, st, cfg, 16);
}

// ctx_of(state) [B, 12] and/or phi_after inputs (next_ctx [B, 12], final_score [B, 4], game_end [B]); all nullable.
__global__ void haku_extract_context_kernel(
    int num_envs,
    const TableState* __restrict__ states,
    float* __restrict__ ctx_out,
    float* __restrict__ next_ctx_out,
    float* __restrict__ final_score_out,
    uint8_t* __restrict__ game_end_out
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;
    const TableState& st = states[b];
    if (ctx_out != nullptr) write_context_f32(st, ctx_out + (size_t)b * 12);
    if (next_ctx_out != nullptr || final_score_out != nullptr || game_end_out != nullptr) {
        write_phi_inputs_f32(
            st,
            next_ctx_out != nullptr ? next_ctx_out + (size_t)b * 12 : nullptr,
            final_score_out != nullptr ? final_score_out + (size_t)b * 4 : nullptr,
            game_end_out != nullptr ? game_end_out + b : nullptr);
    }
}

__global__ void haku_observe_v7_f32_kernel(
    int num_envs,
    HakuLUTs luts,
    int guard_mode,
    const TableState* __restrict__ states,
    float* __restrict__ tile_feat,
    float* __restrict__ glob_feat,
    float* __restrict__ tok_feat,
    int32_t* __restrict__ tok_tile_id,
    float* __restrict__ tok_valid,
    float* __restrict__ priv_feat,
    uint8_t* __restrict__ legal_mask,
    int8_t* __restrict__ cur_player,
    uint8_t* __restrict__ terminated
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;
    emit_all_obs_for_table<float>(
        luts, states[b], b, guard_mode,
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, priv_feat,
        legal_mask, cur_player, terminated);
}

__global__ void haku_observe_v7_f16_kernel(
    int num_envs,
    HakuLUTs luts,
    int guard_mode,
    const TableState* __restrict__ states,
    __half* __restrict__ tile_feat,
    __half* __restrict__ glob_feat,
    __half* __restrict__ tok_feat,
    int32_t* __restrict__ tok_tile_id,
    __half* __restrict__ tok_valid,
    __half* __restrict__ priv_feat,
    uint8_t* __restrict__ legal_mask,
    int8_t* __restrict__ cur_player,
    uint8_t* __restrict__ terminated
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;
    emit_all_obs_for_table<__half>(
        luts, states[b], b, guard_mode,
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, priv_feat,
        legal_mask, cur_player, terminated);
}

__global__ void haku_step_only_kernel(
    int num_envs,
    HakuLUTs luts,
    RuleConfig cfg,
    int skip_forced,
    int auto_reset_after,
    TableState* __restrict__ states,
    const int32_t* __restrict__ actions,
    float* __restrict__ rewards_out,      // [B, 4]
    uint8_t* __restrict__ done_out,       // [B]
    uint8_t* __restrict__ legal_mask_out, // [B, 87] (nullable)
    int8_t* __restrict__ cur_player_out   // [B]     (nullable)
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;

    TableState& st = states[b];
    int act = actions[b];
    float rew[4];
    if (skip_forced) {
        step_skip_forced_table(luts, st, cfg, act, rew, 16);
    } else {
        step_table(luts, st, cfg, act);
        for (int p = 0; p < 4; ++p) rew[p] = st.rewards[p];
    }

    uint8_t term = st.terminated;
    if (rewards_out != nullptr) {
        for (int p = 0; p < 4; ++p) rewards_out[b * 4 + p] = rew[p];
    }
    if (done_out != nullptr) done_out[b] = term;

    if (term && auto_reset_after) {
        uint64_t next_sd = splitmix64_next(st.rng_state);
        reset_table(luts, st, cfg, next_sd);
        while (!st.terminated && st.legal_mask.popcount() == 1 && skip_forced) {
            step_table(luts, st, cfg, st.legal_mask.first_action());
        }
    }

    if (legal_mask_out != nullptr) unpack_legal_mask_u8(st.legal_mask, legal_mask_out + (size_t)b * 87);
    if (cur_player_out != nullptr) cur_player_out[b] = st.current_player;
}

// FUSED: step (or step_skip_forced) + optional auto-reset + full obs_v7 emission in ONE kernel launch!
__global__ void haku_step_and_observe_v7_f32_kernel(
    int num_envs,
    HakuLUTs luts,
    RuleConfig cfg,
    int skip_forced,
    int auto_reset_after,
    int guard_mode,
    TableState* __restrict__ states,
    const int32_t* __restrict__ actions,
    float* __restrict__ rewards_out,    // [B, 4]
    uint8_t* __restrict__ done_out,     // [B] (1 if episode ended on this step, BEFORE auto-reset)
    float* __restrict__ tile_feat,
    float* __restrict__ glob_feat,
    float* __restrict__ tok_feat,
    int32_t* __restrict__ tok_tile_id,
    float* __restrict__ tok_valid,
    float* __restrict__ priv_feat,
    uint8_t* __restrict__ legal_mask,
    int8_t* __restrict__ cur_player
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;

    TableState& st = states[b];
    int act = actions[b];
    float rew[4];
    if (skip_forced) {
        step_skip_forced_table(luts, st, cfg, act, rew, 16);
    } else {
        step_table(luts, st, cfg, act);
        for (int p = 0; p < 4; ++p) rew[p] = st.rewards[p];
    }

    uint8_t term = st.terminated;
    if (rewards_out != nullptr) {
        for (int p = 0; p < 4; ++p) rewards_out[b * 4 + p] = rew[p];
    }
    if (done_out != nullptr) done_out[b] = term;

    if (term && auto_reset_after) {
        uint64_t next_sd = splitmix64_next(st.rng_state);
        reset_table(luts, st, cfg, next_sd);
        if (skip_forced) {
            for (int i = 0; i < 16 && !st.terminated && st.legal_mask.popcount() == 1; ++i) {
                step_table(luts, st, cfg, st.legal_mask.first_action());
            }
        }
    }

    emit_all_obs_for_table<float>(
        luts, st, b, guard_mode,
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, priv_feat,
        legal_mask, cur_player, nullptr);
}

__global__ void haku_step_and_observe_v7_f16_kernel(
    int num_envs,
    HakuLUTs luts,
    RuleConfig cfg,
    int skip_forced,
    int auto_reset_after,
    int guard_mode,
    TableState* __restrict__ states,
    const int32_t* __restrict__ actions,
    float* __restrict__ rewards_out,
    uint8_t* __restrict__ done_out,
    __half* __restrict__ tile_feat,
    __half* __restrict__ glob_feat,
    __half* __restrict__ tok_feat,
    int32_t* __restrict__ tok_tile_id,
    __half* __restrict__ tok_valid,
    __half* __restrict__ priv_feat,
    uint8_t* __restrict__ legal_mask,
    int8_t* __restrict__ cur_player
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_envs) return;

    TableState& st = states[b];
    int act = actions[b];
    float rew[4];
    if (skip_forced) {
        step_skip_forced_table(luts, st, cfg, act, rew, 16);
    } else {
        step_table(luts, st, cfg, act);
        for (int p = 0; p < 4; ++p) rew[p] = st.rewards[p];
    }

    uint8_t term = st.terminated;
    if (rewards_out != nullptr) {
        for (int p = 0; p < 4; ++p) rewards_out[b * 4 + p] = rew[p];
    }
    if (done_out != nullptr) done_out[b] = term;

    if (term && auto_reset_after) {
        uint64_t next_sd = splitmix64_next(st.rng_state);
        reset_table(luts, st, cfg, next_sd);
        if (skip_forced) {
            for (int i = 0; i < 16 && !st.terminated && st.legal_mask.popcount() == 1; ++i) {
                step_table(luts, st, cfg, st.legal_mask.first_action());
            }
        }
    }

    emit_all_obs_for_table<__half>(
        luts, st, b, guard_mode,
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, priv_feat,
        legal_mask, cur_player, nullptr);
}

// GPU-Native Parallel MCTS / CRN Branching Rollout Kernel:
// Forks `num_roots` states x `branches_per_root` = `num_roots * K` threads on GPU, takes `first_actions[idx]`
// (or fast shanten-defensive heuristic if < 0), and rolls out up to `max_steps` completely inside the GPU!
__global__ void haku_parallel_rollout_kernel(
    int num_roots,
    int branches_per_root,
    int max_steps,
    int stop_on_round_end,
    HakuLUTs luts,
    RuleConfig cfg,
    const TableState* __restrict__ root_states,
    const int32_t* __restrict__ first_actions, // [num_roots * K] or nullptr
    float* __restrict__ cum_rewards_out,       // [num_roots * K, 4]
    int32_t* __restrict__ steps_taken_out      // [num_roots * K]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_roots * branches_per_root;
    if (idx >= total) return;

    int root_id = idx / branches_per_root;
    int branch_id = idx % branches_per_root;
    TableState st = root_states[root_id];
    st.rng_state ^= ((uint64_t)(branch_id + 1) * 0x9E3779B97F4A7C15ULL);

    // Reshuffle unseen live wall if branch_id > 0 (IS-MCTS / CRN rollout!)
    if (branch_id > 0 && !st.terminated) {
        int hi = st.next_deck_ix;
        int live_lo = (int)st.last_deck_ix;
        for (int i = hi; i > live_lo; --i) {
            int span = i - live_lo + 1;
            int j = live_lo + (int)rng_bounded(st.rng_state, (uint32_t)span);
            int8_t tmp = st.deck[i];
            st.deck[i] = st.deck[j];
            st.deck[j] = tmp;
        }
        if (hi >= live_lo) {
            int8_t d_cnt[34], u_cnt[34];
            build_dora_counts(st.dora_indicators, st.ura_dora_indicators, d_cnt, u_cnt);
            int prev_w = ((int)st.round / 4) & 3;
            for (int p = 0; p < 4; ++p) {
                YakuResult r_ts = judge_hand_yaku(
                    luts, st.hand_with_red[p], st.melds[p], st.meld_counts[p],
                    st.deck[hi], st.riichi[p] != 0, false, prev_w, st.seat_wind[p],
                    d_cnt, u_cnt, cfg.use_red_fives != 0);
                st.has_yaku[p][COL_NEXT_DRAW] = r_ts.has_yaku ? 1 : 0;
                st.fan[p][COL_NEXT_DRAW] = r_ts.fan;
                st.fu[p][COL_NEXT_DRAW] = r_ts.fu;
            }
        }
    }

    int8_t start_round = st.round;
    int32_t start_honba = st.honba;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int steps = 0;

    for (int s = 0; s < max_steps && !st.terminated; ++s) {
        int act = -1;
        if (s == 0 && first_actions != nullptr && first_actions[idx] >= 0 && st.legal_mask.get(first_actions[idx])) {
            act = first_actions[idx];
        } else {
            act = select_fast_rollout_action(luts, st);
        }

        step_table(luts, st, cfg, act);
        for (int p = 0; p < 4; ++p) acc[p] += st.rewards[p];
        ++steps;
        if (stop_on_round_end && (st.round != start_round || st.honba != start_honba || st.terminated)) {
            break;
        }
    }

    for (int p = 0; p < 4; ++p) cum_rewards_out[idx * 4 + p] = acc[p];
    if (steps_taken_out != nullptr) steps_taken_out[idx] = steps;
}

// HakuSolver v8: Stateless GPU Exact Combinatorial Math & 2-Step DP Featurizer from obs_v7 (FP32 & FP16)
__global__ void haku_exact_math_from_obs_v7_f32_kernel(
    int batch_size,
    HakuLUTs luts,
    const float* __restrict__ tile_feat,      // [B, 34, 63]
    const float* __restrict__ glob_feat,      // [B, 76]
    const uint8_t* __restrict__ legal_mask,   // [B, 87]
    float* __restrict__ out_tile_math,        // [B, 34, 16]
    float* __restrict__ out_glob_math         // [B, 36]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    compute_exact_math_from_obs_v7_one<float>(
        luts,
        tile_feat + (size_t)b * (34 * OBS_V7_TILE_CH),
        glob_feat + (size_t)b * OBS_V7_GLOB_DIM,
        legal_mask + (size_t)b * 87,
        out_tile_math + (size_t)b * (34 * EXACT_MATH_TILE_CH),
        out_glob_math + (size_t)b * EXACT_MATH_GLOB_DIM);
}

__global__ void haku_exact_math_from_obs_v7_f16_kernel(
    int batch_size,
    HakuLUTs luts,
    const __half* __restrict__ tile_feat,     // [B, 34, 63]
    const __half* __restrict__ glob_feat,     // [B, 76]
    const uint8_t* __restrict__ legal_mask,   // [B, 87]
    float* __restrict__ out_tile_math,        // [B, 34, 16]
    float* __restrict__ out_glob_math         // [B, 36]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    compute_exact_math_from_obs_v7_one<__half>(
        luts,
        tile_feat + (size_t)b * (34 * OBS_V7_TILE_CH),
        glob_feat + (size_t)b * OBS_V7_GLOB_DIM,
        legal_mask + (size_t)b * 87,
        out_tile_math + (size_t)b * (34 * EXACT_MATH_TILE_CH),
        out_glob_math + (size_t)b * EXACT_MATH_GLOB_DIM);
}

// HakuSolver v8: True Shared-World Counterfactual Regret / CRN Rollout Kernel
// Evaluates `num_roots` (R) x `num_candidates` (K) x `num_worlds` (M) in parallel:
//   - All K candidate actions `candidate_actions[r * K + k]` share the EXACT SAME M shuffled walls (`world_m`),
//     eliminating draw-luck variance when computing counterfactual regrets r(s, a_k) = Q(s, a_k) - V(s)!
//   - Emits both `cum_rewards_out` (100-pt deltas) AND `phi_after` inputs (`next_ctx`, `final_score`, `game_end`)
//     so `HakuGRPTorch.phi_after` directly converts every rollout leaf into Hanchan Rank EV!
__global__ void haku_crn_rollout_kernel(
    int num_roots,
    int num_candidates,
    int num_worlds,
    int max_steps,
    int stop_on_round_end,
    HakuLUTs luts,
    RuleConfig cfg,
    const TableState* __restrict__ root_states,       // [R]
    const int32_t* __restrict__ candidate_actions,    // [R * K]
    float* __restrict__ cum_rewards_out,              // [R * K * M, 4]
    int32_t* __restrict__ steps_taken_out,            // [R * K * M] (nullable)
    float* __restrict__ next_ctx_out,                 // [R * K * M, 12] (nullable)
    float* __restrict__ final_score_out,              // [R * K * M, 4] (nullable)
    uint8_t* __restrict__ game_end_out                // [R * K * M] (nullable)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int km = num_candidates * num_worlds;
    int total = num_roots * km;
    if (idx >= total) return;

    int root_id = idx / km;
    int rem_km = idx - root_id * km;
    int cand_id = rem_km / num_worlds;
    int world_id = rem_km - cand_id * num_worlds;

    TableState st = root_states[root_id];
    // CRITICAL CRN INVARIANT: Seed depends ONLY on (root.rng_state, world_id), NEVER on cand_id!
    uint64_t world_rng = st.rng_state ^ ((uint64_t)(world_id + 1) * 0x9E3779B97F4A7C15ULL);
    st.rng_state = world_rng;

    if (world_id > 0 && !st.terminated) {
        int hi = st.next_deck_ix;
        int live_lo = (int)st.last_deck_ix;
        for (int i = hi; i > live_lo; --i) {
            int span = i - live_lo + 1;
            int j = live_lo + (int)rng_bounded(st.rng_state, (uint32_t)span);
            int8_t tmp = st.deck[i];
            st.deck[i] = st.deck[j];
            st.deck[j] = tmp;
        }
        if (hi >= live_lo) {
            int8_t d_cnt[34], u_cnt[34];
            build_dora_counts(st.dora_indicators, st.ura_dora_indicators, d_cnt, u_cnt);
            int prev_w = ((int)st.round / 4) & 3;
            for (int p = 0; p < 4; ++p) {
                YakuResult r_ts = judge_hand_yaku(
                    luts, st.hand_with_red[p], st.melds[p], st.meld_counts[p],
                    st.deck[hi], st.riichi[p] != 0, false, prev_w, st.seat_wind[p],
                    d_cnt, u_cnt, cfg.use_red_fives != 0);
                st.has_yaku[p][COL_NEXT_DRAW] = r_ts.has_yaku ? 1 : 0;
                st.fan[p][COL_NEXT_DRAW] = r_ts.fan;
                st.fu[p][COL_NEXT_DRAW] = r_ts.fu;
            }
        }
    }

    RuleConfig local_cfg = cfg;
    if (stop_on_round_end) {
        local_cfg.round_mode = 0; // Terminate cleanly on round end without resetting has_won/can_win_bits!
        local_cfg.round_end = 0;
    }

    int8_t start_round = st.round;
    int32_t start_honba = st.honba;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int steps = 0;
    int first_act = (candidate_actions != nullptr) ? candidate_actions[root_id * num_candidates + cand_id] : -1;

    for (int s = 0; s < max_steps && !st.terminated; ++s) {
        int act = -1;
        if (s == 0 && first_act >= 0 && st.legal_mask.get(first_act)) {
            act = first_act;
        } else {
            act = select_fast_rollout_action(luts, st);
        }

        step_table(luts, st, local_cfg, act);
        for (int p = 0; p < 4; ++p) acc[p] += st.rewards[p];
        ++steps;
        if (stop_on_round_end && (st.round != start_round || st.honba != start_honba || st.terminated)) {
            break;
        }
    }

    for (int p = 0; p < 4; ++p) cum_rewards_out[(size_t)idx * 4 + p] = acc[p];
    if (steps_taken_out != nullptr) steps_taken_out[idx] = steps;

    if (next_ctx_out != nullptr || final_score_out != nullptr || game_end_out != nullptr) {
        float* nc_ptr = next_ctx_out != nullptr ? (next_ctx_out + (size_t)idx * 12) : nullptr;
        float* fs_ptr = final_score_out != nullptr ? (final_score_out + (size_t)idx * 4) : nullptr;
        uint8_t* ge_ptr = game_end_out != nullptr ? (game_end_out + idx) : nullptr;

        if (st.terminated) {
            if (cfg.round_mode == 0 || stop_on_round_end) {
                write_phi_inputs_f32(st, nc_ptr, fs_ptr, ge_ptr);
            } else {
                // Full hanchan ended (st.score already has final_score applied in auto round_end!)
                if (nc_ptr != nullptr) write_context_f32(st, nc_ptr);
                if (fs_ptr != nullptr) {
                    for (int p = 0; p < 4; ++p) fs_ptr[p] = (float)st.score[p];
                }
                if (ge_ptr != nullptr) *ge_ptr = 1;
            }
        } else {
            // Mid-round horizon cutoff or abortive-draw carry-over: st already holds live context!
            if (nc_ptr != nullptr) write_context_f32(st, nc_ptr);
            if (fs_ptr != nullptr) {
                int32_t fs[4];
                compute_final_score(st, fs);
                for (int p = 0; p < 4; ++p) fs_ptr[p] = (float)fs[p];
            }
            if (ge_ptr != nullptr) *ge_ptr = 0;
        }
    }
}

} // extern "C"
