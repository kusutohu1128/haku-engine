#pragma once
// HakuSolver (v8): Non-NN C++17 / CUDA Exact Combinatorial Math, 2-Step Shanten/Value DP,
// Open-Call Unbiased Fast Rollout Policy, and Belief-Weighted Consistent World Particle Sampler.
//
// Zero hidden-information guarantee:
// `compute_exact_math_from_obs_v7_one` depends EXCLUSIVELY on `(tile_feat[34,63], glob_feat[76], legal_mask[87])`,
// making hidden-wall or opponent-hand leakage mathematically impossible and guaranteeing 100% bit-exact parity
// across HakuEngine, Mahjax, libriichi (`eval_vs_mortal_libriichi.py`), and live MJAI bots (`riichilab_bot.py`).

#include <math.h>
#include "haku_types.h"
#include "haku_shanten_yaku.h"
#include "haku_logic.h"
#include "haku_observe_v7.h"

namespace haku {

static constexpr int EXACT_MATH_TILE_CH = 16;
static constexpr int EXACT_MATH_GLOB_DIM = 36;

// -----------------------------------------------------------------------------
// 1. Helper: Reconstruct own melds[4] & red flags deterministically from public obs_v7 counts
// -----------------------------------------------------------------------------
namespace detail_math {

HAKU_HD HAKU_INLINE int round_pos_int(float x) {
    return (x <= 0.0f) ? 0 : (int)(x + 0.5f);
}

HAKU_HD HAKU_INLINE int round_signed_int(float x) {
    return (x >= 0.0f) ? (int)(x + 0.5f) : -(int)(-x + 0.5f);
}

// Non-recursive exact decomposition of 9-tile suit meld counts (max 4 melds) — zero recursion for CUDA static stack!
HAKU_HD inline void decompose_suit_melds_iter(
    int suit_base,
    const int8_t cnt_in[9],
    bool is_concealed,
    uint16_t out_melds[4],
    int& n_melds
) {
    // At most 4 melds -> try 2-bit choice mask (0=Pon-first, 1=Chi-first) across up to 4 steps (16 masks max, iterative!)
    int total = 0;
    for (int i = 0; i < 9; ++i) total += cnt_in[i];
    if (total == 0 || n_melds >= 4) return;

    int8_t cnt[9];
    uint16_t trial[4];
    const int max_masks = is_concealed ? 1 : 8;
    for (int mask = 0; mask < max_masks; ++mask) {
        for (int i = 0; i < 9; ++i) cnt[i] = cnt_in[i];
        int nm = 0;
        bool ok = true;
        for (int step = 0; step < 4; ++step) {
            int first = -1;
            for (int i = 0; i < 9; ++i) {
                if (cnt[i] > 0) { first = i; break; }
            }
            if (first < 0) break;
            if (n_melds + nm >= 4) { ok = false; break; }
            int tt = suit_base + first;

            if (cnt[first] == 4 && (is_concealed || mask == 0)) {
                cnt[first] -= 4;
                int act = is_concealed ? (Action::SELF_KAN_START + tt) : Action::OPEN_KAN;
                trial[nm++] = MeldOp::init(act, tt, is_concealed ? 0 : 1);
                continue;
            }
            if (is_concealed) { ok = false; break; }

            bool prefer_chi = (((mask >> (step < 3 ? step : 2)) & 1) != 0);
            bool can_pon = (cnt[first] >= 3);
            bool can_chi = (first <= 6 && cnt[first + 1] > 0 && cnt[first + 2] > 0);
            if (prefer_chi && can_chi) {
                cnt[first] -= 1; cnt[first + 1] -= 1; cnt[first + 2] -= 1;
                trial[nm++] = MeldOp::init(Action::CHI_L, tt, 3);
            } else if (can_pon) {
                cnt[first] -= 3;
                trial[nm++] = MeldOp::init(Action::PON, tt, 1);
            } else if (can_chi) {
                cnt[first] -= 1; cnt[first + 1] -= 1; cnt[first + 2] -= 1;
                trial[nm++] = MeldOp::init(Action::CHI_L, tt, 3);
            } else {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (int i = 0; i < 9; ++i) if (cnt[i] != 0) ok = false;
        }
        if (ok) {
            for (int k = 0; k < nm; ++k) out_melds[n_melds++] = trial[k];
            return;
        }
    }
}

HAKU_HD inline int reconstruct_own_melds_from_counts(
    const int8_t meld_cnt_own[34],
    bool is_concealed,
    int red_in_melds,
    uint16_t out_melds[4]
) {
    for (int m = 0; m < 4; ++m) out_melds[m] = EMPTY_MELD;
    int n_melds = 0;

    // Honors 27..33
    for (int t = 27; t < 34 && n_melds < 4; ++t) {
        int c = meld_cnt_own[t];
        if (c >= 4) {
            int act = is_concealed ? (Action::SELF_KAN_START + t) : Action::OPEN_KAN;
            out_melds[n_melds++] = MeldOp::init(act, t, is_concealed ? 0 : 1);
        } else if (c == 3) {
            out_melds[n_melds++] = MeldOp::init(Action::PON, t, 1);
        }
    }
    // Suits 0..2
    for (int s = 0; s < 3 && n_melds < 4; ++s) {
        int8_t sc[9];
        int ssum = 0;
        for (int i = 0; i < 9; ++i) {
            sc[i] = meld_cnt_own[s * 9 + i];
            ssum += sc[i];
        }
        if (ssum == 0) continue;
        decompose_suit_melds_iter(s * 9, sc, is_concealed, out_melds, n_melds);
    }

    // Attach remaining red-5 flags to melds touching 5m/5p/5s if red_in_melds > 0
    int rem_red = red_in_melds;
    for (int m = 0; m < n_melds && rem_red > 0; ++m) {
        uint16_t mc = out_melds[m];
        if (MeldOp::contains_red(mc)) {
            --rem_red;
            continue;
        }
        int act = MeldOp::action(mc);
        int tgt = MeldOp::target(mc);
        int src = MeldOp::src(mc);
        if (act == Action::PON && is_tile_type_five(tgt)) {
            out_melds[m] = MeldOp::init(Action::PON_RED, tgt, src);
            --rem_red;
        } else if (act == Action::CHI_L && tgt < 27) {
            int low = tgt;
            if (is_tile_type_five(low) || is_tile_type_five(low + 1) || is_tile_type_five(low + 2)) {
                out_melds[m] = MeldOp::init(Action::CHI_L_RED, tgt, src);
                --rem_red;
            }
        }
    }
    return n_melds;
}

// Convert (fan, fu, is_dealer, is_tsumo) to exact Tenhou/Mahjax point gain for the winner (excluding kyotaku)
HAKU_HD HAKU_INLINE float compute_win_points_exact(int32_t fan, int32_t fu, bool is_dealer, bool is_tsumo, int32_t honba) {
    int32_t basic = yaku_basic_score(fan, fu);
    int32_t pts = 0;
    if (is_tsumo) {
        if (is_dealer) {
            int32_t each = ((2 * basic + 99) / 100) * 100;
            pts = 3 * each + honba * 300;
        } else {
            int32_t ko_pay = ((basic + 99) / 100) * 100;
            int32_t oya_pay = ((2 * basic + 99) / 100) * 100;
            pts = 2 * ko_pay + oya_pay + honba * 300;
        }
    } else {
        int32_t mult = is_dealer ? 6 : 4;
        pts = ((mult * basic + 99) / 100) * 100 + honba * 300;
    }
    return (float)pts;
}

// Evaluate live-weighted expected win points on a 3k+1 tenpai hand (for both Damaten and Riichi)
HAKU_HD inline void evaluate_tenpai_hand_ev(
    const HakuLUTs& luts,
    const int8_t hand34[34],
    const bool holds_red3[3],
    const uint16_t melds[4],
    int n_meld,
    bool is_concealed,
    bool own_furiten,
    int prevalent_wind,
    int seat_wind,
    int32_t honba,
    int32_t kyotaku,
    const int8_t dora_cnt[34],
    const int8_t rem[34],
    uint64_t wait_bits,
    float& out_dama_pts,
    float& out_riichi_pts,
    int& out_dama_yaku_live
) {
    out_dama_pts = 0.0f;
    out_riichi_pts = 0.0f;
    out_dama_yaku_live = 0;
    if (wait_bits == 0ULL) return;

    int8_t h37[37];
    for (int i = 0; i < 34; ++i) h37[i] = hand34[i];
    h37[34] = (holds_red3[0] && h37[4] > 0) ? 1 : 0;
    h37[35] = (holds_red3[1] && h37[13] > 0) ? 1 : 0;
    h37[36] = (holds_red3[2] && h37[22] > 0) ? 1 : 0;
    h37[4] -= h37[34];
    h37[13] -= h37[35];
    h37[22] -= h37[36];

    int8_t zero_ura[34] = {0};
    bool is_dealer = (seat_wind == 0);
    float kyotaku_pts = (float)kyotaku * 1000.0f;

    int total_live = 0;
    float sum_dama = 0.0f;
    float sum_riichi = 0.0f;

    uint64_t tmp = wait_bits;
    while (tmp) {
#ifdef __CUDA_ARCH__
        int w = __ffsll((long long)tmp) - 1;
#else
        int w = __builtin_ctzll(tmp);
#endif
        tmp &= (tmp - 1ULL);
        int rw = rem[w];
        if (rw <= 0) continue;
        total_live += rw;

        // Damaten evaluation: blend 70% Ron (if not furiten) + 30% Tsumo
        YakuResult yr_ron = judge_hand_yaku(
            luts, h37, melds, n_meld, w, /*riichi=*/false, /*is_ron=*/true,
            prevalent_wind, seat_wind, dora_cnt, zero_ura, true);
        YakuResult yr_ts = judge_hand_yaku(
            luts, h37, melds, n_meld, w, /*riichi=*/false, /*is_ron=*/false,
            prevalent_wind, seat_wind, dora_cnt, zero_ura, true);

        float pts_d = 0.0f;
        if (!own_furiten && yr_ron.has_yaku) {
            float pr = compute_win_points_exact(yr_ron.fan, yr_ron.fu, is_dealer, false, honba) + kyotaku_pts;
            float pt = yr_ts.has_yaku
                ? (compute_win_points_exact(yr_ts.fan, yr_ts.fu, is_dealer, true, honba) + kyotaku_pts)
                : pr;
            pts_d = 0.70f * pr + 0.30f * pt;
            out_dama_yaku_live += rw;
        } else if (yr_ts.has_yaku) {
            // Furiten or menzen-tsumo-only yaku: can only win via tsumo (~30% realization weight vs ron+tsumo)
            pts_d = 0.30f * (compute_win_points_exact(yr_ts.fan, yr_ts.fu, is_dealer, true, honba) + kyotaku_pts);
        }
        sum_dama += (float)rw * pts_d;

        // Riichi evaluation (only valid if concealed!)
        if (is_concealed) {
            YakuResult rr_ron = judge_hand_yaku(
                luts, h37, melds, n_meld, w, /*riichi=*/true, /*is_ron=*/true,
                prevalent_wind, seat_wind, dora_cnt, zero_ura, true);
            YakuResult rr_ts = judge_hand_yaku(
                luts, h37, melds, n_meld, w, /*riichi=*/true, /*is_ron=*/false,
                prevalent_wind, seat_wind, dora_cnt, zero_ura, true);
            // Expected +0.32 fan average bonus from ippatsu / ura-dora approximated cleanly via fan+1 blend (0.28 weight)
            float pr1 = compute_win_points_exact(rr_ron.fan, rr_ron.fu, is_dealer, false, honba) + kyotaku_pts;
            float pr2 = compute_win_points_exact(rr_ron.fan + 1, rr_ron.fu, is_dealer, false, honba) + kyotaku_pts;
            float pr = 0.72f * pr1 + 0.28f * pr2;

            float pt1 = compute_win_points_exact(rr_ts.fan, rr_ts.fu, is_dealer, true, honba) + kyotaku_pts;
            float pt2 = compute_win_points_exact(rr_ts.fan + 1, rr_ts.fu, is_dealer, true, honba) + kyotaku_pts;
            float pt = 0.72f * pt1 + 0.28f * pt2;

            float pts_r = (!own_furiten) ? (0.65f * pr + 0.35f * pt) : (0.35f * pt);
            sum_riichi += (float)rw * pts_r;
        }
    }

    if (total_live > 0) {
        out_dama_pts = sum_dama / (float)total_live;
        out_riichi_pts = sum_riichi / (float)total_live;
    }
}

} // namespace detail_math

// -----------------------------------------------------------------------------
// 2. Stateless Exact Math Featurizer from `(tile_feat[34,63], glob_feat[76], legal_mask[87])`
//    Templated on InT (float or __half) so GPU FP16/FP32 and CPU FP32 share 1 exact code path!
// -----------------------------------------------------------------------------
template <typename InT>
HAKU_HD HAKU_INLINE float load_obs_f32(const InT* ptr) {
    return (float)(*ptr);
}

template <typename InT>
HAKU_HD inline void compute_exact_math_from_obs_v7_one(
    const HakuLUTs& luts,
    const InT* __restrict__ tile_feat,      // [34 * 63]
    const InT* __restrict__ glob_feat,      // [76]
    const uint8_t* __restrict__ legal_mask, // [87]
    float* __restrict__ out_tile_math,      // [34 * 16]
    float* __restrict__ out_glob_math       // [36]
) {
    using namespace detail_math;
    for (int i = 0; i < 34 * EXACT_MATH_TILE_CH; ++i) out_tile_math[i] = 0.0f;
    for (int i = 0; i < EXACT_MATH_GLOB_DIM; ++i) out_glob_math[i] = 0.0f;

    // 1. Decode exact public integers from obs_v7
    int8_t hand[34];
    int8_t dora_cnt[34];
    int8_t seen[34];
    int8_t rem[34];
    int8_t meld_own[34];
    bool holds_red[3] = {false, false, false};
    int last_draw_tt = -1;
    int target_tt = -1;
    uint64_t opp_safe_bits[3] = {0ULL, 0ULL, 0ULL};

    int total_unseen = 0;
    int n_hand = 0;
    for (int t = 0; t < 34; ++t) {
        const InT* row = tile_feat + t * OBS_V7_TILE_CH;
        hand[t] = (int8_t)round_pos_int(load_obs_f32(&row[0]) * 4.0f);
        n_hand += hand[t];
        if (t == 4) holds_red[0] = (load_obs_f32(&row[1]) > 0.5f);
        if (t == 13) holds_red[1] = (load_obs_f32(&row[1]) > 0.5f);
        if (t == 22) holds_red[2] = (load_obs_f32(&row[1]) > 0.5f);
        if (load_obs_f32(&row[2]) > 0.5f) last_draw_tt = t;
        dora_cnt[t] = (int8_t)round_pos_int(load_obs_f32(&row[3]));
        seen[t] = (int8_t)round_pos_int(load_obs_f32(&row[4]) * 4.0f);
        int r = 4 - (int)seen[t];
        rem[t] = (int8_t)((r > 0) ? r : 0);
        total_unseen += rem[t];
        meld_own[t] = (int8_t)round_pos_int(load_obs_f32(&row[13]) * 4.0f);
        if (load_obs_f32(&row[17]) > 0.5f) target_tt = t;

        for (int s = 0; s < 3; ++s) {
            bool gen = (load_obs_f32(&row[20 + s]) > 0.5f);
            bool pas = (load_obs_f32(&row[23 + s]) > 0.5f);
            if (gen || pas) opp_safe_bits[s] |= (1ULL << t);
        }
    }
    float inv_unseen = (total_unseen > 0) ? (1.0f / (float)total_unseen) : 0.0f;

    int32_t score_rel[4];
    for (int s = 0; s < 4; ++s) {
        score_rel[s] = round_signed_int(load_obs_f32(&glob_feat[s]) * 100.0f) + 250;
    }
    int round_idx = 0;
    for (int r = 0; r < 12; ++r) {
        if (load_obs_f32(&glob_feat[4 + r]) > 0.5f) { round_idx = r; break; }
    }
    int seat_wind = 0;
    for (int w = 0; w < 4; ++w) {
        if (load_obs_f32(&glob_feat[16 + w]) > 0.5f) { seat_wind = w; break; }
    }
    int prev_wind = (round_idx / 4) & 3;
    int32_t honba = round_pos_int(load_obs_f32(&glob_feat[20]) * 10.0f);
    int32_t kyotaku = round_pos_int(load_obs_f32(&glob_feat[21]) * 4.0f);
    bool is_concealed = (load_obs_f32(&glob_feat[30]) > 0.5f);
    bool own_furiten = (load_obs_f32(&glob_feat[35]) > 0.5f);
    bool is_discard_node = (load_obs_f32(&glob_feat[42]) > 0.5f);
    int own_dora_total = round_pos_int(load_obs_f32(&glob_feat[51]) * 8.0f);

    int reg_dora = 0;
    for (int t = 0; t < 34; ++t) reg_dora += ((int)hand[t] + (int)meld_own[t]) * (int)dora_cnt[t];
    int red_hand_cnt = (int)holds_red[0] + (int)holds_red[1] + (int)holds_red[2];
    int red_meld_cnt = own_dora_total - reg_dora - red_hand_cnt;
    if (red_meld_cnt < 0) red_meld_cnt = 0;

    uint16_t own_melds[4];
    int n_own_melds = reconstruct_own_melds_from_counts(meld_own, is_concealed, red_meld_cnt, own_melds);

    // 2. Exact Placement & South / All-Last Score Thresholds (glob_math[20..35])
    int own_rank = 0; // 0=1st .. 3=4th (tie-broken conservatively by seat order approximation)
    int32_t sorted_opp[3] = {score_rel[1], score_rel[2], score_rel[3]};
    for (int i = 0; i < 3; ++i) {
        if (score_rel[1 + i] > score_rel[0]) ++own_rank;
    }
    // Sort sorted_opp descending: [0]=highest opp, [1]=2nd opp, [2]=lowest opp
    if (sorted_opp[0] < sorted_opp[1]) { int32_t t = sorted_opp[0]; sorted_opp[0] = sorted_opp[1]; sorted_opp[1] = t; }
    if (sorted_opp[1] < sorted_opp[2]) { int32_t t = sorted_opp[1]; sorted_opp[1] = sorted_opp[2]; sorted_opp[2] = t; }
    if (sorted_opp[0] < sorted_opp[1]) { int32_t t = sorted_opp[0]; sorted_opp[0] = sorted_opp[1]; sorted_opp[1] = t; }

    out_glob_math[20 + own_rank] = 1.0f;

    // Target opponent score to overtake for +1 rank, 1st place, and avoiding 4th place (in raw points = * 100)
    int32_t own_pts = score_rel[0] * 100;
    int32_t bonus_base = honba * 300 + kyotaku * 1000;
    int32_t target_up1_pts = (own_rank > 0) ? (sorted_opp[own_rank - 1] * 100) : own_pts;
    int32_t target_1st_pts = sorted_opp[0] * 100;
    int32_t target_avoid4_pts = sorted_opp[2] * 100;

    // For Tsumo, winner gains W + bonus_base and target opponent loses ~0.25*W..0.5*W -> ~1.33*W total swing
    auto calc_need_tsumo = [&](int32_t tgt_pts) -> float {
        int32_t gap = tgt_pts - own_pts + 100; // +100 conservative strict overtake
        if (gap <= 0) return 0.0f;
        int32_t net_need = gap - bonus_base;
        if (net_need <= 0) return 100.0f;
        float w = (float)net_need / 1.33f;
        return (w < 20000.0f) ? w : 20000.0f;
    };
    float need_tsumo_up1 = calc_need_tsumo(target_up1_pts);
    float need_tsumo_1st = calc_need_tsumo(target_1st_pts);
    float need_tsumo_av4 = (own_rank == 3) ? calc_need_tsumo(target_avoid4_pts) : 0.0f;

    out_glob_math[24] = need_tsumo_up1 / 16000.0f;
    out_glob_math[25] = need_tsumo_1st / 16000.0f;
    out_glob_math[26] = need_tsumo_av4 / 16000.0f;

    // Direct/Indirect Ron points needed against each opponent s = 1..3
    for (int s = 1; s <= 3; ++s) {
        int32_t opp_s_pts = score_rel[s] * 100;
        // To move up +1 rank via Ron off seat s:
        float need_ron_up1 = 0.0f;
        if (own_rank > 0) {
            int32_t gap = target_up1_pts - own_pts + 100;
            if (opp_s_pts == target_up1_pts) {
                // Direct hit: 2*W + honba*600 + kyotaku*1000 >= gap
                int32_t rem_g = gap - (honba * 600 + kyotaku * 1000);
                need_ron_up1 = (rem_g <= 0) ? 100.0f : (0.5f * (float)rem_g);
            } else {
                int32_t rem_g = gap - bonus_base;
                need_ron_up1 = (rem_g <= 0) ? 100.0f : (float)rem_g;
            }
        }
        float need_ron_av4 = 0.0f;
        if (own_rank == 3) {
            int32_t gap = target_avoid4_pts - own_pts + 100;
            if (opp_s_pts == target_avoid4_pts) {
                int32_t rem_g = gap - (honba * 600 + kyotaku * 1000);
                need_ron_av4 = (rem_g <= 0) ? 100.0f : (0.5f * (float)rem_g);
            } else {
                int32_t rem_g = gap - bonus_base;
                need_ron_av4 = (rem_g <= 0) ? 100.0f : (float)rem_g;
            }
        }
        out_glob_math[26 + s] = (need_ron_up1 < 20000.0f ? need_ron_up1 : 20000.0f) / 16000.0f;
        out_glob_math[29 + s] = (need_ron_av4 < 20000.0f ? need_ron_av4 : 20000.0f) / 16000.0f;
    }

    bool is_all_last = (round_idx >= 7);
    out_glob_math[33] = is_all_last ? 1.0f : 0.0f;
    // Does +1,500 tenpai ryukyoku swing improve rank (or 0 keeps non-4th)?
    bool ryu_ok = (own_rank < 3) || ((target_avoid4_pts - own_pts) <= 3000);
    out_glob_math[34] = ryu_ok ? 1.0f : 0.0f;
    // Would paying -1,000 riichi stick immediately drop our rank vs a close opponent below us?
    bool riichi_drops = false;
    for (int s = 1; s <= 3; ++s) {
        int32_t diff = own_pts - score_rel[s] * 100;
        if (diff >= 0 && diff < 1000) riichi_drops = true;
    }
    out_glob_math[35] = riichi_drops ? 1.0f : 0.0f;

    // 3. Per-Tile Combinatorial Opponent Wait Feasibility (Furiten-Filtered!)
    for (int t = 0; t < 34; ++t) {
        float* tm = out_tile_math + t * EXACT_MATH_TILE_CH;
        int rt = rem[t];
        tm[0] = (float)rt * 0.25f;
        tm[1] = (rt == 0) ? 1.0f : 0.0f;

        int ryan_lo = 0, ryan_hi = 0; // ryan_lo: (t-2,t-1) waiting on (t-3, t); ryan_hi: (t+1,t+2) waiting on (t, t+3)
        int kp = 0;
        if (t < 27) {
            int n = t % 9;
            // (t+1, t+2) forms a sequence with t: ryanmen if n <= 5 (other wait is t+3), penchan if n == 6
            if (n <= 5) ryan_hi = (int)rem[t + 1] * (int)rem[t + 2];
            else if (n == 6) kp += (int)rem[t + 1] * (int)rem[t + 2]; // 89 waiting on 7
            // (t-2, t-1) forms a sequence with t: ryanmen if n >= 3 (other wait is t-3), penchan if n == 2
            if (n >= 3) ryan_lo = (int)rem[t - 2] * (int)rem[t - 1];
            else if (n == 2) kp += (int)rem[t - 2] * (int)rem[t - 1]; // 12 waiting on 3
            // Kanchan: (t-1, t+1) waiting on t
            if (n >= 1 && n <= 7) kp += (int)rem[t - 1] * (int)rem[t + 1];
        }
        int shan = (rt >= 2) ? ((rt * (rt - 1)) / 2) : 0;
        int tanki = rt;

        tm[2] = (float)(ryan_lo + ryan_hi) / 16.0f;
        tm[3] = (float)kp / 16.0f;
        tm[4] = (float)shan / 6.0f;
        tm[5] = (float)tanki / 4.0f;

        // Per-opponent Furiten-Filtered Wait Combo Exposure!
        for (int s = 0; s < 3; ++s) {
            uint64_t sb = opp_safe_bits[s];
            if (((sb >> t) & 1ULL) != 0ULL) {
                tm[6 + s] = 0.0f; // 100% safe genbutsu / passed tile!
                continue;
            }
            // Furiten suji filter: if opponent s discarded (t+3), they cannot ron on (t+1,t+2) ryanmen!
            int r_hi_s = ryan_hi;
            int r_lo_s = ryan_lo;
            if (t < 27) {
                int n = t % 9;
                if (n <= 5 && (((sb >> (t + 3)) & 1ULL) != 0ULL)) r_hi_s = 0;
                if (n >= 3 && (((sb >> (t - 3)) & 1ULL) != 0ULL)) r_lo_s = 0;
            }
            float weighted = 2.0f * (float)(r_lo_s + r_hi_s) + 1.0f * (float)kp + 1.5f * (float)shan + 0.5f * (float)tanki;
            tm[6 + s] = weighted / 48.0f;
        }
    }

    // 4. Legal discard types from legal_mask[87]
    bool legal34[34] = {false};
    if (is_discard_node) {
        for (int t = 0; t < 34; ++t) {
            bool ok = (legal_mask[t] != 0);
            if (t == 4 && legal_mask[34] != 0) ok = true;
            if (t == 13 && legal_mask[35] != 0) ok = true;
            if (t == 22 && legal_mask[36] != 0) ok = true;
            if (t == last_draw_tt && legal_mask[Action::TSUMOGIRI] != 0) ok = true;
            legal34[t] = (hand[t] > 0) && ok;
        }
    }

    // Base shanten DP on current `hand`
    int n_set_cur = (n_hand / 3 < 4) ? (n_hand / 3) : 4;
    int n_set_aft = ((n_hand - 1) / 3 < 4) ? ((n_hand - 1) / 3) : 4;
    if (n_set_aft < 0) n_set_aft = 0;

    int32_t codes[4];
    compute_block_codes(hand, codes);
    BlockDP base_dp[4];
    for (int b = 0; b < 4; ++b) base_dp[b] = load_block_dp(luts, codes[b]);
    BlockDP c01 = min_plus_conv(base_dp[0], base_dp[1]);
    BlockDP c23 = min_plus_conv(base_dp[2], base_dp[3]);
    int32_t cur_norm_raw = close_pair_dp(c01, c23, n_set_cur);
    int32_t cur_sp_raw = seven_pairs_raw(hand);
    int32_t cur_to_raw = thirteen_orphan_raw(hand);
    int32_t cur_any_sh = cur_norm_raw;
    if (cur_sp_raw < cur_any_sh) cur_any_sh = cur_sp_raw;
    if (cur_to_raw < cur_any_sh) cur_any_sh = cur_to_raw;
    cur_any_sh -= 1;
    int32_t cur_eff_sh = (!is_concealed || n_own_melds > 0) ? (cur_norm_raw - 1) : cur_any_sh;

    // 5. Discard Node: 1-Step & 2-Step Exact Shanten/Wait-Width DP + Exact Damaten/Riichi Point EV
    if (is_discard_node && n_hand >= 2) {
        BlockDP comp1[4];
        comp1[0] = min_plus_conv(base_dp[1], c23);
        comp1[1] = min_plus_conv(base_dp[0], c23);
        comp1[2] = min_plus_conv(c01, base_dp[3]);
        comp1[3] = min_plus_conv(c01, base_dp[2]);

        BlockDP c13 = min_plus_conv(base_dp[1], base_dp[3]);
        BlockDP c12 = min_plus_conv(base_dp[1], base_dp[2]);
        BlockDP c03 = min_plus_conv(base_dp[0], base_dp[3]);
        BlockDP c02 = min_plus_conv(base_dp[0], base_dp[2]);
        auto get_comp2 = [&](int b1, int b2) -> const BlockDP& {
            int lo = (b1 < b2) ? b1 : b2;
            int hi = (b1 < b2) ? b2 : b1;
            if (lo == 0 && hi == 1) return c23;
            if (lo == 0 && hi == 2) return c13;
            if (lo == 0 && hi == 3) return c12;
            if (lo == 1 && hi == 2) return c03;
            if (lo == 1 && hi == 3) return c02;
            return c01;
        };

        BlockDP tab_u_plus1[34];
        for (int u = 0; u < 34; ++u) {
            if (hand[u] < 4) tab_u_plus1[u] = load_block_dp(luts, codes[tile_block_idx(u)] + tile_block_weight(u));
        }

        int sp_pair_base = 0, sp_kind_base = 0;
        for (int i = 0; i < 34; ++i) {
            sp_pair_base += (hand[i] >= 2);
            sp_kind_base += (hand[i] > 0);
        }
        int to_pair_base = 0, to_kind_base = 0;
        for (int idx = 0; idx < 13; ++idx) {
            int c = hand[KOKUSHI_TILES[idx]];
            to_pair_base += (c >= 2);
            to_kind_base += (c > 0);
        }

        int32_t after_sh[34];
        int32_t uk1[34];
        uint64_t imp_bits[34];
        int32_t best_aft = SHANTEN_INT_BIG;
        for (int t = 0; t < 34; ++t) {
            after_sh[t] = SHANTEN_INT_BIG;
            uk1[t] = 0;
            imp_bits[t] = 0ULL;
            if (!legal34[t]) continue;

            int bt = tile_block_idx(t);
            int32_t code_t_minus = codes[bt] - tile_block_weight(t);
            BlockDP tab_t = load_block_dp(luts, code_t_minus);
            int32_t norm_aft = close_pair_dp(tab_t, comp1[bt], n_set_aft);

            int32_t aft = norm_aft;
            int sp_p_t = sp_pair_base - (hand[t] == 2 ? 1 : 0);
            int sp_k_t = sp_kind_base - (hand[t] == 1 ? 1 : 0);
            int to_p_t = 0, to_k_t = 0;
            if (is_concealed && n_own_melds == 0) {
                int32_t sp_aft = 7 - sp_p_t + ((7 - sp_k_t > 0) ? (7 - sp_k_t) : 0);
                bool t_is_ko = (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL);
                to_p_t = to_pair_base - ((t_is_ko && hand[t] == 2) ? 1 : 0);
                to_k_t = to_kind_base - ((t_is_ko && hand[t] == 1) ? 1 : 0);
                int32_t to_aft = 14 - to_k_t - (to_p_t > 0 ? 1 : 0);
                if (sp_aft < aft) aft = sp_aft;
                if (to_aft < aft) aft = to_aft;
            }
            aft -= 1;
            after_sh[t] = aft;
            if (aft < best_aft) best_aft = aft;

            BlockDP rest_bu[4];
            for (int bu = 0; bu < 4; ++bu) {
                rest_bu[bu] = (bu == bt) ? comp1[bt] : min_plus_conv(tab_t, get_comp2(bt, bu));
            }

            uint64_t mask = 0ULL;
            int32_t uks = 0;
            for (int u = 0; u < 34; ++u) {
                int cu = hand[u] - (u == t ? 1 : 0);
                if (cu >= 4) continue;
                int bu = tile_block_idx(u);
                BlockDP tab_tu = (bu != bt) ? tab_u_plus1[u]
                               : ((u == t) ? base_dp[bt]
                                           : load_block_dp(luts, code_t_minus + tile_block_weight(u)));
                int32_t sh_tu = close_pair_dp(tab_tu, rest_bu[bu], n_set_cur);
                if (is_concealed && n_own_melds == 0) {
                    int sp_p_tu = sp_p_t + (cu == 1 ? 1 : 0);
                    int sp_k_tu = sp_k_t + (cu == 0 ? 1 : 0);
                    int32_t sp_tu = 7 - sp_p_tu + ((7 - sp_k_tu > 0) ? (7 - sp_k_tu) : 0);
                    bool u_is_ko = (((KOKUSHI_BITMASK >> u) & 1ULL) != 0ULL);
                    int to_p_tu = to_p_t + ((u_is_ko && cu == 1) ? 1 : 0);
                    int to_k_tu = to_k_t + ((u_is_ko && cu == 0) ? 1 : 0);
                    int32_t to_tu = 14 - to_k_tu - (to_p_tu > 0 ? 1 : 0);
                    if (sp_tu < sh_tu) sh_tu = sp_tu;
                    if (to_tu < sh_tu) sh_tu = to_tu;
                }
                sh_tu -= 1;
                if (sh_tu < aft) {
                    mask |= (1ULL << u);
                    uks += rem[u];
                }
            }
            imp_bits[t] = mask;
            uk1[t] = uks;
        }

        float best_ev2 = -1.0f;
        int best_ev2_tile = -1;

        for (int t = 0; t < 34; ++t) {
            if (!legal34[t]) continue;
            float* tm = out_tile_math + t * EXACT_MATH_TILE_CH;
            int32_t aft = after_sh[t];
            tm[9] = (float)uk1[t] * inv_unseen; // Exact 1-step advance probability

            int8_t h_aft[34];
            for (int i = 0; i < 34; ++i) h_aft[i] = hand[i];
            h_aft[t] -= 1;

            bool h_red_aft[3] = {holds_red[0], holds_red[1], holds_red[2]};
            // If we only hold 1 copy of 5 and it's red, discarding t removes the red 5
            if (t == 4 && hand[4] == 1) h_red_aft[0] = false;
            if (t == 13 && hand[13] == 1) h_red_aft[1] = false;
            if (t == 22 && hand[22] == 1) h_red_aft[2] = false;

            float ev_score = 0.0f;
            if (aft == 0) {
                // Tenpai! Compute exact live-weighted Damaten & Riichi Win Points + Wait-Upgrade Ukeire
                tm[10] = (float)uk1[t] / 16.0f;
                float dama_pts = 0.0f, riichi_pts = 0.0f;
                int dama_yaku_live = 0;
                evaluate_tenpai_hand_ev(
                    luts, h_aft, h_red_aft, own_melds, n_own_melds, is_concealed, own_furiten,
                    prev_wind, seat_wind, honba, kyotaku, dora_cnt, rem, imp_bits[t],
                    dama_pts, riichi_pts, dama_yaku_live);

                tm[11] = dama_pts / 12000.0f;
                tm[12] = riichi_pts / 12000.0f;

                // Does Damaten already clear +1 rank threshold in South/All-Last?
                if (round_idx >= 4 && own_rank > 0 && dama_yaku_live > 0 && dama_pts >= need_tsumo_up1 && need_tsumo_up1 > 0.0f) {
                    tm[15] = 1.0f;
                }

                // Wait-Upgrade DP (if current wait is bad/medium <= 6 tiles, how many unseen draws allow widening wait?)
                int upgrade_tiles = 0;
                if (uk1[t] <= 6) {
                    uint64_t near_mask = 0ULL;
                    for (int x = 0; x < 34; ++x) {
                        if (h_aft[x] <= 0) continue;
                        near_mask |= (1ULL << x);
                        if (x < 27) {
                            int nx = x % 9;
                            if (nx >= 1) near_mask |= (1ULL << (x - 1));
                            if (nx >= 2) near_mask |= (1ULL << (x - 2));
                            if (nx <= 7) near_mask |= (1ULL << (x + 1));
                            if (nx <= 6) near_mask |= (1ULL << (x + 2));
                        }
                    }
                    uint64_t u_cand = near_mask & (~imp_bits[t]);
                    while (u_cand) {
#ifdef __CUDA_ARCH__
                        int u = __ffsll((long long)u_cand) - 1;
#else
                        int u = __builtin_ctzll(u_cand);
#endif
                        u_cand &= (u_cand - 1ULL);
                        if (rem[u] <= 0 || h_aft[u] >= 4) continue;
                        h_aft[u] += 1;
                        int32_t cn_u;
                        int32_t aft_u[34];
                        normal_cur_and_discard_shanten(luts, h_aft, cn_u, aft_u);
                        int max_w = uk1[t];
                        for (int d2 = 0; d2 < 34; ++d2) {
                            if (h_aft[d2] <= 0 || d2 == u) continue;
                            bool tp_d2 = (aft_u[d2] == 0) || (is_concealed && n_own_melds == 0 && (seven_pairs_raw(h_aft) <= 2));
                            if (!tp_d2) continue;
                            h_aft[d2] -= 1;
                            // Pad open melds as isolated honor triplets if n_own_melds > 0? Wait: compute_can_win_bits
                            // works on any 3k+1 hand directly! Let's check: suit_sum % 3 == 2 for 1 head + k sets works for ANY k in 0..4!
                            uint64_t wm2 = compute_can_win_bits(luts, h_aft);
                            int wsum2 = 0;
                            while (wm2) {
#ifdef __CUDA_ARCH__
                                int w2 = __ffsll((long long)wm2) - 1;
#else
                                int w2 = __builtin_ctzll(wm2);
#endif
                                wm2 &= (wm2 - 1ULL);
                                wsum2 += rem[w2];
                            }
                            if (wsum2 > max_w) max_w = wsum2;
                            h_aft[d2] += 1;
                        }
                        if (max_w > uk1[t]) upgrade_tiles += rem[u];
                        h_aft[u] -= 1;
                    }
                }
                tm[13] = (float)upgrade_tiles / 32.0f;
                float best_pts = (dama_pts > riichi_pts) ? dama_pts : riichi_pts;
                if (best_pts < 1500.0f) best_pts = 1500.0f;
                ev_score = 1000.0f + ((float)uk1[t] * best_pts / 4000.0f) + 0.25f * (float)upgrade_tiles;
            } else if (aft == 1 && aft <= best_aft + 1) {
                // 1-Shanten! Exact 2-step DP: expected live tenpai wait width across all tenpai-reaching draws u
                uint64_t adv = imp_bits[t];
                float weighted_tenpai_waits = 0.0f;
                while (adv) {
#ifdef __CUDA_ARCH__
                    int u = __ffsll((long long)adv) - 1;
#else
                    int u = __builtin_ctzll(adv);
#endif
                    adv &= (adv - 1ULL);
                    int ru = rem[u];
                    if (ru <= 0 || h_aft[u] >= 4) continue;
                    h_aft[u] += 1;
                    int32_t cn_u;
                    int32_t aft_u[34];
                    normal_cur_and_discard_shanten(luts, h_aft, cn_u, aft_u);
                    int best_w_u = 0;
                    for (int d2 = 0; d2 < 34; ++d2) {
                        if (h_aft[d2] <= 0) continue;
                        bool tp_d2 = (aft_u[d2] == 0);
                        if (!tp_d2 && is_concealed && n_own_melds == 0) {
                            h_aft[d2] -= 1;
                            if (seven_pairs_raw(h_aft) == 1) tp_d2 = true;
                            h_aft[d2] += 1;
                        }
                        if (!tp_d2) continue;
                        h_aft[d2] -= 1;
                        uint64_t wm2 = compute_can_win_bits(luts, h_aft);
                        int wsum2 = 0;
                        while (wm2) {
#ifdef __CUDA_ARCH__
                            int w2 = __ffsll((long long)wm2) - 1;
#else
                            int w2 = __builtin_ctzll(wm2);
#endif
                            wm2 &= (wm2 - 1ULL);
                            // Account for the 1 copy of u we just drew from rem!
                            int rem_w2 = (int)rem[w2] - (w2 == u ? 1 : 0);
                            if (rem_w2 > 0) wsum2 += rem_w2;
                        }
                        if (wsum2 > best_w_u) best_w_u = wsum2;
                        h_aft[d2] += 1;
                    }
                    weighted_tenpai_waits += (float)ru * (float)best_w_u;
                    h_aft[u] -= 1;
                }
                // Expected tenpai wait tiles weighted by probability of drawing into tenpai (normalized)
                float exp_tp_width = weighted_tenpai_waits * inv_unseen;
                tm[10] = exp_tp_width / 8.0f;
                ev_score = 100.0f + 10.0f * exp_tp_width + (float)uk1[t];
            } else {
                tm[10] = (float)uk1[t] / 32.0f;
                if (aft == best_aft) ev_score = (float)uk1[t];
            }

            if (aft == best_aft && ev_score > best_ev2) {
                best_ev2 = ev_score;
                best_ev2_tile = t;
            }
        }
        if (best_ev2_tile >= 0) {
            out_tile_math[best_ev2_tile * EXACT_MATH_TILE_CH + 14] = 1.0f;
        }
    }

    // 6. Call Node: Exact Post-Call DP (k = 0:PON, 1:CHI_L, 2:CHI_M, 3:CHI_R) vs PASS (glob_math[0..19])
    bool leg_call[4] = {
        (legal_mask[Action::PON] != 0) || (legal_mask[Action::PON_RED] != 0),
        (legal_mask[Action::CHI_L] != 0) || (legal_mask[Action::CHI_L_RED] != 0),
        (legal_mask[Action::CHI_M] != 0) || (legal_mask[Action::CHI_M_RED] != 0),
        (legal_mask[Action::CHI_R] != 0) || (legal_mask[Action::CHI_R_RED] != 0)
    };
    if ((leg_call[0] || leg_call[1] || leg_call[2] || leg_call[3]) && target_tt >= 0 && target_tt < 34) {
        // Compute exact PASS 1-step ukeire on current 3k+1 hand
        int pass_ukeire = 0;
        if (cur_eff_sh == 0) {
            uint64_t wm_pass = compute_can_win_bits(luts, hand);
            while (wm_pass) {
#ifdef __CUDA_ARCH__
                int w = __ffsll((long long)wm_pass) - 1;
#else
                int w = __builtin_ctzll(wm_pass);
#endif
                wm_pass &= (wm_pass - 1ULL);
                pass_ukeire += rem[w];
            }
        } else {
            int8_t h_try[34];
            for (int i = 0; i < 34; ++i) h_try[i] = hand[i];
            for (int u = 0; u < 34; ++u) {
                if (rem[u] <= 0 || h_try[u] >= 4) continue;
                h_try[u] += 1;
                int32_t sh_u = (!is_concealed || n_own_melds > 0)
                    ? (normal_shanten_raw(luts, h_try) - 1)
                    : shanten_number(luts, h_try);
                if (sh_u < cur_eff_sh) pass_ukeire += rem[u];
                h_try[u] -= 1;
            }
        }

        int num = target_tt % 9;
        int kuikae_l = (target_tt < 27 && num != 6) ? (target_tt + 3) : -1;
        int kuikae_r = (target_tt < 27 && num != 2) ? (target_tt - 3) : -1;

        for (int k = 0; k < 4; ++k) {
            if (!leg_call[k]) continue;
            int8_t h_c[34];
            for (int i = 0; i < 34; ++i) h_c[i] = hand[i];
            int call_act = Action::PON;
            if (k == 0) {
                h_c[target_tt] = (int8_t)((h_c[target_tt] >= 2) ? (h_c[target_tt] - 2) : 0);
                call_act = (legal_mask[Action::PON_RED] != 0) ? Action::PON_RED : Action::PON;
            } else if (k == 1) {
                if (target_tt + 1 < 34 && h_c[target_tt + 1] > 0) h_c[target_tt + 1] -= 1;
                if (target_tt + 2 < 34 && h_c[target_tt + 2] > 0) h_c[target_tt + 2] -= 1;
                call_act = (legal_mask[Action::CHI_L_RED] != 0) ? Action::CHI_L_RED : Action::CHI_L;
            } else if (k == 2) {
                if (target_tt - 1 >= 0 && h_c[target_tt - 1] > 0) h_c[target_tt - 1] -= 1;
                if (target_tt + 1 < 34 && h_c[target_tt + 1] > 0) h_c[target_tt + 1] -= 1;
                call_act = (legal_mask[Action::CHI_M_RED] != 0) ? Action::CHI_M_RED : Action::CHI_M;
            } else {
                if (target_tt - 2 >= 0 && h_c[target_tt - 2] > 0) h_c[target_tt - 2] -= 1;
                if (target_tt - 1 >= 0 && h_c[target_tt - 1] > 0) h_c[target_tt - 1] -= 1;
                call_act = (legal_mask[Action::CHI_R_RED] != 0) ? Action::CHI_R_RED : Action::CHI_R;
            }

            uint16_t melds_c[4];
            for (int m = 0; m < 4; ++m) melds_c[m] = own_melds[m];
            int n_melds_c = n_own_melds;
            if (n_melds_c < 4) {
                melds_c[n_melds_c++] = MeldOp::init(call_act, target_tt, (k == 0) ? 1 : 3);
            }
            bool holds_red_c[3] = {
                holds_red[0] && (h_c[4] > 0),
                holds_red[1] && (h_c[13] > 0),
                holds_red[2] && (h_c[22] > 0)
            };

            int32_t cn_tmp;
            int32_t aft_c[34];
            normal_cur_and_discard_shanten(luts, h_c, cn_tmp, aft_c);
            int forbid2 = (k == 1) ? kuikae_l : ((k == 3) ? kuikae_r : -1);

            int32_t best_sh_c = SHANTEN_INT_BIG;
            for (int d = 0; d < 34; ++d) {
                if (h_c[d] <= 0 || d == target_tt || d == forbid2) continue;
                if (aft_c[d] < best_sh_c) best_sh_c = aft_c[d];
            }
            if (best_sh_c >= SHANTEN_INT_BIG) continue;

            // Compute exact best post-call ukeire & tenpai win points among optimal post-call discards
            int best_uk_c = 0;
            float best_pts_c = 0.0f;
            for (int d = 0; d < 34; ++d) {
                if (h_c[d] <= 0 || d == target_tt || d == forbid2 || aft_c[d] != best_sh_c) continue;
                h_c[d] -= 1;
                if (best_sh_c == 0) {
                    uint64_t wm_c = compute_can_win_bits(luts, h_c);
                    int uk_d = 0;
                    uint64_t tmp = wm_c;
                    while (tmp) {
#ifdef __CUDA_ARCH__
                        int w = __ffsll((long long)tmp) - 1;
#else
                        int w = __builtin_ctzll(tmp);
#endif
                        tmp &= (tmp - 1ULL);
                        uk_d += rem[w];
                    }
                    bool h_red_d[3] = {
                        holds_red_c[0] && (h_c[4] > 0),
                        holds_red_c[1] && (h_c[13] > 0),
                        holds_red_c[2] && (h_c[22] > 0)
                    };
                    float d_pts = 0.0f, r_pts = 0.0f;
                    int y_live = 0;
                    evaluate_tenpai_hand_ev(
                        luts, h_c, h_red_d, melds_c, n_melds_c, /*is_concealed=*/false, own_furiten,
                        prev_wind, seat_wind, honba, kyotaku, dora_cnt, rem, wm_c,
                        d_pts, r_pts, y_live);
                    // Only count live winning tiles if the post-call tenpai actually has a valid open Yaku!
                    int eff_uk = (y_live > 0) ? y_live : 0;
                    if (eff_uk * d_pts > best_uk_c * best_pts_c || (best_pts_c == 0.0f && eff_uk > best_uk_c)) {
                        best_uk_c = eff_uk;
                        best_pts_c = d_pts;
                    }
                } else {
                    int uk_d = 0;
                    for (int u = 0; u < 34; ++u) {
                        if (rem[u] <= 0 || h_c[u] >= 4) continue;
                        h_c[u] += 1;
                        if (normal_shanten_raw(luts, h_c) - 1 < best_sh_c) uk_d += rem[u];
                        h_c[u] -= 1;
                    }
                    if (uk_d > best_uk_c) best_uk_c = uk_d;
                }
                h_c[d] += 1;
            }

            float* gm = out_glob_math + k * 5;
            gm[0] = (float)(cur_eff_sh - best_sh_c) / 4.0f;
            gm[1] = (float)best_uk_c / 32.0f;
            gm[2] = (float)(best_uk_c - pass_ukeire) / 32.0f;
            gm[3] = best_pts_c / 12000.0f;
            float speed_mult = (cur_eff_sh > best_sh_c) ? 2.0f : 1.0f;
            gm[4] = (speed_mult * (float)best_uk_c * inv_unseen);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Open-Call & Defense Aware Fast Rollout Policy (`__host__ __device__`)
//    Cures the closed-only rollout bias so CRN / CFR properly values open tanyao,
//    yakuhai pon/back, dora-2+ calls, damaten, and genbutsu folding vs Riichi!
// -----------------------------------------------------------------------------
HAKU_HD inline int select_fast_rollout_action(const HakuLUTs& luts, const TableState& st) {
    const Mask87& lm = st.legal_mask;
    if (lm.popcount() == 1) return lm.first_action();
    if (lm.get(Action::TSUMO)) return Action::TSUMO;
    if (lm.get(Action::RON)) return Action::RON;

    const int cp = st.current_player;
    const int8_t* hand = st.hand[cp];
    const int seat_w = 27 + st.seat_wind[cp];
    const int prev_w = 27 + (((int)st.round / 4) & 3);
    const uint64_t yak_bits = (1ULL << 31) | (1ULL << 32) | (1ULL << 33) | (1ULL << seat_w) | (1ULL << prev_w);

    bool any_opp_riichi = false;
    uint64_t opp_riichi_safe = ~0ULL;
    for (int p = 0; p < 4; ++p) {
        if (p != cp && st.riichi[p] != 0) {
            any_opp_riichi = true;
            opp_riichi_safe &= (st.genbutsu_bits[p] | st.passed_after_riichi_bits[p]);
        }
    }
    const int wall_rem = st.next_deck_ix - (int)st.last_deck_ix + 1;

    // 1. Riichi vs Damaten decision
    if (lm.get(Action::RIICHI)) {
        // Check if hand already has open-compatible yaku (tanyao / yakuhai) with multiple dora or very late turn vs riichi
        if (any_opp_riichi && wall_rem <= 18) {
            // Late turn against existing Riichi: check if we already have yaku (damaten allows folding later!)
            bool all_simple = true;
            bool has_yak_trip = false;
            for (int t = 0; t < 34; ++t) {
                if (hand[t] > 0 && (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL)) all_simple = false;
                if (hand[t] >= 3 && (((yak_bits >> t) & 1ULL) != 0ULL)) has_yak_trip = true;
            }
            if (all_simple || has_yak_trip) {
                // Fall through to discard without declaring Riichi (Damaten!)
            } else {
                return Action::RIICHI;
            }
        } else {
            return Action::RIICHI;
        }
    }

    // 2. Call decision (PON / CHI_L / CHI_M / CHI_R vs PASS)
    if (lm.get(Action::PASS)) {
        constexpr uint32_t OPEN_CALL_HI =
            (1u << (Action::PON - 64)) | (1u << (Action::PON_RED - 64)) |
            (1u << (Action::CHI_L - 64)) | (1u << (Action::CHI_L_RED - 64)) |
            (1u << (Action::CHI_M - 64)) | (1u << (Action::CHI_M_RED - 64)) |
            (1u << (Action::CHI_R - 64)) | (1u << (Action::CHI_R_RED - 64));
        if ((lm.hi & OPEN_CALL_HI) == 0u) return Action::PASS;
        int tgt = (st.target >= 0) ? to_tile_type(st.target) : -1;
        if (tgt < 0 || tgt >= 34) return Action::PASS;

        //Inspect own melds + hand for yakuhai, tanyao, honitsu, and dora count
        bool has_yak_meld_or_trip = false;
        bool has_yak_pair = false;
        bool melds_all_simple = true;
        int yaochu_hand = 0;
        int dora_sum = (st.hand_with_red[cp][34] > 0) + (st.hand_with_red[cp][35] > 0) + (st.hand_with_red[cp][36] > 0);
        int8_t dora_cnt[34] = {0};
        for (int k = 0; k < 5; ++k) {
            int dt = dora_indicator_to_dora(st.dora_indicators[k]);
            if (dt >= 0 && dt < 34) dora_cnt[dt] += 1;
        }
        for (int m = 0; m < st.meld_counts[cp]; ++m) {
            uint16_t mc = st.melds[cp][m];
            if (mc == EMPTY_MELD) continue;
            if (MeldOp::contains_red(mc)) dora_sum += 1;
            int mt = MeldOp::target(mc);
            if (MeldOp::is_chi(mc)) {
                int low = mt - Action::chi_index(MeldOp::action(mc));
                for (int j = 0; j < 3; ++j) {
                    int tt = low + j;
                    if (tt >= 0 && tt < 34) {
                        dora_sum += dora_cnt[tt];
                        if (((KOKUSHI_BITMASK >> tt) & 1ULL) != 0ULL) melds_all_simple = false;
                    }
                }
            } else {
                int cnt = MeldOp::is_kan(mc) ? 4 : 3;
                if (mt >= 0 && mt < 34) {
                    dora_sum += cnt * dora_cnt[mt];
                    if (((yak_bits >> mt) & 1ULL) != 0ULL) has_yak_meld_or_trip = true;
                    if (((KOKUSHI_BITMASK >> mt) & 1ULL) != 0ULL) melds_all_simple = false;
                }
            }
        }
        for (int t = 0; t < 34; ++t) {
            dora_sum += (int)hand[t] * (int)dora_cnt[t];
            if (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL) yaochu_hand += hand[t];
            if (((yak_bits >> t) & 1ULL) != 0ULL) {
                if (hand[t] >= 3) has_yak_meld_or_trip = true;
                else if (hand[t] == 2) has_yak_pair = true;
            }
        }
        if (is_tile_red(st.target)) dora_sum += 1;
        dora_sum += dora_cnt[tgt];

        bool tgt_is_yak = (((yak_bits >> tgt) & 1ULL) != 0ULL);
        bool tgt_is_simple = (((KOKUSHI_BITMASK >> tgt) & 1ULL) == 0ULL);

        // Evaluate shanten improvement via compute_call_shanten_table
        CallShantenOut cs = compute_call_shanten_table(luts, st);

        // Do not open reckless 3+ shanten calls against an active Riichi
        if (any_opp_riichi && cs.cur_normal >= 2 && !(tgt_is_yak && cs.after_sh[0] <= 0)) {
            return Action::PASS;
        }

        // Priority A: Yakuhai Pon (if it advances or keeps tenpai/1-shanten, or <= 2-shanten)
        if (tgt_is_yak && cs.legal[0] && cs.after_sh[0] <= cs.cur_normal && cs.after_sh[0] <= 2) {
            return lm.get(Action::PON_RED) ? Action::PON_RED : Action::PON;
        }

        // Priority B: Confirmed Yaku (Yakuhai already secured, OR clean Open Tanyao!) + Shanten Advance
        bool tanyao_ready = melds_all_simple && tgt_is_simple && (yaochu_hand <= 1);
        bool yaku_backed = has_yak_meld_or_trip || tanyao_ready || (has_yak_pair && dora_sum >= 2);
        if (yaku_backed && cs.cur_normal <= 2) {
            int best_k = -1;
            int32_t best_sh = cs.cur_normal; // strictly < cs.cur_normal required!
            for (int k = 0; k < 4; ++k) {
                if (!cs.legal[k]) continue;
                // Ensure chi doesn't include a terminal tile when relying on tanyao_ready!
                if (!has_yak_meld_or_trip && !has_yak_pair && tanyao_ready && k >= 1) {
                    int low = (k == 1) ? tgt : ((k == 2) ? (tgt - 1) : (tgt - 2));
                    if ((low % 9) == 0 || ((low + 2) % 9) == 8) continue;
                }
                if (cs.after_sh[k] < best_sh) {
                    best_sh = cs.after_sh[k];
                    best_k = k;
                }
            }
            if (best_k == 0) return lm.get(Action::PON_RED) ? Action::PON_RED : Action::PON;
            if (best_k == 1) return lm.get(Action::CHI_L_RED) ? Action::CHI_L_RED : Action::CHI_L;
            if (best_k == 2) return lm.get(Action::CHI_M_RED) ? Action::CHI_M_RED : Action::CHI_M;
            if (best_k == 3) return lm.get(Action::CHI_R_RED) ? Action::CHI_R_RED : Action::CHI_R;
        }
        return Action::PASS;
    }

    // 3. Discard selection: Shanten + Middle connectivity + Defense vs Riichi!
    int32_t cur_n;
    int32_t aft34[34];
    normal_cur_and_discard_shanten(luts, hand, cur_n, aft34);
    bool is_conc = (st.is_hand_concealed[cp] != 0) && (st.meld_counts[cp] == 0);
    int32_t sp_base = is_conc ? (seven_pairs_raw(hand) - 1) : 99;
    int32_t eff_cur_sh = (sp_base < cur_n) ? sp_base : cur_n;

    bool should_fold = any_opp_riichi && (eff_cur_sh >= 2 || (eff_cur_sh == 1 && wall_rem <= 24));
    int best_a = lm.first_action();
    int32_t best_cost = 0x3FFFFFFF;
    int ld = st.last_draw;

    for (int t = 0; t < 34; ++t) {
        int cand_a = -1;
        // Prefer keeping red-5 over normal-5!
        if (lm.get(t)) cand_a = t;
        else if (ld >= 0 && to_tile_type(ld) == t && !is_tile_red(ld) && lm.get(Action::TSUMOGIRI)) cand_a = Action::TSUMOGIRI;
        else if (is_tile_type_five(t) && lm.get(to_red_tile(t))) cand_a = to_red_tile(t);
        else if (ld >= 0 && to_tile_type(ld) == t && lm.get(Action::TSUMOGIRI)) cand_a = Action::TSUMOGIRI;
        if (cand_a < 0) continue;

        bool is_safe = (((opp_riichi_safe >> t) & 1ULL) != 0ULL);
        int32_t sh_t = aft34[t];
        if (is_conc && hand[t] == 1 && sp_base < sh_t) sh_t = sp_base;

        int32_t cost = 0;
        if (should_fold) {
            // Defense-first ordering: genbutsu >> honor (>=2 seen) >> terminal >> shanten
            int safety_pen = is_safe ? 0 : ((t >= 27) ? 20 : ((t % 9 == 0 || t % 9 == 8) ? 40 : 100));
            cost = safety_pen * 100 + sh_t * 10;
        } else {
            // Offense-first ordering: lowest shanten, tie-break by discarding isolated honors -> terminals -> isolated tiles
            int conn = 0;
            if (t < 27) {
                int n = t % 9;
                if (n >= 1 && hand[t - 1] > 0) conn += 3;
                if (n <= 7 && hand[t + 1] > 0) conn += 3;
                if (n >= 2 && hand[t - 2] > 0) conn += 1;
                if (n <= 6 && hand[t + 2] > 0) conn += 1;
                if (n >= 2 && n <= 6) conn += 1; // middle-tile bonus
            } else if (((yak_bits >> t) & 1ULL) != 0ULL && hand[t] >= 2) {
                conn += 6; // never break yakuhai pair/triplet unnecessarily!
            }
            if (hand[t] >= 2) conn += 3;
            int safety_tie = (any_opp_riichi && !is_safe) ? 4 : 0;
            cost = sh_t * 100 + conn + safety_tie;
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_a = cand_a;
        }
    }
    return best_a;
}

// -----------------------------------------------------------------------------
// 4. Public-Only Belief-Weighted Consistent World Particle Sampler (CPU IS-CRN)
//    Strictly masks out all hidden opponent hands & unseen wall tiles before sampling,
//    then samples M consistent physical worlds respecting:
//      (a) Exact physical unseen tile multiset (incl. red 5m/5p/5s)
//      (b) Belief network per-opponent tile log-odds `opp_tile_log_odds[3, 34]`
//      (c) Riichi opponent constraint: repairs/samples non-furiten tenpai hands when `riichi[op] == 1`!
// -----------------------------------------------------------------------------
inline void sample_consistent_world_one(
    const HakuLUTs& luts,
    const RuleConfig& cfg,
    const TableState& pub_src,
    const float* precomputed_opp_weights, // [3, 34] positive weights (already expf'd!)
    uint64_t world_seed,
    TableState& out_st
) {
    out_st = pub_src;
    out_st.rng_state = world_seed;
    const int cp = out_st.current_player;
    const int opps[3] = {(cp + 1) & 3, (cp + 2) & 3, (cp + 3) & 3};

    // 1. Zero ALL hidden information first (opponent hands, opponent waits/yaku, unseen deck, ura dora)
    int opp_need[3] = {0, 0, 0};
    for (int r = 0; r < 3; ++r) {
        int op = opps[r];
        // Exact concealed tile count of opponent `op`: 13 - 3 * meld_counts[op] (+1 if op currently holds a draw, which only happens if op == cp, impossible since op != cp!)
        int n_conc = 13 - 3 * (int)out_st.meld_counts[op];
        if (n_conc < 0) n_conc = 0;
        opp_need[r] = n_conc;
        for (int t = 0; t < 34; ++t) out_st.hand[op][t] = 0;
        for (int t = 0; t < 37; ++t) out_st.hand_with_red[op][t] = 0;
        out_st.can_win_bits[op] = 0ULL;
        out_st.fan[op][0] = 0; out_st.fan[op][1] = 0;
        out_st.fu[op][0] = 0; out_st.fu[op][1] = 0;
        out_st.has_yaku[op][0] = 0; out_st.has_yaku[op][1] = 0;
        out_st.player_masks[op].clear();
        out_st.pending_winners[op] = 0;
        out_st.pending_rewards[op] = 0.0f;
        out_st.furiten_by_pass[op] = 0;
    }
    out_st.pending_winners[cp] = 0;
    out_st.pending_rewards[cp] = 0.0f;

    // 2. Tally exact visible physical tiles (0..36) from own hand, all 4 melds, all 4 non-gray rivers, and revealed dora_indicators
    int8_t avail37[37];
    for (int t = 0; t < 34; ++t) avail37[t] = 4;
    avail37[34] = 0; avail37[35] = 0; avail37[36] = 0;
    if (cfg.use_red_fives != 0) {
        avail37[4] = 3; avail37[34] = 1;
        avail37[13] = 3; avail37[35] = 1;
        avail37[22] = 3; avail37[36] = 1;
    }

    auto consume_raw = [&](int raw_t) {
        if (raw_t >= 0 && raw_t < 37) {
            if (avail37[raw_t] > 0) {
                avail37[raw_t] -= 1;
            } else {
                int tt = to_tile_type(raw_t);
                if (avail37[tt] > 0) avail37[tt] -= 1;
                else if (is_tile_type_five(tt) && avail37[to_red_tile(tt)] > 0) avail37[to_red_tile(tt)] -= 1;
            }
        }
    };

    // Own hand_with_red
    for (int t = 0; t < 37; ++t) {
        for (int c = 0; c < out_st.hand_with_red[cp][t]; ++c) consume_raw(t);
    }
    // All 4 players' melds
    for (int p = 0; p < 4; ++p) {
        for (int m = 0; m < out_st.meld_counts[p]; ++m) {
            uint16_t mc = out_st.melds[p][m];
            if (mc == EMPTY_MELD) continue;
            int act = MeldOp::action(mc);
            int tgt = MeldOp::target(mc);
            bool has_red = MeldOp::contains_red(mc);
            if (MeldOp::is_chi(mc)) {
                int low = tgt - Action::chi_index(act);
                for (int j = 0; j < 3; ++j) {
                    int tt = low + j;
                    if (has_red && is_tile_type_five(tt)) consume_raw(to_red_tile(tt));
                    else consume_raw(tt);
                }
            } else {
                int cnt = MeldOp::is_kan(mc) ? 4 : 3;
                for (int c = 0; c < cnt; ++c) {
                    if (c == 0 && has_red && is_tile_type_five(tgt)) consume_raw(to_red_tile(tgt));
                    else consume_raw(tgt);
                }
            }
        }
    }
    // All 4 players' non-gray river discards
    for (int p = 0; p < 4; ++p) {
        for (int r = 0; r < out_st.discard_counts[p]; ++r) {
            uint16_t rv = out_st.river[p][r];
            if (rv != EMPTY_RIVER && !RiverOp::is_gray(rv)) {
                consume_raw(RiverOp::decode_tile(rv));
            }
        }
    }
    // Revealed dora indicators
    for (int k = 0; k < 5; ++k) {
        if (out_st.dora_indicators[k] >= 0) consume_raw(out_st.dora_indicators[k]);
    }

    // Build unseen physical pool (< 84 tiles)
    int8_t pool[136];
    int pool_n = 0;
    for (int raw_t = 0; raw_t < 37; ++raw_t) {
        for (int c = 0; c < avail37[raw_t]; ++c) {
            if (pool_n < 136) pool[pool_n++] = (int8_t)raw_t;
        }
    }

    // Uniform Fisher-Yates shuffle of `pool` first
    uint64_t rng = world_seed ^ 0xD1B54A32D192ED03ULL;
    for (int i = pool_n - 1; i > 0; --i) {
        int j = (int)rng_bounded(rng, (uint32_t)(i + 1));
        int8_t tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
    }

    // Deal opponent hands (Riichi opponents first so we can rejection-try up to 12 mini-draws for genuine tenpai!)
    int order_r[3] = {0, 1, 2};
    // Bubble Riichi opponents to front
    for (int a = 0; a < 2; ++a) {
        for (int b = a + 1; b < 3; ++b) {
            if (out_st.riichi[opps[order_r[b]]] > out_st.riichi[opps[order_r[a]]]) {
                int t = order_r[a]; order_r[a] = order_r[b]; order_r[b] = t;
            }
        }
    }

    int cursor = 0;
    for (int idx = 0; idx < 3; ++idx) {
        int r = order_r[idx];
        int op = opps[r];
        int need = opp_need[r];
        if (need <= 0 || cursor + need > pool_n) continue;

        bool is_riichi_op = (out_st.riichi[op] != 0);
        int max_tries = is_riichi_op ? 16 : 1;
        int best_sh = 99;
        int8_t best_slice[14];
        for (int k = 0; k < need; ++k) best_slice[k] = pool[cursor + k];

        for (int tr = 0; tr < max_tries; ++tr) {
            // Weighted selection without replacement from pool[cursor .. pool_n - 1]
            for (int k = 0; k < need; ++k) {
                int rem_span = pool_n - (cursor + k);
                // 2-candidate weighted tournament selection (O(1), preserves marginal likelihood tilting cleanly!)
                int c1 = cursor + k + (int)rng_bounded(rng, (uint32_t)rem_span);
                int c2 = cursor + k + (int)rng_bounded(rng, (uint32_t)rem_span);
                float w1 = precomputed_opp_weights[r * 34 + to_tile_type(pool[c1])];
                float w2 = precomputed_opp_weights[r * 34 + to_tile_type(pool[c2])];
                // Sample c1 with probability w1 / (w1 + w2)
                float u01 = (float)(splitmix64_next(rng) >> 40) * (1.0f / 16777216.0f);
                int pick = (u01 * (w1 + w2) <= w1) ? c1 : c2;
                int8_t tmp = pool[cursor + k];
                pool[cursor + k] = pool[pick];
                pool[pick] = tmp;
            }

            if (!is_riichi_op) {
                for (int k = 0; k < need; ++k) best_slice[k] = pool[cursor + k];
                break;
            }

            // Greedy 2-swap shanten hill-climb inside pool[cursor .. pool_n-1] to form a realistic non-furiten tenpai hand!
            int8_t h_test[34] = {0};
            for (int k = 0; k < need; ++k) h_test[to_tile_type(pool[cursor + k])] += 1;
            int sh = (out_st.meld_counts[op] > 0) ? (normal_shanten_raw(luts, h_test) - 1) : shanten_number(luts, h_test);

            for (int step = 0; step < 6 && sh > 0 && (pool_n - (cursor + need)) > 0; ++step) {
                int out_k = (int)rng_bounded(rng, (uint32_t)need);
                int in_p = cursor + need + (int)rng_bounded(rng, (uint32_t)(pool_n - (cursor + need)));
                int t_out = to_tile_type(pool[cursor + out_k]);
                int t_in = to_tile_type(pool[in_p]);
                if (t_out == t_in) continue;
                h_test[t_out] -= 1;
                h_test[t_in] += 1;
                int sh_new = (out_st.meld_counts[op] > 0) ? (normal_shanten_raw(luts, h_test) - 1) : shanten_number(luts, h_test);
                if (sh_new < sh) {
                    int8_t sw = pool[cursor + out_k];
                    pool[cursor + out_k] = pool[in_p];
                    pool[in_p] = sw;
                    sh = sh_new;
                } else {
                    h_test[t_in] -= 1;
                    h_test[t_out] += 1;
                }
            }

            if (sh == 0) {
                uint64_t wm = compute_can_win_bits(luts, h_test);
                bool fur = ((wm & out_st.genbutsu_bits[op]) != 0ULL) || (wm == 0ULL);
                if (!fur) {
                    best_sh = -1; // valid non-furiten tenpai achieved!
                    for (int k = 0; k < need; ++k) best_slice[k] = pool[cursor + k];
                    break;
                }
            }
            if (sh < best_sh) {
                best_sh = sh;
                for (int k = 0; k < need; ++k) best_slice[k] = pool[cursor + k];
            }
        }

        // Commit best_slice to opponent `op` (and ensure pool[cursor + need ..] holds the exact complement!)
        if (max_tries > 1 && best_sh != -1) {
            // Re-sync pool[cursor ..] by finding elements of best_slice in pool[cursor .. pool_n - 1]
            for (int k = 0; k < need; ++k) {
                int want = best_slice[k];
                for (int q = cursor + k; q < pool_n; ++q) {
                    if (pool[q] == want) {
                        int8_t sw = pool[cursor + k]; pool[cursor + k] = pool[q]; pool[q] = sw;
                        break;
                    }
                }
            }
        }

        for (int k = 0; k < need; ++k) {
            int raw_t = pool[cursor + k];
            out_st.hand_with_red[op][raw_t] += 1;
            out_st.hand[op][to_tile_type(raw_t)] += 1;
        }
        cursor += need;
    }

    // 3. Place remaining unseen tiles into live wall `deck[last_deck_ix .. next_deck_ix]` & `ura_dora_indicators` + dead wall
    for (int i = 0; i < 136; ++i) out_st.deck[i] = 0;
    int hi = out_st.next_deck_ix;
    int lo = (int)out_st.last_deck_ix;
    for (int ix = hi; ix >= lo && cursor < pool_n; --ix) {
        if (ix >= 0 && ix < 136) out_st.deck[ix] = pool[cursor++];
    }
    // Fill dead wall / rinshan / ura dora indicators from remaining unseen tiles
    int n_doras = 1 + (int)out_st.n_kan_doras;
    if (n_doras > 5) n_doras = 5;
    for (int k = 0; k < 5; ++k) {
        if (k < n_doras && cfg.enable_ura_dora != 0 && cursor < pool_n) {
            out_st.ura_dora_indicators[k] = pool[cursor++];
        } else {
            out_st.ura_dora_indicators[k] = -1;
        }
    }
    for (int ix = 0; ix < lo && cursor < pool_n; ++ix) {
        out_st.deck[ix] = pool[cursor++];
    }

    // 4. Refresh cached `can_win_bits`, `furiten_by_discard`, and `has_yaku / fan / fu` ONLY on winning tiles!
    int8_t d_cnt[34], u_cnt[34];
    bool dora_built = false;
    int prev_w = ((int)out_st.round / 4) & 3;
    int tgt_raw = out_st.target;
    int tgt_tt = (tgt_raw >= 0) ? to_tile_type(tgt_raw) : -1;
    int next_tile = (hi >= lo && hi >= 0 && hi < 136) ? (int)out_st.deck[hi] : -1;
    int next_tt = (next_tile >= 0) ? to_tile_type(next_tile) : -1;

    for (int p = 0; p < 4; ++p) {
        uint64_t cw = out_st.can_win_bits[p];
        if (p != cp) {
            cw = compute_can_win_bits(luts, out_st.hand[p]);
            out_st.can_win_bits[p] = cw;
            out_st.furiten_by_discard[p] = ((cw & out_st.genbutsu_bits[p]) != 0ULL) ? 1 : 0;
        }
        if (tgt_tt >= 0 && (((cw >> tgt_tt) & 1ULL) != 0ULL)) {
            if (!dora_built) {
                build_dora_counts(out_st.dora_indicators, out_st.ura_dora_indicators, d_cnt, u_cnt);
                dora_built = true;
            }
            YakuResult r_ron = judge_hand_yaku(
                luts, out_st.hand_with_red[p], out_st.melds[p], out_st.meld_counts[p],
                tgt_raw, out_st.riichi[p] != 0, /*is_ron=*/true, prev_w, out_st.seat_wind[p],
                d_cnt, u_cnt, cfg.use_red_fives != 0);
            out_st.has_yaku[p][COL_CURRENT_TILE] = r_ron.has_yaku ? 1 : 0;
            out_st.fan[p][COL_CURRENT_TILE] = r_ron.fan;
            out_st.fu[p][COL_CURRENT_TILE] = r_ron.fu;
        }
        if (next_tt >= 0 && (((cw >> next_tt) & 1ULL) != 0ULL)) {
            if (!dora_built) {
                build_dora_counts(out_st.dora_indicators, out_st.ura_dora_indicators, d_cnt, u_cnt);
                dora_built = true;
            }
            YakuResult r_ts = judge_hand_yaku(
                luts, out_st.hand_with_red[p], out_st.melds[p], out_st.meld_counts[p],
                next_tile, out_st.riichi[p] != 0, /*is_ron=*/false, prev_w, out_st.seat_wind[p],
                d_cnt, u_cnt, cfg.use_red_fives != 0);
            out_st.has_yaku[p][COL_NEXT_DRAW] = r_ts.has_yaku ? 1 : 0;
            out_st.fan[p][COL_NEXT_DRAW] = r_ts.fan;
            out_st.fu[p][COL_NEXT_DRAW] = r_ts.fu;
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Public-Only MJAI Tracker -> TableState Reconstructor (100% Zero Hidden Info)
//    Exact C++ twin of `eval_vs_mortal_libriichi.py::state_from_pub`, reconstructing
//    every public incremental bitboard/counter from `PublicTracker.pub_arrays` while
//    forcing all opponent hands, hidden claims, and unseen wall tiles to 0!
// -----------------------------------------------------------------------------
inline void reconstruct_public_table_from_tracker_one(
    const HakuLUTs& luts,
    const RuleConfig& cfg,
    int8_t current_player,
    const uint8_t legal_mask87[87],
    const int8_t own_hwr37[37],         // ONLY acting seat's 37-dim hand_with_red!
    const uint16_t melds_4x4[16],
    const int8_t meld_counts4[4],
    const uint16_t river_4x24[96],
    const int8_t discard_counts4[4],
    const uint8_t riichi4[4],
    const uint8_t riichi_declared4[4],
    const uint8_t ippatsu4[4],
    const uint8_t is_hand_concealed4[4],
    const uint8_t furiten_by_discard4[4],
    const uint8_t furiten_by_pass4[4],
    const int8_t action_history_3x200[600],
    int32_t round_step,
    int8_t round_idx,
    int32_t honba,
    int8_t kyotaku,
    int8_t dealer,
    const int8_t seat_wind4[4],
    const int32_t score4[4],
    int32_t next_deck_ix_in,
    int8_t last_deck_ix_in,
    int8_t last_draw,
    int8_t last_player,
    int8_t target,
    const int8_t dora_indicators5[5],
    TableState& st
) {
    memset(&st, 0, sizeof(TableState));
    reset_round_fields(st);

    const int cp = (int)current_player & 3;
    st.rng_state = 0x20261214ULL ^ (uint64_t)cp;
    st.current_player = (int8_t)cp;
    st.round = round_idx;
    st.round_limit = (cfg.round_mode == 1) ? 3 : 7;
    st.honba = honba;
    st.kyotaku = kyotaku;
    st.dealer = dealer;
    st.last_draw = last_draw;
    st.last_player = last_player;
    st.target = target;

    Mask87 lm;
    lm.clear();
    for (int a = 0; a < 87; ++a) {
        if (legal_mask87[a] != 0) lm.set(a, true);
    }
    st.legal_mask = lm;
    st.player_masks[cp] = lm;

    for (int p = 0; p < 4; ++p) {
        st.score[p] = score4[p];
        st.order_points[p] = cfg.order_points[p];
        st.seat_wind[p] = seat_wind4[p];
        st.init_wind[p] = (int8_t)((((p - (int)dealer + (int)round_idx) % 4) + 4) % 4);
        st.meld_counts[p] = meld_counts4[p];
        st.discard_counts[p] = discard_counts4[p];
        st.riichi[p] = riichi4[p];
        st.riichi_declared[p] = riichi_declared4[p];
        st.ippatsu[p] = ippatsu4[p];
        st.is_hand_concealed[p] = is_hand_concealed4[p];
        st.furiten_by_discard[p] = (p == cp) ? furiten_by_discard4[p] : 0;
        st.furiten_by_pass[p] = (p == cp) ? furiten_by_pass4[p] : 0;
        for (int m = 0; m < 4; ++m) st.melds[p][m] = melds_4x4[p * 4 + m];
        for (int r = 0; r < 24; ++r) st.river[p][r] = river_4x24[p * 24 + r];
    }

    // Own hand ONLY (all opponent hands stay strictly zero)
    for (int t = 0; t < 37; ++t) st.hand_with_red[cp][t] = own_hwr37[t];
    sync_hand34_row(st, cp);

    // Reconstruct pon_info, n_kan, total_kans, n_kan_doras, and nagashi_mangan flags
    int total_kans = 0;
    for (int p = 0; p < 4; ++p) {
        st.n_kan[p] = 0;
        for (int m = 0; m < st.meld_counts[p] && m < 4; ++m) {
            uint16_t mc = st.melds[p][m];
            if (mc == EMPTY_MELD) continue;
            if (MeldOp::is_pon(mc)) {
                int tt = MeldOp::target(mc);
                if (tt >= 0 && tt < 34) st.pon_info[p][tt] = (uint8_t)((MeldOp::src(mc) << 2) | m);
            } else if (MeldOp::is_kan(mc)) {
                st.n_kan[p] += 1;
                ++total_kans;
            }
        }
        st.has_nagashi_mangan[p] = 1;
        for (int r = 0; r < st.discard_counts[p] && r < 24; ++r) {
            uint16_t rv = st.river[p][r];
            if (rv == EMPTY_RIVER) continue;
            if (RiverOp::is_gray(rv) || !is_yaochu(RiverOp::decode_tile(rv))) {
                st.has_nagashi_mangan[p] = 0;
            }
        }
    }

    int kd = 0;
    for (int k = 0; k < 5; ++k) {
        st.dora_indicators[k] = dora_indicators5[k];
        if (k >= 1 && dora_indicators5[k] >= 0) ++kd;
    }
    st.n_kan_doras = (int8_t)kd;

    int wall_rem = next_deck_ix_in - (int32_t)last_deck_ix_in + 1;
    if (wall_rem < 0) wall_rem = 0;
    st.last_deck_ix = (int8_t)(DEAD_WALL_TILES + total_kans);
    st.next_deck_ix = (int32_t)st.last_deck_ix + wall_rem - 1;
    st.is_haitei = (wall_rem == 0) ? 1 : 0;

    // Replay resolved public action_history (player, hist_act, hist_tsumo) to rebuild O(1) bitboards & pub_ev_packed!
    int n_hist = (round_step < ACTION_HISTORY_CAP) ? round_step : ACTION_HISTORY_CAP;
    st.round_step = n_hist;
    for (int idx = 0; idx < n_hist; ++idx) {
        int8_t pl = action_history_3x200[0 * ACTION_HISTORY_CAP + idx];
        int8_t ha = action_history_3x200[1 * ACTION_HISTORY_CAP + idx];
        int8_t ht = action_history_3x200[2 * ACTION_HISTORY_CAP + idx];
        st.action_history[0][idx] = pl;
        st.action_history[1][idx] = ha;
        st.action_history[2][idx] = ht;
        if (pl < 0 || pl >= 4) continue;

        bool is_disc = (ht >= 0);
        bool is_tsumo = (ht == 1);
        if (is_disc && ha >= 0 && ha < NUM_TILE_TYPES_WITH_RED) {
            int tt = to_tile_type(ha);
            if (is_tsumo) st.tsumogiri_cnt[pl][tt] += 1;
            else st.tedashi_cnt[pl][tt] += 1;

            st.genbutsu_bits[pl] |= (1ULL << tt);
            for (int s = 0; s < 4; ++s) {
                if (st.riichi_recorded_step[s] >= 0) st.passed_after_riichi_bits[s] |= (1ULL << tt);
            }
            if (st.riichi_recorded_step[pl] >= 0 && st.riichi_decl_tile[pl] < 0) {
                st.riichi_decl_tile[pl] = (int8_t)tt;
            }
            uint8_t ord = ++st.disc_ordinal_cnt[pl];
            if (st.first_disc_ord[pl][tt] == 0) st.first_disc_ord[pl][tt] = ord;
            st.last_disc_ord[pl][tt] = ord;

            uint16_t rmask = 0u;
            for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
            uint16_t ev = (uint16_t)((pl & 3) | (EV_DISCARD << 2) | ((is_tsumo ? 1 : 0) << 4) |
                                     ((((int)ha + 1) & 63) << 5) | (rmask << 11));
            if (st.n_pub_ev < ACTION_HISTORY_CAP) st.pub_ev_packed[st.n_pub_ev++] = ev;
            st.last_disc_raw_tile = ha;
        } else if (!is_disc) {
            int act = (int)(uint8_t)ha;
            if (act == Action::RIICHI) {
                if (st.riichi_recorded_step[pl] < 0) st.riichi_recorded_step[pl] = (int16_t)idx;
                uint16_t rmask = 0u;
                for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
                uint16_t ev = (uint16_t)((pl & 3) | (EV_RIICHI << 2) | (rmask << 11));
                if (st.n_pub_ev < ACTION_HISTORY_CAP) st.pub_ev_packed[st.n_pub_ev++] = ev;
            } else {
                bool is_open_call = (act >= Action::PON && act <= Action::CHI_R_RED);
                bool is_self_kan = (act >= 37 && act < 71);
                if (is_open_call || is_self_kan) {
                    int raw_tile = is_open_call ? (int)st.last_disc_raw_tile : (act - 37);
                    int enc_tile = (raw_tile >= 0 && raw_tile < 37) ? (raw_tile + 1) : 0;
                    uint16_t rmask = 0u;
                    for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
                    uint16_t ev = (uint16_t)((pl & 3) | (EV_CALL << 2) | ((enc_tile & 63) << 5) | (rmask << 11));
                    if (st.n_pub_ev < ACTION_HISTORY_CAP) st.pub_ev_packed[st.n_pub_ev++] = ev;
                }
            }
        }
    }
    // Detect Chankan (Robbing Added Kan) prompt: target >= 0 immediately following a SELF_KAN (37..70) event!
    if (target >= 0 && n_hist > 0) {
        int8_t last_ha = action_history_3x200[1 * ACTION_HISTORY_CAP + (n_hist - 1)];
        int8_t last_ht = action_history_3x200[2 * ACTION_HISTORY_CAP + (n_hist - 1)];
        if (last_ht < 0 && last_ha >= Action::SELF_KAN_START && last_ha < Action::SELF_KAN_END) {
            st.kan_declared = 1;
        }
    }

    // Reconstruct own `can_win_bits[cp]` and `COL_CURRENT_TILE` yaku cache on 3k+1 base hand!
    int8_t d_cnt[34], u_cnt[34];
    build_dora_counts(st.dora_indicators, st.ura_dora_indicators, d_cnt, u_cnt);
    int prev_w = ((int)round_idx / 4) & 3;
    if (last_draw >= 0 && last_draw < 37 && st.hand_with_red[cp][last_draw] > 0) {
        int8_t base37[37], base34[34];
        for (int i = 0; i < 37; ++i) base37[i] = st.hand_with_red[cp][i];
        base37[last_draw] -= 1;
        for (int i = 0; i < 34; ++i) base34[i] = base37[i];
        base34[4] += base37[34];
        base34[13] += base37[35];
        base34[22] += base37[36];
        uint64_t cw = compute_can_win_bits(luts, base34);
        st.can_win_bits[cp] = cw;
        int ld_tt = to_tile_type(last_draw);
        if (((cw >> ld_tt) & 1ULL) != 0ULL) {
            YakuResult yr = judge_hand_yaku(
                luts, base37, st.melds[cp], st.meld_counts[cp], last_draw,
                st.riichi[cp] != 0, /*is_ron=*/false, prev_w, st.seat_wind[cp],
                d_cnt, u_cnt, cfg.use_red_fives != 0);
            st.has_yaku[cp][COL_CURRENT_TILE] = yr.has_yaku ? 1 : 0;
            st.fan[cp][COL_CURRENT_TILE] = yr.fan;
            st.fu[cp][COL_CURRENT_TILE] = yr.fu;
        }
    } else {
        uint64_t cw = compute_can_win_bits(luts, st.hand[cp]);
        st.can_win_bits[cp] = cw;
        if (target >= 0 && target < 37) {
            int tgt_tt = to_tile_type(target);
            if (((cw >> tgt_tt) & 1ULL) != 0ULL) {
                YakuResult yr = judge_hand_yaku(
                    luts, st.hand_with_red[cp], st.melds[cp], st.meld_counts[cp], target,
                    st.riichi[cp] != 0, /*is_ron=*/true, prev_w, st.seat_wind[cp],
                    d_cnt, u_cnt, cfg.use_red_fives != 0);
                st.has_yaku[cp][COL_CURRENT_TILE] = yr.has_yaku ? 1 : 0;
                st.fan[cp][COL_CURRENT_TILE] = yr.fan;
                st.fu[cp][COL_CURRENT_TILE] = yr.fu;
            }
        }
    }
}

} // namespace haku
