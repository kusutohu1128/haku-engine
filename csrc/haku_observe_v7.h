#pragma once
// HakuEngine: Fused GPU/CPU Observation v7 + River Tokens + Call-Shanten + Privileged Critic
// 100% bit-exact parity with fast_mahjax.py (fast_observe_v7, fast_observe_river_tokens,
// fast_observe_privileged) and call_shanten.py (call_shanten_table, guard_blocked_from_table).

#include "haku_types.h"
#include "haku_shanten_yaku.h"
#include "haku_logic.h"

namespace haku {

struct CallShantenOut {
    int32_t cur_sh;
    int32_t cur_normal;
    int32_t after_sh[5]; // [PON, CHI_L, CHI_M, CHI_R, OPEN_KAN]
    uint8_t legal[5];
};

// Exact replica of call_shanten.py::call_shanten_table
HAKU_HD inline CallShantenOut compute_call_shanten_table(const HakuLUTs& luts, const TableState& st) {
    CallShantenOut out{};
    int c_p = st.current_player;
    const int8_t* hand = st.hand[c_p];

    int raw_tgt = st.target;
    int t = (raw_tgt >= 0) ? to_tile_type(raw_tgt) : -1;
    if (t < -1) t = -1;
    if (t >= 34) t = 33;

    out.legal[0] = (st.legal_mask.get(Action::PON) || st.legal_mask.get(Action::PON_RED)) ? 1 : 0;
    out.legal[1] = (st.legal_mask.get(Action::CHI_L) || st.legal_mask.get(Action::CHI_L_RED)) ? 1 : 0;
    out.legal[2] = (st.legal_mask.get(Action::CHI_M) || st.legal_mask.get(Action::CHI_M_RED)) ? 1 : 0;
    out.legal[3] = (st.legal_mask.get(Action::CHI_R) || st.legal_mask.get(Action::CHI_R_RED)) ? 1 : 0;
    out.legal[4] = st.legal_mask.get(Action::OPEN_KAN) ? 1 : 0;

    int32_t cur_any = shanten_number(luts, hand);
    int32_t cur_n0 = normal_shanten_raw(luts, hand) - 1;
    bool has_meld = (st.is_hand_concealed[c_p] == 0) || (st.meld_counts[c_p] > 0);
    out.cur_sh = has_meld ? cur_n0 : cur_any;
    out.cur_normal = cur_n0;

    int num = (t >= 0) ? (t % 9) : -1;
    int kuikae_l = (t >= 0 && num != 6) ? (t + 3) : -1;
    int kuikae_r = (t >= 0 && num != 2) ? (t - 3) : -1;

    // 5 call kinds: 0=PON (-2*t), 1=CHI_L (-(t+1)-(t+2)), 2=CHI_M (-(t-1)-(t+1)), 3=CHI_R (-(t-2)-(t-1)), 4=OPEN_KAN (-3*t)
    for (int k = 0; k < 5; ++k) {
        int8_t h_c[34];
        for (int i = 0; i < 34; ++i) h_c[i] = hand[i];
        if (t >= 0) {
            if (k == 0) {
                h_c[t] = (int8_t)((h_c[t] >= 2) ? (h_c[t] - 2) : 0);
            } else if (k == 1) {
                if (t + 1 < 34 && h_c[t + 1] > 0) h_c[t + 1] -= 1;
                if (t + 2 < 34 && h_c[t + 2] > 0) h_c[t + 2] -= 1;
            } else if (k == 2) {
                if (t - 1 >= 0 && h_c[t - 1] > 0) h_c[t - 1] -= 1;
                if (t + 1 < 34 && h_c[t + 1] > 0) h_c[t + 1] -= 1;
            } else if (k == 3) {
                if (t - 2 >= 0 && h_c[t - 2] > 0) h_c[t - 2] -= 1;
                if (t - 1 >= 0 && h_c[t - 1] > 0) h_c[t - 1] -= 1;
            } else {
                h_c[t] = (int8_t)((h_c[t] >= 3) ? (h_c[t] - 3) : 0);
            }
        }
        if (k == 4) {
            out.after_sh[4] = normal_shanten_raw(luts, h_c) - 1;
        } else {
            int32_t cn_tmp;
            int32_t aft34[34];
            normal_cur_and_discard_shanten(luts, h_c, cn_tmp, aft34);
            int forbid2 = (k == 1) ? kuikae_l : ((k == 3) ? kuikae_r : -1);
            int32_t best = SHANTEN_INT_BIG;
            for (int d = 0; d < 34; ++d) {
                if (h_c[d] <= 0) continue;
                if (d == t) continue;
                if (forbid2 >= 0 && forbid2 < 34 && d == forbid2) continue;
                if (aft34[d] < best) best = aft34[d];
            }
            out.after_sh[k] = best;
        }
    }
    return out;
}

// Guard modes: 0 = off, 1 = advance_or_tenpai, 2 = strict_advance, 3 = advance_normal_or_yakuhai
HAKU_HD inline Mask87 compute_call_guard_blocked(
    const TableState& st,
    const CallShantenOut& cs,
    int guard_mode
) {
    Mask87 blocked;
    blocked.clear();
    if (guard_mode <= 0 || !st.legal_mask.get(Action::PASS)) return blocked;

    int c_p = st.current_player;
    int t = (st.target >= 0) ? to_tile_type(st.target) : -1;
    int seat_w = 27 + st.seat_wind[c_p];
    int prev_w = 27 + (((int)st.round / 4) & 3);
    bool is_yaku_tgt = (t >= 31) || (t == seat_w) || (t == prev_w);

    bool bad_kind[5];
    for (int k = 0; k < 5; ++k) {
        bool keep = false;
        if (guard_mode == 3) { // advance_normal_or_yakuhai
            int32_t cn = cs.cur_normal;
            keep = (cs.after_sh[k] < cn) || (cn <= 0 && cs.after_sh[k] <= 0);
            if (k == 0 && is_yaku_tgt && cs.after_sh[0] <= cn) keep = true;
        } else {
            keep = (cs.after_sh[k] < cs.cur_sh);
            if (guard_mode == 1) { // advance_or_tenpai
                keep = keep || (cs.cur_sh <= 0 && cs.after_sh[k] <= 0);
            }
        }
        bad_kind[k] = (cs.legal[k] != 0) && !keep;
    }

    static constexpr int CALL_ACTS[9] = {
        Action::PON, Action::PON_RED, Action::CHI_L, Action::CHI_L_RED,
        Action::CHI_M, Action::CHI_M_RED, Action::CHI_R, Action::CHI_R_RED, Action::OPEN_KAN
    };
    static constexpr int CALL_KINDS[9] = {0, 0, 1, 1, 2, 2, 3, 3, 4};
    for (int i = 0; i < 9; ++i) {
        int a = CALL_ACTS[i];
        if (bad_kind[CALL_KINDS[i]] && st.legal_mask.get(a)) blocked.set(a, true);
    }
    return blocked;
}

// -----------------------------------------------------------------------------
// Fused `observe_v7_table`: Emits tile_feat (34x63) + glob_feat (76)
// Templated on OutT (float or __half) so FP32 and FP16 GPU outputs share 1 code path!
// -----------------------------------------------------------------------------
template <typename OutT>
HAKU_HD HAKU_INLINE void store_val(OutT* ptr, float v) {
    *ptr = (OutT)v;
}

template <typename OutT>
HAKU_HD inline void observe_v7_table(
    const HakuLUTs& luts,
    const TableState& st,
    OutT* __restrict__ out_tile,  // [34 * 63]
    OutT* __restrict__ out_glob,  // [76]
    CallShantenOut* out_cs_opt = nullptr
) {
    int c_p = st.current_player;
    int order[4] = {c_p, (c_p + 1) & 3, (c_p + 2) & 3, (c_p + 3) & 3};
    bool not_term = (st.terminated == 0);

    // Zero output buffers cleanly
    for (int i = 0; i < 34 * OBS_V7_TILE_CH; ++i) store_val(&out_tile[i], 0.0f);
    for (int i = 0; i < OBS_V7_GLOB_DIM; ++i) store_val(&out_glob[i], 0.0f);

    // 1. Node & masked last_draw
    constexpr uint64_t DISC37_LO = (1ULL << 37) - 1ULL;
    bool is_discard_node = not_term && (((st.legal_mask.lo & DISC37_LO) != 0ULL) || st.legal_mask.get(Action::TSUMOGIRI));
    bool holds_draw = not_term && (is_discard_node || st.legal_mask.get(Action::TSUMO));
    int last_draw = holds_draw ? (int)st.last_draw : -1;
    int last_draw_tt = (last_draw >= 0) ? to_tile_type(last_draw) : -1;

    // 2. Dora & Indicators & Melds & River seen counts
    int8_t dora_cnt[34] = {0};
    int8_t ind_cnt[34] = {0};
    for (int k = 0; k < 5; ++k) {
        int ind = st.dora_indicators[k];
        if (ind >= 0) {
            int it = to_tile_type(ind);
            if (it >= 0 && it < 34) ind_cnt[it] += 1;
            int dt = dora_indicator_to_dora(ind);
            if (dt >= 0 && dt < 34) dora_cnt[dt] += 1;
        }
    }

    int8_t meld_cnt_abs[4][34] = {{0}};
    bool own_melds_all_pon = true;
    int own_n_pon_kan = 0;
    int own_red_meld = 0;
    int own_n_melds_now = 0;
    for (int p = 0; p < 4; ++p) {
        for (int m = 0; m < 4; ++m) {
            uint16_t mc = st.melds[p][m];
            if (mc == EMPTY_MELD) continue;
            int act = MeldOp::action(mc);
            int tgt = MeldOp::target(mc);
            bool ic = MeldOp::is_chi(mc);
            if (ic) {
                int low = tgt - Action::chi_index(act);
                if (low >= 0 && low + 2 < 34) {
                    meld_cnt_abs[p][low] += 1;
                    meld_cnt_abs[p][low + 1] += 1;
                    meld_cnt_abs[p][low + 2] += 1;
                }
            } else {
                int cnt = MeldOp::is_kan(mc) ? 4 : 3;
                if (tgt >= 0 && tgt < 34) meld_cnt_abs[p][tgt] += (int8_t)cnt;
            }
            if (p == c_p) {
                ++own_n_melds_now;
                if (ic) own_melds_all_pon = false;
                else ++own_n_pon_kan;
                if (MeldOp::contains_red(mc)) ++own_red_meld;
            }
        }
    }

    int8_t river_cnt[34] = {0};
    for (int p = 0; p < 4; ++p) {
        int dc = st.discard_counts[p];
        for (int r = 0; r < dc; ++r) {
            uint16_t rv = st.river[p][r];
            if (rv != EMPTY_RIVER && !RiverOp::is_gray(rv)) {
                int rt = to_tile_type((int)(rv & RiverOp::TILE_MASK));
                if (rt >= 0 && rt < 34) river_cnt[rt] += 1;
            }
        }
    }

    const int8_t* hand = st.hand[c_p];
    int8_t tiles_seen[34];
    int8_t rem[34];
    for (int t = 0; t < 34; ++t) {
        int ms = (int)meld_cnt_abs[0][t] + (int)meld_cnt_abs[1][t] + (int)meld_cnt_abs[2][t] + (int)meld_cnt_abs[3][t];
        int ts = (int)hand[t] + (int)river_cnt[t] + ms + (int)ind_cnt[t];
        tiles_seen[t] = (int8_t)ts;
        int r = 4 - ts;
        rem[t] = (int8_t)((r > 0) ? r : 0);
    }

    int target_raw = st.target;
    int target_tt = (target_raw >= 0) ? to_tile_type(target_raw) : -1;
    int seat_wind_tt = 27 + st.seat_wind[c_p];
    int prev_wind_tt = 27 + (((int)st.round / 4) & 3);

    // 3. Legal discard tile types (34)
    bool legal34[34];
    for (int t = 0; t < 34; ++t) {
        bool by_type = st.legal_mask.get(t);
        if (t == 4 && st.legal_mask.get(34)) by_type = true;
        if (t == 13 && st.legal_mask.get(35)) by_type = true;
        if (t == 22 && st.legal_mask.get(36)) by_type = true;
        bool tsumo_t = (t == last_draw_tt) && st.legal_mask.get(Action::TSUMOGIRI);
        legal34[t] = (hand[t] > 0) && is_discard_node && (by_type || tsumo_t);
    }

    // 4. Shanten, Discard-Shanten & Sparse Cross-Suit Reused Ukeire
    int n_hand = 0;
    for (int t = 0; t < 34; ++t) n_hand += hand[t];
    int n_set_cur = (n_hand / 3 < 4) ? (n_hand / 3) : 4;
    int n_set_aft = ((n_hand - 1) / 3 < 4) ? ((n_hand - 1) / 3) : 4;
    if (n_set_aft < 0) n_set_aft = 0;

    int32_t codes[4];
    compute_block_codes(hand, codes);
    BlockDP base_dp[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) base_dp[b] = load_block_dp(luts, codes[b]);

    BlockDP c01 = min_plus_conv(base_dp[0], base_dp[1]);
    BlockDP c23 = min_plus_conv(base_dp[2], base_dp[3]);
    int32_t cur_normal_raw = close_pair_dp(c01, c23, n_set_cur);
    int32_t cur_sp_raw = seven_pairs_raw(hand);
    int32_t cur_to_raw = thirteen_orphan_raw(hand);
    int32_t cur_sh = cur_normal_raw;
    if (cur_sp_raw < cur_sh) cur_sh = cur_sp_raw;
    if (cur_to_raw < cur_sh) cur_sh = cur_to_raw;
    cur_sh -= 1;

    int32_t after_sh[34];
    int32_t ukeire_raw[34];
    int32_t n_live_imp[34];
    uint64_t improves_bits[34];
    for (int t = 0; t < 34; ++t) {
        after_sh[t] = SHANTEN_INT_BIG;
        ukeire_raw[t] = 0;
        n_live_imp[t] = 0;
        improves_bits[t] = 0ULL;
    }

    int32_t best_after_sh = SHANTEN_INT_BIG;
    if (is_discard_node) {
        BlockDP comp1[4];
        comp1[0] = min_plus_conv(base_dp[1], c23);
        comp1[1] = min_plus_conv(base_dp[0], c23);
        comp1[2] = min_plus_conv(c01, base_dp[3]);
        comp1[3] = min_plus_conv(c01, base_dp[2]);

        // Precompute 2-block complements comp2[b1][b2] for b1 < b2
        // {0,1}->c23, {2,3}->c01, {0,2}->conv(b1,b3), {0,3}->conv(b1,b2), {1,2}->conv(b0,b3), {1,3}->conv(b0,b2)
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
            return c01; // {2, 3}
        };

        // Precompute tab_u_plus1_base[u] once for all u with hand[u] < 4
        BlockDP tab_u_plus1[34];
        for (int u = 0; u < 34; ++u) {
            if (hand[u] < 4) {
                tab_u_plus1[u] = load_block_dp(luts, codes[tile_block_idx(u)] + tile_block_weight(u));
            }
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

        for (int t = 0; t < 34; ++t) {
            if (!legal34[t]) continue;
            int bt = tile_block_idx(t);
            int32_t code_t_minus = codes[bt] - tile_block_weight(t);
            BlockDP tab_t = load_block_dp(luts, code_t_minus);

            int32_t norm_aft = close_pair_dp(tab_t, comp1[bt], n_set_aft);
            int sp_p_t = sp_pair_base - (hand[t] == 2 ? 1 : 0);
            int sp_k_t = sp_kind_base - (hand[t] == 1 ? 1 : 0);
            int32_t sp_aft = 7 - sp_p_t + ((7 - sp_k_t > 0) ? (7 - sp_k_t) : 0);

            bool t_is_ko = (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL);
            int to_p_t = to_pair_base - ((t_is_ko && hand[t] == 2) ? 1 : 0);
            int to_k_t = to_kind_base - ((t_is_ko && hand[t] == 1) ? 1 : 0);
            int32_t to_aft = 14 - to_k_t - (to_p_t > 0 ? 1 : 0);

            int32_t aft = norm_aft;
            if (sp_aft < aft) aft = sp_aft;
            if (to_aft < aft) aft = to_aft;
            aft -= 1;
            after_sh[t] = aft;
            if (aft < best_after_sh) best_after_sh = aft;

            BlockDP rest_bu[4];
            for (int bu = 0; bu < 4; ++bu) {
                rest_bu[bu] = (bu == bt) ? comp1[bt] : min_plus_conv(tab_t, get_comp2(bt, bu));
            }

            uint64_t imp_mask = 0ULL;
            int32_t uk_sum = 0;
            int32_t live_cnt = 0;
            for (int u = 0; u < 34; ++u) {
                int cu = hand[u] - (u == t ? 1 : 0);
                if (cu >= 4) continue;
                int bu = tile_block_idx(u);
                BlockDP tab_tu = (bu != bt) ? tab_u_plus1[u]
                               : ((u == t) ? base_dp[bt]
                                           : load_block_dp(luts, code_t_minus + tile_block_weight(u)));
                int32_t norm_tu = close_pair_dp(tab_tu, rest_bu[bu], n_set_cur);

                int sp_p_tu = sp_p_t + (cu == 1 ? 1 : 0);
                int sp_k_tu = sp_k_t + (cu == 0 ? 1 : 0);
                int32_t sp_tu = 7 - sp_p_tu + ((7 - sp_k_tu > 0) ? (7 - sp_k_tu) : 0);

                bool u_is_ko = (((KOKUSHI_BITMASK >> u) & 1ULL) != 0ULL);
                int to_p_tu = to_p_t + ((u_is_ko && cu == 1) ? 1 : 0);
                int to_k_tu = to_k_t + ((u_is_ko && cu == 0) ? 1 : 0);
                int32_t to_tu = 14 - to_k_tu - (to_p_tu > 0 ? 1 : 0);

                int32_t sh_tu = norm_tu;
                if (sp_tu < sh_tu) sh_tu = sp_tu;
                if (to_tu < sh_tu) sh_tu = to_tu;
                sh_tu -= 1;

                if (sh_tu < aft) {
                    imp_mask |= (1ULL << u);
                    uk_sum += rem[u];
                    if (rem[u] > 0) ++live_cnt;
                }
            }
            improves_bits[t] = imp_mask;
            ukeire_raw[t] = uk_sum;
            n_live_imp[t] = live_cnt;
        }
    }

    int32_t best_uk_on_min = -1;
    for (int t = 0; t < 34; ++t) {
        if (legal34[t] && after_sh[t] == best_after_sh) {
            if (ukeire_raw[t] > best_uk_on_min) best_uk_on_min = ukeire_raw[t];
        }
    }

    // Precompute F2 open-yaku helper flags on own melds
    uint64_t yak_bits = (1ULL << 31) | (1ULL << 32) | (1ULL << 33) | (1ULL << seat_wind_tt) | (1ULL << prev_wind_tt);
    constexpr uint64_t SUIT0_BITS = ((1ULL << 9) - 1ULL) << 0;
    constexpr uint64_t SUIT1_BITS = ((1ULL << 9) - 1ULL) << 9;
    constexpr uint64_t SUIT2_BITS = ((1ULL << 9) - 1ULL) << 18;
    constexpr uint64_t OTHER_SUIT_BITS[3] = {SUIT1_BITS | SUIT2_BITS, SUIT0_BITS | SUIT2_BITS, SUIT0_BITS | SUIT1_BITS};

    bool has_yak_meld = false;
    bool melds_all_simple = true;
    int meld_suit_has[3] = {0, 0, 0};
    for (int t = 0; t < 34; ++t) {
        int mc = meld_cnt_abs[c_p][t];
        if (mc >= 3 && (((yak_bits >> t) & 1ULL) != 0ULL)) has_yak_meld = true;
        if (mc > 0 && (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL)) melds_all_simple = false;
        if (mc > 0 && t < 27) meld_suit_has[t / 9] = 1;
    }
    int meld_suits_total = meld_suit_has[0] + meld_suit_has[1] + meld_suit_has[2];
    bool meld_only_suit[3] = {
        (meld_suits_total - meld_suit_has[0]) == 0,
        (meld_suits_total - meld_suit_has[1]) == 0,
        (meld_suits_total - meld_suit_has[2]) == 0
    };
    bool is_conc = (st.is_hand_concealed[c_p] != 0);

    // Base counts for hand_after (t) O(1) incremental checks
    uint64_t hand_present_bits = 0ULL;
    uint64_t hand_ge3_bits = 0ULL;
    int base_n1 = 0, base_n2 = 0, base_n4 = 0;
    for (int t = 0; t < 34; ++t) {
        if (hand[t] > 0) hand_present_bits |= (1ULL << t);
        if (hand[t] >= 3) hand_ge3_bits |= (1ULL << t);
        if (hand[t] == 1) ++base_n1;
        else if (hand[t] == 2) ++base_n2;
        else if (hand[t] == 4) ++base_n4;
    }

    uint64_t opp_safe_bits[3];
    for (int s = 1; s <= 3; ++s) {
        int abs_s = order[s];
        opp_safe_bits[s - 1] = st.genbutsu_bits[abs_s] | st.passed_after_riichi_bits[abs_s];
    }

    // 5. Populate all 63 tile channels for t = 0..33
    float max_tenpai_live_waits = 0.0f;
    for (int t = 0; t < 34; ++t) {
        OutT* row = out_tile + t * OBS_V7_TILE_CH;
        store_val(&row[0], (float)hand[t] * 0.25f);
        bool holds_red = (t == 4 && st.hand_with_red[c_p][34] > 0) ||
                         (t == 13 && st.hand_with_red[c_p][35] > 0) ||
                         (t == 22 && st.hand_with_red[c_p][36] > 0);
        store_val(&row[1], holds_red ? 1.0f : 0.0f);
        store_val(&row[2], (t == last_draw_tt) ? 1.0f : 0.0f);
        store_val(&row[3], (float)dora_cnt[t]);
        store_val(&row[4], (float)tiles_seen[t] * 0.25f);

        for (int s = 0; s < 4; ++s) {
            int abs_s = order[s];
            store_val(&row[5 + s], (float)st.tedashi_cnt[abs_s][t] * 0.25f);
            store_val(&row[9 + s], (float)st.tsumogiri_cnt[abs_s][t] * 0.25f);
            store_val(&row[13 + s], (float)meld_cnt_abs[abs_s][t] * 0.25f);
        }
        store_val(&row[17], (t == target_tt) ? 1.0f : 0.0f);

        bool leg = legal34[t];
        bool is_min = leg && (after_sh[t] == best_after_sh);
        store_val(&row[18], leg ? (float)(cur_sh - after_sh[t]) : 0.0f);
        store_val(&row[19], is_min ? 1.0f : 0.0f);

        // v3 defense channels (20..39)
        for (int s = 1; s <= 3; ++s) {
            int abs_s = order[s];
            store_val(&row[20 + (s - 1)], (((st.genbutsu_bits[abs_s] >> t) & 1ULL) != 0ULL) ? 1.0f : 0.0f);
            store_val(&row[23 + (s - 1)], (((st.passed_after_riichi_bits[abs_s] >> t) & 1ULL) != 0ULL) ? 1.0f : 0.0f);
            store_val(&row[26 + (s - 1)], (st.riichi_decl_tile[abs_s] == t) ? 1.0f : 0.0f);
            store_val(&row[29 + (s - 1)], (float)st.first_disc_ord[abs_s][t] / 24.0f);
            store_val(&row[32 + (s - 1)], (float)st.last_disc_ord[abs_s][t] / 24.0f);

            bool suji = false;
            if (t < 27) {
                int n = t % 9;
                uint64_t sb = opp_safe_bits[s - 1];
                bool hi_ok = (n > 5) || (((sb >> (t + 3)) & 1ULL) != 0ULL);
                bool lo_ok = (n < 3) || (((sb >> (t - 3)) & 1ULL) != 0ULL);
                suji = hi_ok && lo_ok;
            }
            store_val(&row[35 + (s - 1)], suji ? 1.0f : 0.0f);
        }

        bool no_ch = false, one_ch = false;
        if (t < 27) {
            int n = t % 9;
            bool hi4 = (n > 5) || (tiles_seen[t + 1] >= 4) || (tiles_seen[t + 2] >= 4);
            bool lo4 = (n < 3) || (tiles_seen[t - 1] >= 4) || (tiles_seen[t - 2] >= 4);
            no_ch = hi4 && lo4;
            bool hi3 = (n > 5) || (tiles_seen[t + 1] >= 3) || (tiles_seen[t + 2] >= 3);
            bool lo3 = (n < 3) || (tiles_seen[t - 1] >= 3) || (tiles_seen[t - 2] >= 3);
            one_ch = hi3 && lo3;
        }
        store_val(&row[38], no_ch ? 1.0f : 0.0f);
        store_val(&row[39], one_ch ? 1.0f : 0.0f);

        float uk_norm = leg ? ((float)ukeire_raw[t] / 32.0f) : 0.0f;
        store_val(&row[40], uk_norm);
        store_val(&row[41], (is_min && ukeire_raw[t] == best_uk_on_min) ? 1.0f : 0.0f);
        if (is_min && (float)ukeire_raw[t] > max_tenpai_live_waits) {
            max_tenpai_live_waits = (float)ukeire_raw[t];
        }

        // v7 tile channels (42..62)
        if (t < 27) {
            store_val(&row[42 + (t % 9)], 1.0f);
            store_val(&row[51], 1.0f);
            int n = t % 9;
            if (n == 0 || n == 8) store_val(&row[57], 1.0f);
        } else if (t < 31) {
            store_val(&row[52], 1.0f);
        } else {
            store_val(&row[53], 1.0f);
        }
        bool is_sw = (t == seat_wind_tt);
        bool is_pw = (t == prev_wind_tt);
        bool is_yak = (t >= 31) || is_sw || is_pw;
        store_val(&row[54], is_sw ? 1.0f : 0.0f);
        store_val(&row[55], is_pw ? 1.0f : 0.0f);
        store_val(&row[56], (is_sw && is_pw) ? 1.0f : (is_yak ? 0.5f : 0.0f));
        store_val(&row[58], leg ? ((float)n_live_imp[t] / 34.0f) : 0.0f);

        bool aft_tp = leg && (after_sh[t] == 0);
        if (aft_tp) {
            uint64_t imp = improves_bits[t];
            bool aft_fur = ((imp & st.genbutsu_bits[c_p]) != 0ULL);

            uint64_t ha_pres = hand_present_bits & ~((hand[t] == 1) ? (1ULL << t) : 0ULL);
            uint64_t ha_ge3 = hand_ge3_bits & ~((hand[t] == 3) ? (1ULL << t) : 0ULL);
            bool has_any_wait = (imp != 0ULL);
            bool yak_trip_aft = ((ha_ge3 & yak_bits) != 0ULL);
            bool tanyao_ok = melds_all_simple && ((ha_pres & KOKUSHI_BITMASK) == 0ULL) &&
                             ((imp & KOKUSHI_BITMASK) == 0ULL) && has_any_wait;
            bool honitsu_ok = false;
            if (has_any_wait) {
                for (int s = 0; s < 3; ++s) {
                    if (meld_only_suit[s] && ((ha_pres & OTHER_SUIT_BITS[s]) == 0ULL) &&
                        ((imp & OTHER_SUIT_BITS[s]) == 0ULL)) {
                        honitsu_ok = true;
                        break;
                    }
                }
            }
            int ct = hand[t];
            int n1 = base_n1 - (ct == 1 ? 1 : 0) + (ct == 2 ? 1 : 0);
            int n2 = base_n2 - (ct == 2 ? 1 : 0) + (ct == 3 ? 1 : 0);
            int n4 = base_n4 - (ct == 4 ? 1 : 0);
            bool toitoi_ok = own_melds_all_pon && (n4 == 0) && ((n1 == 1 && n2 == 0) || (n1 == 0 && n2 == 2));
            bool aft_yaku = is_conc || has_yak_meld || yak_trip_aft || tanyao_ok || honitsu_ok || toitoi_ok;
            bool aft_good = (ukeire_raw[t] >= 6) && !aft_fur && aft_yaku;

            store_val(&row[59], 1.0f);
            store_val(&row[60], aft_fur ? 1.0f : 0.0f);
            store_val(&row[61], aft_yaku ? 1.0f : 0.0f);
            store_val(&row[62], aft_good ? 1.0f : 0.0f);
        }
    }

    // 6. Global features v1..v3 (0..43)
    for (int s = 0; s < 4; ++s) {
        int abs_s = order[s];
        store_val(&out_glob[0 + s], ((float)st.score[abs_s] - 250.0f) / 100.0f);
        store_val(&out_glob[22 + s], (float)st.riichi[abs_s]);
        store_val(&out_glob[26 + s], (float)st.ippatsu[abs_s]);
        store_val(&out_glob[30 + s], (float)st.is_hand_concealed[abs_s]);
    }
    if (st.round >= 0 && st.round < 12) store_val(&out_glob[4 + st.round], 1.0f);
    if (st.seat_wind[c_p] >= 0 && st.seat_wind[c_p] < 4) store_val(&out_glob[16 + st.seat_wind[c_p]], 1.0f);
    store_val(&out_glob[20], (float)st.honba / 10.0f);
    store_val(&out_glob[21], (float)st.kyotaku / 4.0f);
    int32_t wall_rem = st.next_deck_ix - (int32_t)st.last_deck_ix + 1;
    if (wall_rem < 0) wall_rem = 0;
    store_val(&out_glob[34], (float)wall_rem / 70.0f);
    store_val(&out_glob[35], is_player_furiten(st, c_p) ? 1.0f : 0.0f);
    if (st.last_player >= 0) {
        int lp_rel = ((int)st.last_player - c_p + 4) & 3;
        store_val(&out_glob[36 + lp_rel], 1.0f);
    }
    store_val(&out_glob[40], (target_raw >= 0) ? 1.0f : 0.0f);
    store_val(&out_glob[41], (last_draw >= 0) ? 1.0f : 0.0f);
    store_val(&out_glob[42], is_discard_node ? 1.0f : 0.0f);
    store_val(&out_glob[43], (float)cur_sh / 8.0f);

    // 7. Global features v4: open_yaku_features (44..51)
    bool yaku_ge2 = false, yaku_ge3 = false;
    int yaochu_own = 0;
    int suit_own[3] = {0, 0, 0};
    int honor_own = 0;
    int hand_pairs_ge2 = 0;
    int own_dora_sum = 0;
    for (int t = 0; t < 34; ++t) {
        int own_t = (int)hand[t] + (int)meld_cnt_abs[c_p][t];
        if (((yak_bits >> t) & 1ULL) != 0ULL) {
            if (own_t >= 2) yaku_ge2 = true;
            if (own_t >= 3) yaku_ge3 = true;
        }
        if (((KOKUSHI_BITMASK >> t) & 1ULL) != 0ULL) yaochu_own += own_t;
        if (t < 27) suit_own[t / 9] += own_t;
        else honor_own += own_t;
        if (hand[t] >= 2) ++hand_pairs_ge2;
        own_dora_sum += own_t * (int)dora_cnt[t];
    }
    int red_hand = (st.hand_with_red[c_p][34] > 0) + (st.hand_with_red[c_p][35] > 0) + (st.hand_with_red[c_p][36] > 0);
    own_dora_sum += red_hand + own_red_meld;

    int max_suit_own = suit_own[0];
    if (suit_own[1] > max_suit_own) max_suit_own = suit_own[1];
    if (suit_own[2] > max_suit_own) max_suit_own = suit_own[2];

    float pt_score = (float)(hand_pairs_ge2 + own_n_pon_kan) / 5.0f;
    if (pt_score > 1.5f) pt_score = 1.5f;
    float max_honitsu_frac = (float)(max_suit_own + honor_own) / 14.0f;

    store_val(&out_glob[44], yaku_ge2 ? 1.0f : 0.0f);
    store_val(&out_glob[45], yaku_ge3 ? 1.0f : 0.0f);
    store_val(&out_glob[46], (yaochu_own == 0) ? 1.0f : 0.0f);
    store_val(&out_glob[47], (float)yaochu_own / 14.0f);
    store_val(&out_glob[48], max_honitsu_frac);
    store_val(&out_glob[49], (float)max_suit_own / 14.0f);
    store_val(&out_glob[50], pt_score);
    store_val(&out_glob[51], (float)own_dora_sum / 8.0f);

    // 8. Global features v5 (52..59)
    bool is_tenpai_cur = (cur_sh <= 0);
    float live_waits = is_tenpai_cur ? max_tenpai_live_waits : 0.0f;
    bool good_wait = is_tenpai_cur && (live_waits >= 6.0f);
    bool bad_wait = is_tenpai_cur && (live_waits <= 4.0f);
    bool has_nonriichi_yaku = yaku_ge3 || (yaochu_own == 0) || (max_honitsu_frac >= 0.999f) || (hand_pairs_ge2 >= 6);

    bool has_tgt = (target_raw >= 0);
    int tgt_safe = (target_tt >= 0 && target_tt < 34) ? target_tt : 0;
    bool tgt_is_yakuhai = (target_tt >= 31) || (target_tt == seat_wind_tt) || (target_tt == prev_wind_tt);
    bool tgt_comp_yak = tgt_is_yakuhai && (hand[tgt_safe] >= 2);
    bool tgt_is_simple = (((KOKUSHI_BITMASK >> tgt_safe) & 1ULL) == 0ULL);
    bool call_confirms_yaku = has_tgt && (yaku_ge3 || tgt_comp_yak || ((yaochu_own == 0) && tgt_is_simple));

    int32_t own_sc = st.score[c_p];
    int n_ahead = 0;
    int32_t min_sc = st.score[0];
    for (int p = 0; p < 4; ++p) {
        if (st.score[p] > own_sc) ++n_ahead;
        if (st.score[p] < min_sc) min_sc = st.score[p];
    }
    float lw_norm = live_waits / 12.0f;
    if (lw_norm < 0.0f) lw_norm = 0.0f;
    if (lw_norm > 2.0f) lw_norm = 2.0f;
    float gap_4th = (float)(own_sc - min_sc) / 200.0f;
    if (gap_4th < 0.0f) gap_4th = 0.0f;
    if (gap_4th > 2.0f) gap_4th = 2.0f;

    store_val(&out_glob[52], is_tenpai_cur ? 1.0f : 0.0f);
    store_val(&out_glob[53], lw_norm);
    store_val(&out_glob[54], good_wait ? 1.0f : 0.0f);
    store_val(&out_glob[55], bad_wait ? 1.0f : 0.0f);
    store_val(&out_glob[56], has_nonriichi_yaku ? 1.0f : 0.0f);
    store_val(&out_glob[57], call_confirms_yaku ? 1.0f : 0.0f);
    store_val(&out_glob[58], (float)n_ahead / 3.0f);
    store_val(&out_glob[59], gap_4th);

    // 9. Global features v6 (60..67) & v7 F5 (68..75): Call-Shanten & Post-Call Yaku
    CallShantenOut cs{};
    cs.cur_sh = ((st.is_hand_concealed[c_p] == 0) || (st.meld_counts[c_p] > 0))
        ? (cur_normal_raw - 1) : cur_sh;
    cs.cur_normal = cur_normal_raw - 1;
    bool any_call_legal = st.legal_mask.get(Action::PON) || st.legal_mask.get(Action::PON_RED) ||
                          st.legal_mask.get(Action::CHI_L) || st.legal_mask.get(Action::CHI_L_RED) ||
                          st.legal_mask.get(Action::CHI_M) || st.legal_mask.get(Action::CHI_M_RED) ||
                          st.legal_mask.get(Action::CHI_R) || st.legal_mask.get(Action::CHI_R_RED) ||
                          st.legal_mask.get(Action::OPEN_KAN);
    if (any_call_legal || out_cs_opt != nullptr) {
        cs = compute_call_shanten_table(luts, st);
    }
    if (out_cs_opt != nullptr) *out_cs_opt = cs;

    for (int k = 0; k < 4; ++k) {
        bool leg_k = (cs.legal[k] != 0);
        store_val(&out_glob[60 + k], (leg_k && cs.after_sh[k] < cs.cur_sh) ? 1.0f : 0.0f);
        store_val(&out_glob[64 + k], (leg_k && cs.after_sh[k] <= 0) ? 1.0f : 0.0f);
    }

    // F5: 8 call-context & yakuhai-pair glob dims (68..75)
    bool yaku_plaus[4] = {false, false, false, false};
    bool yaku_strict[4] = {false, false, false, false};
    if (cs.legal[0] || cs.legal[1] || cs.legal[2] || cs.legal[3]) {
        bool v_cl = (target_tt >= 0 && target_tt < 27 && (target_tt % 9) <= 6);
        bool v_cm = (target_tt >= 0 && target_tt < 27 && (target_tt % 9) >= 1 && (target_tt % 9) <= 7);
        bool v_cr = (target_tt >= 0 && target_tt < 27 && (target_tt % 9) >= 2);

        for (int k = 0; k < 4; ++k) {
            if (!cs.legal[k]) continue;
            int cons[34] = {0};
            int added[34] = {0};
            if (target_tt >= 0 && target_tt < 34) {
                if (k == 0) cons[target_tt] = 2;
                else if (k == 1 && v_cl) { cons[target_tt + 1] = 1; cons[target_tt + 2] = 1; }
                else if (k == 2 && v_cm) { cons[target_tt - 1] = 1; cons[target_tt + 1] = 1; }
                else if (k == 3 && v_cr) { cons[target_tt - 2] = 1; cons[target_tt - 1] = 1; }
                for (int i = 0; i < 34; ++i) added[i] = cons[i];
                added[target_tt] += 1;
            }

            bool yak_aft = false, yak_pair_aft = false;
            int yaochu_pc = 0, added_yaochu = 0;
            int call_other_s[3] = {0, 0, 0};
            int hand_other_s[3] = {0, 0, 0};
            int pairs_pc = 0;
            for (int i = 0; i < 34; ++i) {
                int h_pc = (int)hand[i] - cons[i];
                if (h_pc < 0) h_pc = 0;
                int own_pc = h_pc + (int)meld_cnt_abs[c_p][i] + added[i];
                if (((yak_bits >> i) & 1ULL) != 0ULL) {
                    if (own_pc >= 3) yak_aft = true;
                    if (h_pc >= 2) yak_pair_aft = true;
                }
                if (((KOKUSHI_BITMASK >> i) & 1ULL) != 0ULL) {
                    yaochu_pc += h_pc;
                    added_yaochu += added[i];
                }
                if (i < 27) {
                    int si = i / 9;
                    for (int s = 0; s < 3; ++s) {
                        if (s != si) {
                            call_other_s[s] += (int)meld_cnt_abs[c_p][i] + added[i];
                            hand_other_s[s] += h_pc;
                        }
                    }
                }
                if (h_pc >= 2) ++pairs_pc;
            }
            bool mc_simple = melds_all_simple && (added_yaochu == 0);
            bool tan_pl = mc_simple && (yaochu_pc <= 2);
            bool tan_st = mc_simple && (yaochu_pc <= 1);
            bool hon_pl = false, hon_st = false;
            for (int s = 0; s < 3; ++s) {
                if (call_other_s[s] == 0) {
                    if (hand_other_s[s] <= 2) hon_pl = true;
                    if (hand_other_s[s] <= 1) hon_st = true;
                }
            }
            bool toi_pl = (k == 0) && own_melds_all_pon && ((pairs_pc + own_n_melds_now + 1) >= 3);
            yaku_plaus[k] = yak_aft || yak_pair_aft || tan_pl || hon_pl || toi_pl;
            yaku_strict[k] = yak_aft || tan_st || hon_st;
        }
    }

    bool chi_yaku_ok = (cs.legal[1] && yaku_plaus[1]) || (cs.legal[2] && yaku_plaus[2]) || (cs.legal[3] && yaku_plaus[3]);
    bool call_yaku_tp = false, call_noyaku_tp = false, any_leg4 = false;
    int32_t min_call_aft = SHANTEN_INT_BIG;
    for (int k = 0; k < 4; ++k) {
        if (cs.legal[k]) {
            any_leg4 = true;
            if (cs.after_sh[k] < min_call_aft) min_call_aft = cs.after_sh[k];
            if (cs.after_sh[k] <= 0) {
                if (yaku_strict[k]) call_yaku_tp = true;
                else call_noyaku_tp = true;
            }
        }
    }
    int hand_yaochu = 0;
    int live_yak_pairs = 0;
    for (int i = 0; i < 34; ++i) {
        if (((KOKUSHI_BITMASK >> i) & 1ULL) != 0ULL) hand_yaochu += hand[i];
        if (hand[i] == 2 && (((yak_bits >> i) & 1ULL) != 0ULL) && rem[i] > 0) ++live_yak_pairs;
    }
    bool pon_breaks_tanyao = (cs.legal[0] != 0) && melds_all_simple && (hand_yaochu <= 1) &&
                             (((KOKUSHI_BITMASK >> tgt_safe) & 1ULL) != 0ULL);
    float best_call_sh_norm = 0.0f;
    if (any_leg4) {
        best_call_sh_norm = ((float)min_call_aft + 1.0f) / 8.0f;
        if (best_call_sh_norm < 0.0f) best_call_sh_norm = 0.0f;
        if (best_call_sh_norm > 1.5f) best_call_sh_norm = 1.5f;
    }
    bool call_uses_red5 = st.legal_mask.get(Action::PON_RED) || st.legal_mask.get(Action::CHI_L_RED) ||
                          st.legal_mask.get(Action::CHI_M_RED) || st.legal_mask.get(Action::CHI_R_RED);

    store_val(&out_glob[68], (cs.legal[0] && yaku_plaus[0]) ? 1.0f : 0.0f);
    store_val(&out_glob[69], chi_yaku_ok ? 1.0f : 0.0f);
    store_val(&out_glob[70], call_yaku_tp ? 1.0f : 0.0f);
    store_val(&out_glob[71], call_noyaku_tp ? 1.0f : 0.0f);
    store_val(&out_glob[72], pon_breaks_tanyao ? 1.0f : 0.0f);
    store_val(&out_glob[73], best_call_sh_norm);
    store_val(&out_glob[74], (float)live_yak_pairs * 0.25f);
    store_val(&out_glob[75], call_uses_red5 ? 1.0f : 0.0f);
}

// -----------------------------------------------------------------------------
// Fused `observe_river_tokens_table` (O(96) from compact `pub_ev_packed`)
// -----------------------------------------------------------------------------
template <typename OutT>
HAKU_HD inline void observe_river_tokens_table(
    const TableState& st,
    OutT* __restrict__ out_tok_feat,     // [96 * 31]
    int32_t* __restrict__ out_tok_tile,  // [96]
    OutT* __restrict__ out_tok_valid     // [96]
) {
    int c_p = st.current_player;
    uint64_t dora_bits = 0ULL;
    for (int k = 0; k < 5; ++k) {
        int d = dora_indicator_to_dora(st.dora_indicators[k]);
        if (d >= 0 && d < 34) dora_bits |= (1ULL << d);
    }

    for (int i = 0; i < RIVER_TOKENS * RIVER_TOK_DIM; ++i) store_val(&out_tok_feat[i], 0.0f);
    for (int i = 0; i < RIVER_TOKENS; ++i) {
        out_tok_tile[i] = -1;
        store_val(&out_tok_valid[i], 0.0f);
    }

    int n_ev = (int)st.n_pub_ev;
    int first_kept = (n_ev > RIVER_TOKENS) ? (n_ev - RIVER_TOKENS) : 0;
    int count = n_ev - first_kept;

    int opp_abs[3] = {(c_p + 1) & 3, (c_p + 2) & 3, (c_p + 3) & 3};

    for (int slot = 0; slot < count; ++slot) {
        int ord = first_kept + slot;
        uint16_t ev = st.pub_ev_packed[ord];
        int abs_seat = ev & 3;
        int rel_seat = (abs_seat - c_p + 4) & 3;
        int kind = (ev >> 2) & 3;
        int tsumogiri = (ev >> 4) & 1;
        int enc_tile = (ev >> 5) & 63;
        int raw_tile = enc_tile - 1; // -1 if none, else 0..36
        uint16_t rmask = (ev >> 11) & 0xFu;

        int tile = (raw_tile >= 0) ? to_tile_type(raw_tile) : -1;
        if (tile < 0 || tile >= 34) tile = -1;
        bool is_red = (raw_tile >= 34) && (tile >= 0);
        bool is_dora = (tile >= 0) && (((dora_bits >> tile) & 1ULL) != 0ULL);

        OutT* row = out_tok_feat + slot * RIVER_TOK_DIM;
        store_val(&row[0 + rel_seat], 1.0f);
        store_val(&row[4 + kind], 1.0f);
        if (kind == EV_DISCARD && tsumogiri) store_val(&row[7], 1.0f);

        if (tile >= 0 && tile < 27) {
            store_val(&row[8 + (tile % 9)], 1.0f);
            store_val(&row[17], 1.0f);
        } else if (tile >= 27 && tile < 31) {
            store_val(&row[18], 1.0f);
            store_val(&row[20 + (tile - 27)], 1.0f);
        } else if (tile >= 31) {
            store_val(&row[19], 1.0f);
        }

        if (is_red) store_val(&row[24], 1.0f);
        if (is_dora) store_val(&row[25], 1.0f);
        for (int s = 0; s < 3; ++s) {
            if (((rmask >> opp_abs[s]) & 1u) != 0u) store_val(&row[26 + s], 1.0f);
        }
        // Match exact f32 division `f32(ord) / 96.0f` from fast_mahjax.py
        store_val(&row[29], (float)ord / (float)RIVER_TOKENS);
        store_val(&row[30], (float)(n_ev - 1 - ord) / (float)RIVER_TOKENS);

        out_tok_tile[slot] = tile;
        store_val(&out_tok_valid[slot], 1.0f);
    }
}

// -----------------------------------------------------------------------------
// Fused `observe_privileged_table` (244 dims, critic-only)
// -----------------------------------------------------------------------------
template <typename OutT>
HAKU_HD inline void observe_privileged_table(
    const TableState& st,
    OutT* __restrict__ out_priv // [244]
) {
    int c_p = st.current_player;
    int others[3] = {(c_p + 1) & 3, (c_p + 2) & 3, (c_p + 3) & 3};

    // 0..101: opp_hand (3, 34) / 4
    // 102..203: opp_can_win (3, 34)
    // 204..209: opp_fan (3, 2) / 13
    for (int r = 0; r < 3; ++r) {
        int op = others[r];
        uint64_t cw = st.can_win_bits[op];
        for (int t = 0; t < 34; ++t) {
            store_val(&out_priv[r * 34 + t], (float)st.hand[op][t] * 0.25f);
            store_val(&out_priv[102 + r * 34 + t], (((cw >> t) & 1ULL) != 0ULL) ? 1.0f : 0.0f);
        }
        store_val(&out_priv[204 + r * 2 + 0], (float)st.fan[op][0] / 13.0f);
        store_val(&out_priv[204 + r * 2 + 1], (float)st.fan[op][1] / 13.0f);
    }

    // 210..243: live-wall remaining counts [last_deck_ix .. next_deck_ix] / 4
    int8_t deck_cnt[34] = {0};
    int lo = (int)st.last_deck_ix;
    int hi = (int)st.next_deck_ix;
    for (int ix = lo; ix <= hi; ++ix) {
        if (ix >= 0 && ix < 136) {
            int tt = to_tile_type(st.deck[ix]);
            if (tt >= 0 && tt < 34) deck_cnt[tt] += 1;
        }
    }
    for (int t = 0; t < 34; ++t) {
        store_val(&out_priv[210 + t], (float)deck_cnt[t] * 0.25f);
    }
}

} // namespace haku
