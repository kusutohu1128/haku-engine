#pragma once
// HakuEngine: Complete 4-Player Riichi Mahjong State Machine (CPU / CUDA Unified)
// 100% bit-exact parity with Mahjax 0.3.3 (common/env.py + common/logic.py) with O(1) incremental history.

#include "haku_types.h"
#include "haku_shanten_yaku.h"

namespace haku {

// -----------------------------------------------------------------------------
// Fast Per-Table GPU/CPU PRNG (SplitMix64 + Fisher-Yates 136-tile shuffle)
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

HAKU_HD HAKU_INLINE uint32_t rng_bounded(uint64_t& state, uint32_t bound) {
    // Fast unbiased/near-unbiased 64-bit fixed-point multiply
    uint64_t r = splitmix64_next(state);
    return (uint32_t)(((uint64_t)(uint32_t)r * (uint64_t)bound) >> 32);
}

HAKU_HD inline void deal_random_wall(uint64_t& rng, int8_t out_deck[136], bool use_red_fives) {
    uint8_t ids[136];
    for (int i = 0; i < 136; ++i) ids[i] = (uint8_t)i;
    for (int i = 135; i > 0; --i) {
        uint32_t j = rng_bounded(rng, (uint32_t)(i + 1));
        uint8_t tmp = ids[i];
        ids[i] = ids[j];
        ids[j] = tmp;
    }
    for (int i = 0; i < 136; ++i) {
        out_deck[i] = (int8_t)from_physical_id_to_tile((int)ids[i], use_red_fives);
    }
}

// -----------------------------------------------------------------------------
// Hand37 <-> Hand34 Manipulation Helpers
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE void sync_hand34_row(TableState& st, int p) {
    #pragma unroll
    for (int t = 0; t < 34; ++t) st.hand[p][t] = st.hand_with_red[p][t];
    st.hand[p][4] += st.hand_with_red[p][34];
    st.hand[p][13] += st.hand_with_red[p][35];
    st.hand[p][22] += st.hand_with_red[p][36];
}

HAKU_HD HAKU_INLINE bool has_red_of(const int8_t h37[37], int tt) {
    if (tt == 4) return h37[34] > 0;
    if (tt == 13) return h37[35] > 0;
    if (tt == 22) return h37[36] > 0;
    return false;
}

HAKU_HD HAKU_INLINE bool can_no_red_chi(const int8_t h37[37], int tile, int action) {
    int tt = to_tile_type(tile);
    if (tt >= 27) return false;
    int num = tt % 9;
    int ci = Action::chi_index(action);
    if (ci == 0) return (num < 7) && (h37[tt + 1] > 0) && (h37[tt + 2] > 0);
    if (ci == 1) return (num > 0 && num < 8) && (h37[tt - 1] > 0) && (h37[tt + 1] > 0);
    if (ci == 2) return (num > 1) && (h37[tt - 2] > 0) && (h37[tt - 1] > 0);
    return false;
}

HAKU_HD HAKU_INLINE bool can_red_chi(const int8_t h37[37], const int8_t h34[34], int tile, int action) {
    int tt = to_tile_type(tile);
    if (tt >= 27) return false;
    int num = tt % 9;
    int ci = Action::chi_index(action);
    bool base_ok = false;
    bool red_nb = false;
    if (ci == 0) {
        base_ok = (num < 7) && (h34[tt + 1] > 0) && (h34[tt + 2] > 0);
        red_nb = base_ok && (has_red_of(h37, tt + 1) || has_red_of(h37, tt + 2));
    } else if (ci == 1) {
        base_ok = (num > 0 && num < 8) && (h34[tt - 1] > 0) && (h34[tt + 1] > 0);
        red_nb = base_ok && (has_red_of(h37, tt - 1) || has_red_of(h37, tt + 1));
    } else if (ci == 2) {
        base_ok = (num > 1) && (h34[tt - 2] > 0) && (h34[tt - 1] > 0);
        red_nb = base_ok && (has_red_of(h37, tt - 2) || has_red_of(h37, tt - 1));
    }
    return base_ok && red_nb;
}

HAKU_HD HAKU_INLINE void apply_chi_to_h37(int8_t h37[37], int tile, int action) {
    int tt = to_tile_type(tile);
    int ci = Action::chi_index(action);
    int start = tt - ci;
    bool red = Action::is_red_chi(action);
    for (int i = start; i < start + 3; ++i) {
        if (i == tt) continue;
        int rem = (red && has_red_of(h37, i)) ? to_red_tile(i) : i;
        h37[rem] -= 1;
    }
}

HAKU_HD HAKU_INLINE bool can_no_red_pon(const int8_t h37[37], int tile) {
    return h37[to_tile_type(tile)] >= 2;
}

HAKU_HD HAKU_INLINE bool can_red_pon(const int8_t h37[37], int tile) {
    int tt = to_tile_type(tile);
    return is_tile_type_five(tt) && (h37[tt] > 0) && (h37[to_red_tile(tt)] > 0);
}

HAKU_HD HAKU_INLINE bool can_open_kan_h37(const int8_t h37[37], int tile) {
    int tt = to_tile_type(tile);
    if (is_tile_type_five(tt)) {
        return (h37[tt] == 3) || (h37[to_red_tile(tt)] == 1 && h37[tt] == 2);
    }
    return h37[tt] == 3;
}

HAKU_HD HAKU_INLINE bool can_closed_kan_h37(const int8_t h37[37], int tt) {
    if (is_tile_type_five(tt)) {
        return (h37[tt] == 3) && (h37[to_red_tile(tt)] == 1);
    }
    return h37[tt] == 4;
}

HAKU_HD HAKU_INLINE bool can_added_kan_h34(const int8_t h34[34], int tt) {
    return h34[tt] == 1;
}

// -----------------------------------------------------------------------------
// State Helpers & Incremental O(1) Action History Recording
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE int sum_n_kan(const TableState& st) {
    return (int)st.n_kan[0] + (int)st.n_kan[1] + (int)st.n_kan[2] + (int)st.n_kan[3];
}

HAKU_HD HAKU_INLINE int sum_meld_counts(const TableState& st) {
    return (int)st.meld_counts[0] + (int)st.meld_counts[1] + (int)st.meld_counts[2] + (int)st.meld_counts[3];
}

HAKU_HD HAKU_INLINE bool kan_limit_reached(const TableState& st) {
    return sum_n_kan(st) >= MAX_KANS_PER_ROUND;
}

HAKU_HD HAKU_INLINE bool is_four_kan_draw(const TableState& st) {
    if (!kan_limit_reached(st)) return false;
    int players_with_kan = (st.n_kan[0] > 0) + (st.n_kan[1] > 0) + (st.n_kan[2] > 0) + (st.n_kan[3] > 0);
    return players_with_kan >= 2;
}

HAKU_HD HAKU_INLINE bool live_wall_is_empty(const TableState& st) {
    return st.next_deck_ix < (int32_t)st.last_deck_ix;
}

HAKU_HD HAKU_INLINE bool is_uninterrupted_first_turn(const TableState& st, int32_t next_ix) {
    int32_t live_draws_made = FIRST_DRAW_IDX - next_ix;
    return (live_draws_made <= NUM_PLAYERS) && (sum_meld_counts(st) == 0);
}

HAKU_HD HAKU_INLINE bool is_four_wind_draw(const TableState& st) {
    if (st.discard_counts[0] <= 0 || st.discard_counts[1] <= 0 ||
        st.discard_counts[2] <= 0 || st.discard_counts[3] <= 0) return false;
    int t0 = RiverOp::decode_tile(st.river[0][0]);
    int tt0 = to_tile_type(t0);
    if (tt0 < 27 || tt0 >= 31) return false;
    for (int p = 1; p < 4; ++p) {
        int tp = RiverOp::decode_tile(st.river[p][0]);
        if (tp != t0) return false; // note: wind tiles 27..30 have no red variants, tp == t0
    }
    return is_uninterrupted_first_turn(st, st.next_deck_ix);
}

HAKU_HD HAKU_INLINE bool is_player_furiten(const TableState& st, int p) {
    return (st.furiten_by_discard[p] != 0) || (st.furiten_by_pass[p] != 0);
}

HAKU_HD HAKU_INLINE void clear_furiten_by_pass(TableState& st, int p) {
    st.furiten_by_pass[p] = (st.furiten_by_pass[p] != 0 && st.riichi[p] != 0) ? 1 : 0;
}

HAKU_HD HAKU_INLINE Mask87 claims_open_to(const Mask87 player_masks[4], int player) {
    bool other_ron = false;
    bool other_pon = false;
    constexpr uint32_t PON_KAN_HI_BITS =
        (1u << (Action::PON - 64)) | (1u << (Action::PON_RED - 64)) | (1u << (Action::OPEN_KAN - 64));
    constexpr uint32_t CHI_HI_BITS =
        (1u << (Action::CHI_L - 64)) | (1u << (Action::CHI_L_RED - 64)) |
        (1u << (Action::CHI_M - 64)) | (1u << (Action::CHI_M_RED - 64)) |
        (1u << (Action::CHI_R - 64)) | (1u << (Action::CHI_R_RED - 64));
    constexpr uint32_t RON_PASS_HI_BITS =
        (1u << (Action::RON - 64)) | (1u << (Action::PASS - 64));

    for (int p = 0; p < 4; ++p) {
        if (p == player) continue;
        if (player_masks[p].get(Action::RON)) other_ron = true;
        if ((player_masks[p].hi & PON_KAN_HI_BITS) != 0u) other_pon = true;
    }

    Mask87 m = player_masks[player];
    if (other_ron) m.hi &= ~PON_KAN_HI_BITS;
    if (other_ron || other_pon) m.hi &= ~CHI_HI_BITS;
    if (m.get(Action::RON)) {
        m.lo = 0ULL;
        m.hi &= RON_PASS_HI_BITS;
    }
    return m;
}

HAKU_HD inline void write_action_history(TableState& st, int player, int action, bool is_recorded) {
    if (!is_recorded) return;

    bool is_tsumogiri = (action == Action::TSUMOGIRI);
    bool is_discard = ((action >= 0 && action < NUM_TILE_TYPES_WITH_RED) || is_tsumogiri);
    int hist_act = is_tsumogiri ? (int)st.last_draw : action;
    if (!is_discard) hist_act = action;
    int8_t hist_tsumo = is_discard ? (int8_t)(is_tsumogiri ? 1 : 0) : (int8_t)-1;

    int32_t cursor = st.round_step;
    int32_t idx = (cursor < ACTION_HISTORY_CAP - 1) ? cursor : (ACTION_HISTORY_CAP - 1);
    if (cursor >= ACTION_HISTORY_CAP) st.history_overflow = 1;

    st.action_history[0][idx] = (int8_t)player;
    st.action_history[1][idx] = (int8_t)hist_act;
    st.action_history[2][idx] = hist_tsumo;
    st.round_step = (cursor + 1 < ACTION_HISTORY_CAP) ? (cursor + 1) : ACTION_HISTORY_CAP;

    // Update O(1) incremental caches when not overflowing
    if (cursor < ACTION_HISTORY_CAP) {
        if (is_discard && hist_act >= 0 && hist_act < NUM_TILE_TYPES_WITH_RED) {
            int tt = to_tile_type(hist_act);
            if (is_tsumogiri) st.tsumogiri_cnt[player][tt] += 1;
            else st.tedashi_cnt[player][tt] += 1;

            st.genbutsu_bits[player] |= (1ULL << tt);
            for (int s = 0; s < 4; ++s) {
                if (st.riichi_recorded_step[s] >= 0) {
                    st.passed_after_riichi_bits[s] |= (1ULL << tt);
                }
            }
            if (st.riichi_recorded_step[player] >= 0 && st.riichi_decl_tile[player] < 0) {
                st.riichi_decl_tile[player] = (int8_t)tt;
            }
            uint8_t ord = ++st.disc_ordinal_cnt[player];
            if (st.first_disc_ord[player][tt] == 0) st.first_disc_ord[player][tt] = ord;
            st.last_disc_ord[player][tt] = ord;

            uint16_t rmask = 0u;
            for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
            uint16_t ev = (uint16_t)((player & 3) | (EV_DISCARD << 2) | ((is_tsumogiri ? 1 : 0) << 4) |
                                     (((hist_act + 1) & 63) << 5) | (rmask << 11));
            st.pub_ev_packed[st.n_pub_ev++] = ev;
            st.last_disc_raw_tile = (int8_t)hist_act;
        } else if (!is_discard) {
            if (action == Action::RIICHI) {
                if (st.riichi_recorded_step[player] < 0) st.riichi_recorded_step[player] = (int16_t)idx;
                uint16_t rmask = 0u;
                for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
                uint16_t ev = (uint16_t)((player & 3) | (EV_RIICHI << 2) | (0 << 4) | (0 << 5) | (rmask << 11));
                st.pub_ev_packed[st.n_pub_ev++] = ev;
            } else {
                bool is_open_call = (action >= Action::PON && action <= Action::CHI_R_RED);
                bool is_self_kan = (action >= 37 && action < 71);
                if (is_open_call || is_self_kan) {
                    int raw_tile = is_open_call ? (int)st.last_disc_raw_tile : (action - 37);
                    int enc_tile = (raw_tile >= 0 && raw_tile < 37) ? (raw_tile + 1) : 0;
                    uint16_t rmask = 0u;
                    for (int s = 0; s < 4; ++s) if (st.riichi_recorded_step[s] >= 0) rmask |= (uint16_t)(1u << s);
                    uint16_t ev = (uint16_t)((player & 3) | (EV_CALL << 2) | (0 << 4) |
                                             ((enc_tile & 63) << 5) | (rmask << 11));
                    st.pub_ev_packed[st.n_pub_ev++] = ev;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Dora Counts & Yaku Lookahead
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE void build_dora_counts(
    const int8_t dora_ind[5],
    const int8_t ura_ind[5],
    int8_t out_dora[34],
    int8_t out_ura[34]
) {
    #pragma unroll
    for (int i = 0; i < 34; ++i) { out_dora[i] = 0; out_ura[i] = 0; }
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (dora_ind[k] != -1) {
            int d = dora_indicator_to_dora(dora_ind[k]);
            if (d >= 0) out_dora[d] += 1;
        }
        if (ura_ind[k] != -1) {
            int u = dora_indicator_to_dora(ura_ind[k]);
            if (u >= 0) out_ura[u] += 1;
        }
    }
}

HAKU_HD inline void run_yaku_lookahead(
    const HakuLUTs& luts,
    TableState& st,
    int ron_tile,
    int next_tsumo_tile,
    const int8_t* ron_dora_ind_override,
    const int8_t* ron_ura_ind_override,
    bool use_red_fives
) {
    int8_t tsumo_dora[34], tsumo_ura[34];
    build_dora_counts(st.dora_indicators, st.ura_dora_indicators, tsumo_dora, tsumo_ura);

    int8_t ron_dora[34], ron_ura[34];
    if (ron_dora_ind_override != nullptr) {
        build_dora_counts(ron_dora_ind_override, ron_ura_ind_override, ron_dora, ron_ura);
    } else {
        for (int i = 0; i < 34; ++i) { ron_dora[i] = tsumo_dora[i]; ron_ura[i] = tsumo_ura[i]; }
    }

    int prev_wind = ((int)st.round / 4) & 3;
    for (int p = 0; p < 4; ++p) {
        int sw = st.seat_wind[p];
        bool rch = (st.riichi[p] != 0);
        YakuResult r_ron = judge_hand_yaku(
            luts, st.hand_with_red[p], st.melds[p], st.meld_counts[p],
            ron_tile, rch, /*is_ron=*/true, prev_wind, sw, ron_dora, ron_ura, use_red_fives);
        st.has_yaku[p][COL_CURRENT_TILE] = r_ron.has_yaku ? 1 : 0;
        st.fan[p][COL_CURRENT_TILE] = r_ron.fan;
        st.fu[p][COL_CURRENT_TILE] = r_ron.fu;

        YakuResult r_tsumo = judge_hand_yaku(
            luts, st.hand_with_red[p], st.melds[p], st.meld_counts[p],
            next_tsumo_tile, rch, /*is_ron=*/false, prev_wind, sw, tsumo_dora, tsumo_ura, use_red_fives);
        st.has_yaku[p][COL_NEXT_DRAW] = r_tsumo.has_yaku ? 1 : 0;
        st.fan[p][COL_NEXT_DRAW] = r_tsumo.fan;
        st.fu[p][COL_NEXT_DRAW] = r_tsumo.fu;
    }
}

HAKU_HD HAKU_INLINE void promote_next_draw_yaku(TableState& st, int p) {
    st.has_yaku[p][COL_CURRENT_TILE] = st.has_yaku[p][COL_NEXT_DRAW];
    st.fan[p][COL_CURRENT_TILE] = st.fan[p][COL_NEXT_DRAW];
    st.fu[p][COL_CURRENT_TILE] = st.fu[p][COL_NEXT_DRAW];
}

// -----------------------------------------------------------------------------
// Legal Action Mask Builders
// -----------------------------------------------------------------------------
HAKU_HD inline Mask87 build_mask_after_draw(
    const HakuLUTs& luts,
    const TableState& st,
    const RuleConfig& cfg,
    int c_p,
    int new_tile,
    bool eval_is_haitei,
    int32_t live_draws_left,
    int32_t next_ix_for_kyuushu
) {
    Mask87 m;
    m.clear();
    int new_tt = to_tile_type(new_tile);

    // Discards 0..36 & TSUMOGIRI
    for (int t = 0; t < 37; ++t) {
        bool ok = (t == new_tile) ? (st.hand_with_red[c_p][t] >= 2) : (st.hand_with_red[c_p][t] > 0);
        if (ok) m.set(t, true);
    }
    m.set(Action::TSUMOGIRI, true);

    // Closed / Added Kan (37..70)
    bool cannot_kan = kan_limit_reached(st);
    if (!eval_is_haitei && !cannot_kan) {
        for (int tt = 0; tt < 34; ++tt) {
            bool ck = can_closed_kan_h37(st.hand_with_red[c_p], tt);
            bool ak = can_added_kan_h34(st.hand[c_p], tt) && (st.pon_info[c_p][tt] > 0);
            if (ck || ak) m.set(37 + tt, true);
        }
    }

    // Riichi
    bool no_next_draw = (live_draws_left < MIN_LIVE_DRAWS_FOR_RIICHI);
    bool cannot_afford = (st.score[c_p] < RIICHI_BET_SCORE);
    if (st.riichi[c_p] == 0 && st.is_hand_concealed[c_p] != 0 && !no_next_draw && !cannot_afford) {
        if (can_riichi_34(luts, st.hand[c_p])) m.set(Action::RIICHI, true);
    }

    // Tsumo
    bool can_tsumo = ((st.can_win_bits[c_p] >> new_tt) & 1ULL) != 0ULL;
    if (can_tsumo && (st.is_hand_concealed[c_p] != 0 || st.can_after_kan != 0 ||
                      eval_is_haitei || st.has_yaku[c_p][COL_NEXT_DRAW] != 0)) {
        m.set(Action::TSUMO, true);
    }

    // Kyuushu Kyuuhai
    if (cfg.enable_special_abortive_draw && can_kyuushu_34(st.hand[c_p]) &&
        is_uninterrupted_first_turn(st, next_ix_for_kyuushu)) {
        m.set(Action::KYUUSHU, true);
    }
    return m;
}

HAKU_HD inline Mask87 build_mask_after_draw_in_riichi(
    const HakuLUTs& luts,
    const TableState& st,
    int c_p,
    int new_tile,
    bool eval_is_haitei
) {
    Mask87 m;
    m.clear();
    m.set(Action::TSUMOGIRI, true);
    int new_tt = to_tile_type(new_tile);

    // Closed Kan in Riichi: only if waits are unchanged
    if (!eval_is_haitei && !kan_limit_reached(st)) {
        if (can_closed_kan_h37(st.hand_with_red[c_p], new_tt)) {
            int8_t h34_after[34];
            for (int i = 0; i < 34; ++i) h34_after[i] = st.hand[c_p][i];
            h34_after[new_tt] -= 4;
            uint64_t new_waits = compute_can_win_bits(luts, h34_after);
            if (new_waits == st.can_win_bits[c_p]) {
                m.set(37 + new_tt, true);
            }
        }
    }

    if (((st.can_win_bits[c_p] >> new_tt) & 1ULL) != 0ULL) {
        m.set(Action::TSUMO, true);
    }
    return m;
}

HAKU_HD inline Mask87 build_discard_mask_after_chi(const int8_t h37_after[37], int target, int action) {
    Mask87 m;
    m.clear();
    int prohib_tt = MeldOp::prohibitive_after_chi(action, target);
    int target_tt = to_tile_type(target);
    for (int t = 0; t < 37; ++t) {
        if (h37_after[t] <= 0) continue;
        int tt = to_tile_type(t);
        if (tt == target_tt || (prohib_tt >= 0 && tt == prohib_tt)) continue;
        m.set(t, true);
    }
    return m;
}

HAKU_HD inline Mask87 build_mask_after_discard_for_player(
    const TableState& st,
    int p,
    int discarder,
    int tile
) {
    Mask87 m;
    m.clear();
    if (p == discarder) return m;

    bool haitei = (st.is_haitei != 0) || live_wall_is_empty(st);
    bool rch = (st.riichi[p] != 0);
    int src = (discarder - p + 4) & 3;
    bool cannot_meld = rch || haitei;
    bool cannot_kan = kan_limit_reached(st);

    if (!cannot_meld) {
        // CHI (only when discarder is to the left: src == 3)
        if (src == 3) {
            static constexpr int CHI_ACTS[6] = {
                Action::CHI_L, Action::CHI_L_RED, Action::CHI_M, Action::CHI_M_RED, Action::CHI_R, Action::CHI_R_RED
            };
            for (int k = 0; k < 6; ++k) {
                int a = CHI_ACTS[k];
                bool ok = Action::is_red_chi(a)
                    ? can_red_chi(st.hand_with_red[p], st.hand[p], tile, a)
                    : can_no_red_chi(st.hand_with_red[p], tile, a);
                if (ok) {
                    int8_t tmp37[37];
                    for (int i = 0; i < 37; ++i) tmp37[i] = st.hand_with_red[p][i];
                    apply_chi_to_h37(tmp37, tile, a);
                    if (build_discard_mask_after_chi(tmp37, tile, a).any()) {
                        m.set(a, true);
                    }
                }
            }
        }
        // PON / OPEN_KAN
        if (can_no_red_pon(st.hand_with_red[p], tile)) m.set(Action::PON, true);
        if (can_red_pon(st.hand_with_red[p], tile)) m.set(Action::PON_RED, true);
        if (!cannot_kan && can_open_kan_h37(st.hand_with_red[p], tile)) m.set(Action::OPEN_KAN, true);
    }

    // RON
    int tt = to_tile_type(tile);
    bool can_ron = ((st.can_win_bits[p] >> tt) & 1ULL) != 0ULL;
    bool has_yk = (st.has_yaku[p][COL_CURRENT_TILE] != 0);
    if (can_ron && (has_yk || haitei) && !is_player_furiten(st, p)) {
        m.set(Action::RON, true);
    }
    return m;
}

HAKU_HD HAKU_INLINE int next_ron_player(const Mask87 masks[4], int discarder, bool& out_any_ron) {
    int best_p = 0;
    int best_dist = 99;
    out_any_ron = false;
    for (int p = 0; p < 4; ++p) {
        if (masks[p].get(Action::RON)) {
            out_any_ron = true;
            int dist = (p - discarder + 4) & 3;
            // Note: if p == discarder (never for RON), dist == 0
            if (dist < best_dist) {
                best_dist = dist;
                best_p = p;
            }
        }
    }
    return best_p;
}

HAKU_HD HAKU_INLINE int next_meld_player(const Mask87 masks[4], int discarder, bool& out_any) {
    constexpr uint32_t CHI_HI_BITS =
        (1u << (Action::CHI_L - 64)) | (1u << (Action::CHI_L_RED - 64)) |
        (1u << (Action::CHI_M - 64)) | (1u << (Action::CHI_M_RED - 64)) |
        (1u << (Action::CHI_R - 64)) | (1u << (Action::CHI_R_RED - 64));

    int best_prio = -2;
    int best_p = 0;
    int ron_cnt = 0;
    out_any = false;

    for (int p = 0; p < 4; ++p) {
        bool c_ron = masks[p].get(Action::RON);
        bool c_kan = masks[p].get(Action::OPEN_KAN);
        bool c_pon = masks[p].get(Action::PON) || masks[p].get(Action::PON_RED);
        bool c_chi = (masks[p].hi & CHI_HI_BITS) != 0u;
        int prio = c_ron ? 3 : (c_kan ? 2 : (c_pon ? 1 : (c_chi ? 0 : -1)));
        if (prio >= 0) out_any = true;
        if (c_ron) ++ron_cnt;
        if (prio > best_prio) {
            best_prio = prio;
            best_p = p;
        }
    }
    if (ron_cnt > 1) {
        bool dummy;
        best_p = next_ron_player(masks, discarder, dummy);
    }
    return best_p;
}

// -----------------------------------------------------------------------------
// Round Initialization & Carry-Over
// -----------------------------------------------------------------------------
HAKU_HD inline void reset_round_fields(TableState& st) {
    st.legal_mask.clear();
    for (int p = 0; p < 4; ++p) {
        st.player_masks[p].clear();
        for (int t = 0; t < 34; ++t) {
            st.hand[p][t] = 0;
            st.pon_info[p][t] = 0;
            st.tedashi_cnt[p][t] = 0;
            st.tsumogiri_cnt[p][t] = 0;
            st.first_disc_ord[p][t] = 0;
            st.last_disc_ord[p][t] = 0;
        }
        for (int t = 0; t < 37; ++t) st.hand_with_red[p][t] = 0;
        st.can_win_bits[p] = 0ULL;
        st.fan[p][0] = 0; st.fan[p][1] = 0;
        st.fu[p][0] = 0; st.fu[p][1] = 0;
        st.has_yaku[p][0] = 0; st.has_yaku[p][1] = 0;
        for (int m = 0; m < 4; ++m) st.melds[p][m] = EMPTY_MELD;
        st.meld_counts[p] = 0;
        for (int r = 0; r < 24; ++r) st.river[p][r] = EMPTY_RIVER;
        st.discard_counts[p] = 0;
        st.n_kan[p] = 0;

        st.riichi[p] = 0;
        st.riichi_declared[p] = 0;
        st.double_riichi[p] = 0;
        st.ippatsu[p] = 0;
        st.furiten_by_discard[p] = 0;
        st.furiten_by_pass[p] = 0;
        st.is_hand_concealed[p] = 1;
        st.has_won[p] = 0;
        st.has_nagashi_mangan[p] = 1;

        st.rewards[p] = 0.0f;
        st.pending_rewards[p] = 0.0f;
        st.pending_winners[p] = 0;

        st.genbutsu_bits[p] = 0ULL;
        st.passed_after_riichi_bits[p] = 0ULL;
        st.riichi_recorded_step[p] = -1;
        st.riichi_decl_tile[p] = -1;
        st.disc_ordinal_cnt[p] = 0;
    }

    st.round_step = 0;
    st.history_overflow = 0;
    st.terminated_round = 0;
    st.next_deck_ix = FIRST_DRAW_IDX;
    st.last_deck_ix = DEAD_WALL_TILES;
    st.draw_next = 0;
    st.last_draw = -1;
    st.last_player = -1;
    st.target = -1;
    st.n_kan_doras = 0;
    st.dummy_count = 0;
    st.is_abortive_draw_normal = 0;
    st.is_haitei = 0;
    st.kan_declared = 0;
    st.can_after_kan = 0;
    st.can_robbing_kan = 0;
    st.terminated = 0;
    st.truncated = 0;

    for (int k = 0; k < 5; ++k) {
        st.dora_indicators[k] = -1;
        st.ura_dora_indicators[k] = -1;
    }
    for (int i = 0; i < ACTION_HISTORY_CAP; ++i) {
        st.action_history[0][i] = -1;
        st.action_history[1][i] = -1;
        st.action_history[2][i] = -1;
    }
    st.n_pub_ev = 0;
    st.last_disc_raw_tile = -1;
}

HAKU_HD inline void setup_round_from_current_deck(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg) {
    if (!cfg.use_red_fives) {
        for (int i = 0; i < 136; ++i) st.deck[i] = (int8_t)to_tile_type(st.deck[i]);
    }
    // Deal initial 13 tiles per player from deck[84..135]
    for (int p = 0; p < 4; ++p) {
        int base = NUM_PHYSICAL_TILES - INITIAL_HAND_TILES * NUM_PLAYERS + p * INITIAL_HAND_TILES;
        for (int i = 0; i < INITIAL_HAND_TILES; ++i) {
            st.hand_with_red[p][st.deck[base + i]] += 1;
        }
        sync_hand34_row(st, p);
        st.can_win_bits[p] = compute_can_win_bits(luts, st.hand[p]);
    }

    st.dora_indicators[0] = st.deck[FIRST_DORA_INDICATOR_IX];
    if (cfg.enable_ura_dora) {
        st.ura_dora_indicators[0] = st.deck[FIRST_DORA_INDICATOR_IX - 1];
    }

    // Dealer draws 14th tile (deck[83])
    int c_p = st.current_player;
    int new_tile = st.deck[st.next_deck_ix]; // 83
    int new_tt = to_tile_type(new_tile);

    int8_t dora_cnt[34], ura_cnt[34];
    build_dora_counts(st.dora_indicators, st.ura_dora_indicators, dora_cnt, ura_cnt);
    YakuResult yr = judge_hand_yaku(
        luts, st.hand_with_red[c_p], st.melds[c_p], st.meld_counts[c_p],
        new_tile, /*riichi=*/false, /*is_ron=*/false,
        ((int)st.round / 4) & 3, st.seat_wind[c_p], dora_cnt, ura_cnt, cfg.use_red_fives != 0);

    st.hand_with_red[c_p][new_tile] += 1;
    sync_hand34_row(st, c_p);

    Mask87 m = build_mask_after_draw(
        luts, st, cfg, c_p, new_tile, /*eval_is_haitei=*/false,
        /*live_draws_left=*/st.next_deck_ix - (int32_t)st.last_deck_ix,
        /*next_ix_for_kyuushu=*/st.next_deck_ix - 1);

    st.has_yaku[c_p][COL_CURRENT_TILE] = (((st.can_win_bits[c_p] >> new_tt) & 1ULL) != 0ULL) ? 1 : 0;
    st.fan[c_p][COL_CURRENT_TILE] = (yr.fu == 0) ? yr.fan : 0;
    st.fu[c_p][COL_CURRENT_TILE] = 0;

    st.player_masks[c_p] = m;
    st.legal_mask = m;
    st.next_deck_ix -= 1; // 82
    st.last_draw = (int8_t)new_tile;
    st.target = -1;
}

HAKU_HD inline void prepare_wall_for_round(TableState& st, const RuleConfig& cfg) {
    if (st.has_injected_next_deck) {
        for (int i = 0; i < 136; ++i) {
            int t = st.injected_next_deck[i];
            st.deck[i] = cfg.use_red_fives ? (int8_t)t : (int8_t)to_tile_type(t);
        }
        st.has_injected_next_deck = 0;
    } else {
        deal_random_wall(st.rng_state, st.deck, cfg.use_red_fives != 0);
    }
}

HAKU_HD inline void reset_table(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, uint64_t seed) {
    st.rng_state = seed;
    st.has_injected_next_deck = 0;
    int dealer = (int)rng_bounded(st.rng_state, 4u);

    reset_round_fields(st);
    st.step_count = 0;
    st.round = 0;
    st.round_limit = (cfg.round_mode == 1) ? 3 : 7;
    st.honba = 0;
    st.kyotaku = 0;
    st.dealer = (int8_t)dealer;
    st.current_player = (int8_t)dealer;
    for (int p = 0; p < 4; ++p) {
        int8_t w = (int8_t)((p - dealer + 4) & 3);
        st.init_wind[p] = w;
        st.seat_wind[p] = w;
        st.score[p] = STARTING_SCORE;
        st.order_points[p] = cfg.order_points[p];
    }
    prepare_wall_for_round(st, cfg);
    setup_round_from_current_deck(luts, st, cfg);
}

HAKU_HD inline void reset_table_from_deck(
    const HakuLUTs& luts,
    TableState& st,
    const RuleConfig& cfg,
    int dealer,
    const int8_t deck136[136],
    uint64_t seed = 1ULL
) {
    st.rng_state = seed;
    st.has_injected_next_deck = 0;
    reset_round_fields(st);
    st.step_count = 0;
    st.round = 0;
    st.round_limit = (cfg.round_mode == 1) ? 3 : 7;
    st.honba = 0;
    st.kyotaku = 0;
    st.dealer = (int8_t)dealer;
    st.current_player = (int8_t)dealer;
    for (int p = 0; p < 4; ++p) {
        int8_t w = (int8_t)((p - dealer + 4) & 3);
        st.init_wind[p] = w;
        st.seat_wind[p] = w;
        st.score[p] = STARTING_SCORE;
        st.order_points[p] = cfg.order_points[p];
    }
    for (int i = 0; i < 136; ++i) st.deck[i] = deck136[i];
    setup_round_from_current_deck(luts, st, cfg);
}

// -----------------------------------------------------------------------------
// Scoring, Ranking, Round-End & Action Transitions
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE void compute_rank_order(const TableState& st, int order[4]) {
    for (int i = 0; i < 4; ++i) order[i] = i;
    // Insertion sort on 4 elements: descending score, tie-break ascending init_wind
    for (int i = 1; i < 4; ++i) {
        int cur = order[i];
        int j = i - 1;
        while (j >= 0) {
            int prev = order[j];
            bool swap_needed = (st.score[cur] > st.score[prev]) ||
                               (st.score[cur] == st.score[prev] && st.init_wind[cur] < st.init_wind[prev]);
            if (!swap_needed) break;
            order[j + 1] = prev;
            --j;
        }
        order[j + 1] = cur;
    }
}

HAKU_HD HAKU_INLINE void compute_final_score(const TableState& st, int32_t out_final[4]) {
    int order[4];
    compute_rank_order(st, order);
    for (int p = 0; p < 4; ++p) out_final[p] = st.score[p];
    for (int r = 0; r < 4; ++r) {
        out_final[order[r]] += st.order_points[r];
    }
    out_final[order[0]] += RIICHI_BET_SCORE * (int32_t)st.kyotaku;
}

HAKU_HD HAKU_INLINE bool will_dealer_continue(const TableState& st) {
    int d = st.dealer;
    bool any_won = (st.has_won[0] | st.has_won[1] | st.has_won[2] | st.has_won[3]) != 0;
    bool other_won = any_won && (st.has_won[d] == 0);
    bool dealer_tenpai = (st.can_win_bits[d] != 0ULL);
    return (st.has_won[d] != 0) || (dealer_tenpai && !other_won);
}

HAKU_HD HAKU_INLINE bool is_game_end(const TableState& st, bool dealer_cont) {
    bool any_neg = (st.score[0] < 0) || (st.score[1] < 0) || (st.score[2] < 0) || (st.score[3] < 0);
    int32_t max_sc = st.score[0];
    for (int p = 1; p < 4; ++p) if (st.score[p] > max_sc) max_sc = st.score[p];

    bool is_final_round = (st.round >= st.round_limit);
    bool is_last_extra = (st.round >= st.round_limit + SUDDEN_DEATH_ROUNDS);
    int order[4];
    compute_rank_order(st, order);
    bool deal_passes = (!dealer_cont) || (order[0] == st.dealer);
    return any_neg || (is_last_extra && !dealer_cont) || (is_final_round && deal_passes && (max_sc >= TARGET_SCORE));
}

HAKU_HD inline void carry_over_to_next_round(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, bool dealer_cont) {
    int old_dealer = st.dealer;
    bool has_winner = (st.has_won[0] | st.has_won[1] | st.has_won[2] | st.has_won[3]) != 0;
    int next_dealer = dealer_cont ? old_dealer : ((old_dealer + 1) & 3);
    int8_t next_round = dealer_cont ? st.round : (int8_t)(st.round + 1);
    int32_t next_honba = (!has_winner || dealer_cont) ? (st.honba + 1) : 0;

    int8_t keep_round_limit = st.round_limit;
    int8_t keep_kyotaku = st.kyotaku;
    int32_t keep_step_count = st.step_count;
    int8_t keep_init_wind[4];
    int32_t keep_order_pts[4];
    int32_t keep_score[4];
    for (int p = 0; p < 4; ++p) {
        keep_init_wind[p] = st.init_wind[p];
        keep_order_pts[p] = st.order_points[p];
        keep_score[p] = st.score[p];
    }

    reset_round_fields(st);
    st.current_player = (int8_t)next_dealer;
    st.dealer = (int8_t)next_dealer;
    st.round = next_round;
    st.round_limit = keep_round_limit;
    st.honba = next_honba;
    st.kyotaku = keep_kyotaku;
    st.step_count = keep_step_count;
    for (int p = 0; p < 4; ++p) {
        st.init_wind[p] = keep_init_wind[p];
        st.seat_wind[p] = (int8_t)((p - next_dealer + 4) & 3);
        st.order_points[p] = keep_order_pts[p];
        st.score[p] = keep_score[p];
    }

    prepare_wall_for_round(st, cfg);
    setup_round_from_current_deck(luts, st, cfg);
}

HAKU_HD inline void trigger_special_abortive_draw(TableState& st) {
    Mask87 km;
    km.clear();
    km.set(Action::KYUUSHU, true);
    for (int p = 0; p < 4; ++p) st.player_masks[p] = km;
    st.legal_mask = km;
    st.draw_next = 0;
    st.kan_declared = 0;
    st.is_abortive_draw_normal = 0;
}

HAKU_HD inline void accept_riichi(TableState& st, const RuleConfig& cfg) {
    int l_p = (st.last_player >= 0) ? (int)st.last_player : 3;
    if (st.riichi[l_p] != 0) return;
    bool decl = (st.riichi_declared[l_p] != 0);
    st.riichi_declared[l_p] = 0;
    for (int p = 0; p < 4; ++p) st.rewards[p] = 0.0f;
    if (decl) {
        st.score[l_p] -= RIICHI_BET_SCORE;
        st.rewards[l_p] = (float)(-RIICHI_BET_SCORE);
        st.kyotaku += 1;
        st.riichi[l_p] = 1;
        st.ippatsu[l_p] = cfg.enable_ippatsu ? 1 : 0;
        st.double_riichi[l_p] = is_uninterrupted_first_turn(st, st.next_deck_ix) ? 1 : 0;
    }
}

HAKU_HD inline void turn_over_kan_dora(TableState& st, const RuleConfig& cfg) {
    int k = (int)st.n_kan_doras + 1;
    st.n_kan_doras = (int8_t)k;
    if (cfg.enable_kan_dora && k < MAX_DORA_INDICATORS) {
        int dix = FIRST_DORA_INDICATOR_IX - 2 * k;
        st.dora_indicators[k] = st.deck[dix];
        if (cfg.enable_ura_dora) {
            st.ura_dora_indicators[k] = st.deck[dix - 1];
        }
    }
}

HAKU_HD HAKU_INLINE void reveal_pending_kan_dora(TableState& st, const RuleConfig& cfg) {
    if ((int)st.n_kan_doras < sum_n_kan(st)) {
        turn_over_kan_dora(st, cfg);
    }
}

HAKU_HD HAKU_INLINE void check_pao(const TableState& st, int winner, bool& out_is_pao, int& out_pao_player) {
    bool open_set[34] = {false};
    int mc = st.meld_counts[winner];
    for (int i = 0; i < mc; ++i) {
        uint16_t m = st.melds[winner][i];
        int a = MeldOp::action(m);
        int s = MeldOp::src(m);
        if (a == Action::PON || a == Action::PON_RED || a == Action::OPEN_KAN || (Action::is_selfkan(a) && s != 0)) {
            int t = MeldOp::target(m);
            if (t >= 0 && t < 34) open_set[t] = true;
        }
    }
    bool dsg = open_set[31] && open_set[32] && open_set[33];
    bool dss = open_set[27] && open_set[28] && open_set[29] && open_set[30];
    int last_idx = -1;
    for (int i = 0; i < mc; ++i) {
        uint16_t m = st.melds[winner][i];
        int a = MeldOp::action(m);
        int s = MeldOp::src(m);
        bool is_os = (a == Action::PON || a == Action::PON_RED || a == Action::OPEN_KAN || (Action::is_selfkan(a) && s != 0));
        if (!is_os) continue;
        int t = MeldOp::target(m);
        if ((dsg && t >= 31 && t <= 33) || (dss && t >= 27 && t <= 30)) last_idx = i;
    }
    out_is_pao = (last_idx >= 0);
    out_pao_player = out_is_pao ? ((winner + MeldOp::src(st.melds[winner][last_idx])) & 3) : 0;
}

HAKU_HD HAKU_INLINE int32_t calc_win_score(int32_t basic_score, bool is_dealer) {
    int32_t mult = is_dealer ? 6 : 4;
    return (basic_score * mult + 99) / 100;
}

HAKU_HD HAKU_INLINE void calc_tsumo_payments(
    int winner, int dealer, int32_t basic_score, int32_t honba_per_payer, float out_rew[4]
) {
    int32_t s1 = (basic_score + 99) / 100;
    int32_t s2 = (basic_score * 2 + 99) / 100;
    if (winner == dealer) {
        for (int p = 0; p < 4; ++p) out_rew[p] = (float)(-s2 - honba_per_payer);
        out_rew[winner] = (float)(3 * s2 + 3 * honba_per_payer);
    } else {
        for (int p = 0; p < 4; ++p) out_rew[p] = (float)(-s1 - honba_per_payer);
        out_rew[dealer] = (float)(-s2 - honba_per_payer);
        out_rew[winner] = (float)(2 * s1 + s2 + 3 * honba_per_payer);
    }
}

HAKU_HD inline void settle_ron(TableState& st) {
    int lp = st.last_player;
    for (int dist = 0; dist < 4; ++dist) {
        int seat = (lp + dist) & 3;
        if (st.pending_winners[seat] != 0) {
            write_action_history(st, seat, Action::RON, true);
        }
    }
    int last_winner = 0;
    int best_dist = -1;
    for (int p = 0; p < 4; ++p) {
        if (st.pending_winners[p] != 0) {
            int d = (p - lp + 4) & 3;
            if (d > best_dist) { best_dist = d; last_winner = p; }
        }
    }
    st.current_player = (int8_t)last_winner;
    st.terminated_round = 1;
    Mask87 dm;
    dm.clear();
    dm.set(Action::DUMMY, true);
    for (int p = 0; p < 4; ++p) {
        st.score[p] = (int32_t)((float)st.score[p] + st.pending_rewards[p]);
        st.rewards[p] = st.pending_rewards[p];
        st.pending_rewards[p] = 0.0f;
        if (st.pending_winners[p] != 0) st.has_won[p] = 1;
        st.pending_winners[p] = 0;
        st.player_masks[p] = dm;
    }
    st.legal_mask = dm;
    st.kyotaku = 0;
    st.kan_declared = 0;
    st.draw_next = 0;
}

// -----------------------------------------------------------------------------
// Action Handlers (_discard, _pon, _chi, _kan, _pass, _riichi, _ron, _tsumo)
// -----------------------------------------------------------------------------
HAKU_HD inline void handle_discard(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, int action) {
    reveal_pending_kan_dora(st, cfg);
    int c_p = st.current_player;
    bool had_after_kan = (st.can_after_kan != 0);
    bool is_tsumogiri = (action == Action::TSUMOGIRI);
    int tile = is_tsumogiri ? (int)st.last_draw : action;
    bool is_riichi = (st.riichi_declared[c_p] != 0);

    st.river[c_p][st.discard_counts[c_p]] = RiverOp::encode_discard(tile, is_tsumogiri, is_riichi);
    st.discard_counts[c_p] += 1;
    st.last_draw = -1;
    st.has_nagashi_mangan[c_p] = (st.has_nagashi_mangan[c_p] != 0 && is_yaochu(tile)) ? 1 : 0;

    st.hand_with_red[c_p][tile] -= 1;
    sync_hand34_row(st, c_p);

    int next_tile = st.deck[st.next_deck_ix];
    run_yaku_lookahead(luts, st, tile, next_tile, nullptr, nullptr, cfg.use_red_fives != 0);

    uint64_t cw = compute_can_win_bits(luts, st.hand[c_p]);
    st.can_win_bits[c_p] = cw;

    bool furiten_riv = false;
    int dc = st.discard_counts[c_p];
    for (int r = 0; r < dc; ++r) {
        int rt = RiverOp::decode_tile(st.river[c_p][r]);
        if (rt >= 0 && ((cw >> to_tile_type(rt)) & 1ULL) != 0ULL) {
            furiten_riv = true;
            break;
        }
    }
    st.furiten_by_discard[c_p] = furiten_riv ? 1 : 0;
    st.ippatsu[c_p] = 0;

    Mask87 masks4[4];
    for (int p = 0; p < 4; ++p) {
        masks4[p] = build_mask_after_discard_for_player(st, p, c_p, tile);
    }

    // Missed yakunashi / furiten win sets furiten_by_pass
    int tt = to_tile_type(tile);
    for (int p = 0; p < 4; ++p) {
        if (p != c_p && (((st.can_win_bits[p] >> tt) & 1ULL) != 0ULL) && !masks4[p].get(Action::RON)) {
            st.furiten_by_pass[p] = 1;
        }
    }

    bool four_kan_draw = cfg.enable_special_abortive_draw && had_after_kan && is_four_kan_draw(st);
    if (four_kan_draw) {
        for (int p = 0; p < 4; ++p) {
            bool r = masks4[p].get(Action::RON);
            masks4[p].clear();
            if (r) masks4[p].set(Action::RON, true);
        }
    }

    bool any_meld = false;
    int next_mp = next_meld_player(masks4, c_p, any_meld);
    bool no_ron = !(masks4[0].get(Action::RON) || masks4[1].get(Action::RON) ||
                    masks4[2].get(Action::RON) || masks4[3].get(Action::RON));
    bool no_meld = !any_meld;
    bool abort_normal = live_wall_is_empty(st);

    st.can_after_kan = 0;
    if (abort_normal) st.is_haitei = 1;

    if (four_kan_draw && no_ron) {
        st.last_player = (int8_t)c_p;
        st.target = (int8_t)tile;
        accept_riichi(st, cfg);
        trigger_special_abortive_draw(st);
    } else if (no_meld || (abort_normal && no_ron)) {
        for (int p = 0; p < 4; ++p) st.player_masks[p] = masks4[p];
        st.current_player = (int8_t)((c_p + 1) & 3);
        st.last_player = (int8_t)c_p;
        st.target = -1;
        st.draw_next = 1;
        st.is_abortive_draw_normal = abort_normal ? 1 : 0;
        st.legal_mask = st.player_masks[st.current_player];
    } else {
        masks4[next_mp].set(Action::PASS, true);
        for (int p = 0; p < 4; ++p) st.player_masks[p] = masks4[p];
        st.current_player = (int8_t)next_mp;
        st.last_player = (int8_t)c_p;
        st.target = (int8_t)tile;
        st.draw_next = 0;
        st.legal_mask = st.player_masks[next_mp];
    }
}

HAKU_HD inline void handle_pon(TableState& st, const RuleConfig& cfg, int action) {
    int c_p = st.current_player;
    int l_p = st.last_player;
    int tar = st.target;
    accept_riichi(st, cfg);
    clear_furiten_by_pass(st, c_p);
    int src = (l_p - c_p + 4) & 3;
    uint16_t meld = MeldOp::init(action, tar, src);
    st.melds[c_p][st.meld_counts[c_p]] = meld;
    st.meld_counts[c_p] += 1;

    int tar_tt = to_tile_type(tar);
    if (action == Action::PON_RED) {
        st.hand_with_red[c_p][tar_tt] -= 1;
        st.hand_with_red[c_p][to_red_tile(tar_tt)] -= 1;
    } else {
        st.hand_with_red[c_p][tar_tt] -= 2;
    }
    sync_hand34_row(st, c_p);

    st.is_hand_concealed[c_p] = 0;
    st.pon_info[c_p][tar_tt] = (uint8_t)((src << 2) | (st.meld_counts[c_p] - 1));
    int r_idx = st.discard_counts[l_p] - 1;
    st.river[l_p][r_idx] = RiverOp::mark_meld(st.river[l_p][r_idx], action, src);

    for (int p = 0; p < 4; ++p) st.player_masks[p].clear();
    Mask87 pm;
    pm.clear();
    for (int t = 0; t < 37; ++t) {
        if (st.hand_with_red[c_p][t] > 0 && to_tile_type(t) != tar_tt) pm.set(t, true);
    }
    st.player_masks[c_p] = pm;
    st.legal_mask = pm;

    st.target = -1;
    st.has_nagashi_mangan[l_p] = 0;
    for (int p = 0; p < 4; ++p) st.ippatsu[p] = 0;
    st.draw_next = 0;
}

HAKU_HD inline void handle_chi(TableState& st, const RuleConfig& cfg, int action) {
    int c_p = st.current_player;
    int tar_p = st.last_player;
    int tar = st.target;
    accept_riichi(st, cfg);
    clear_furiten_by_pass(st, c_p);
    uint16_t meld = MeldOp::init(action, tar, 3);
    st.melds[c_p][st.meld_counts[c_p]] = meld;
    st.meld_counts[c_p] += 1;

    apply_chi_to_h37(st.hand_with_red[c_p], tar, action);
    sync_hand34_row(st, c_p);

    st.is_hand_concealed[c_p] = 0;
    for (int p = 0; p < 4; ++p) st.player_masks[p].clear();
    Mask87 cm = build_discard_mask_after_chi(st.hand_with_red[c_p], tar, action);
    st.player_masks[c_p] = cm;
    st.legal_mask = cm;

    int r_idx = st.discard_counts[tar_p] - 1;
    st.river[tar_p][r_idx] = RiverOp::mark_meld(st.river[tar_p][r_idx], action, 3);

    st.target = -1;
    st.has_nagashi_mangan[tar_p] = 0;
    for (int p = 0; p < 4; ++p) st.ippatsu[p] = 0;
    st.draw_next = 0;
}

HAKU_HD inline void handle_kan(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, int action) {
    int8_t face_down_dora[5], face_down_ura[5];
    for (int k = 0; k < 5; ++k) {
        face_down_dora[k] = st.dora_indicators[k];
        face_down_ura[k] = st.ura_dora_indicators[k];
    }
    int8_t face_down_n_kan_doras = st.n_kan_doras;

    reveal_pending_kan_dora(st, cfg);
    int c_p = st.current_player;
    bool is_open_kan = (action == Action::OPEN_KAN);
    int self_kan_tt = action - 37;
    int self_kan_tile = (!is_open_kan && has_red_of(st.hand_with_red[c_p], self_kan_tt) &&
                         st.hand_with_red[c_p][self_kan_tt] == 0)
        ? to_red_tile(self_kan_tt) : self_kan_tt;
    int tile = is_open_kan ? (int)st.target : self_kan_tile;
    int tt = to_tile_type(tile);
    int rinshan_tile = st.deck[RINSHAN_IX + sum_n_kan(st)];
    bool is_added_kan = (!is_open_kan) && (st.pon_info[c_p][tt] != 0);

    if (is_open_kan) {
        int l_p = st.last_player;
        accept_riichi(st, cfg);
        clear_furiten_by_pass(st, c_p);
        int src = (l_p - c_p + 4) & 3;
        st.melds[c_p][st.meld_counts[c_p]] = MeldOp::init(Action::OPEN_KAN, tile, src);
        st.meld_counts[c_p] += 1;
        if (is_tile_type_five(tt)) {
            if (is_tile_red(tile)) {
                st.hand_with_red[c_p][tt] -= 3;
            } else if (st.hand_with_red[c_p][to_red_tile(tt)] > 0) {
                st.hand_with_red[c_p][tt] -= 2;
                st.hand_with_red[c_p][to_red_tile(tt)] -= 1;
            } else {
                st.hand_with_red[c_p][tt] -= 3;
            }
        } else {
            st.hand_with_red[c_p][tt] -= 3;
        }
        sync_hand34_row(st, c_p);
        st.is_hand_concealed[c_p] = 0;
        int r_idx = st.discard_counts[l_p] - 1;
        st.river[l_p][r_idx] = RiverOp::mark_meld(st.river[l_p][r_idx], Action::OPEN_KAN, src);
        st.target = -1;
        st.has_nagashi_mangan[l_p] = 0;
    } else if (is_added_kan) {
        uint8_t pi = st.pon_info[c_p][tt];
        int pon_src = pi >> 2;
        int pon_idx = pi & 3;
        st.melds[c_p][pon_idx] = MeldOp::init(tt + 37, tt, pon_src);
        if (is_tile_type_five(tt)) {
            if (st.hand_with_red[c_p][tt] > 0) st.hand_with_red[c_p][tt] -= 1;
            else st.hand_with_red[c_p][to_red_tile(tt)] -= 1;
        } else {
            st.hand_with_red[c_p][tt] -= 1;
        }
        st.pon_info[c_p][tt] = 0;
        sync_hand34_row(st, c_p);
    } else {
        // Closed Kan
        st.melds[c_p][st.meld_counts[c_p]] = MeldOp::init(tt + 37, tt, 0);
        st.meld_counts[c_p] += 1;
        if (is_tile_type_five(tt)) {
            st.hand_with_red[c_p][to_red_tile(tt)] -= 1;
            st.hand_with_red[c_p][tt] -= 3;
        } else {
            st.hand_with_red[c_p][tt] -= 4;
        }
        sync_hand34_row(st, c_p);
        turn_over_kan_dora(st, cfg);
        st.last_deck_ix += 1;
    }

    run_yaku_lookahead(luts, st, tile, rinshan_tile, face_down_dora, face_down_ura, cfg.use_red_fives != 0);

    Mask87 chankan[4];
    for (int p = 0; p < 4; ++p) {
        chankan[p].clear();
        if (p != c_p && (((st.can_win_bits[p] >> tt) & 1ULL) != 0ULL) && !is_player_furiten(st, p)) {
            chankan[p].set(Action::RON, true);
        }
    }
    bool any_ron = false;
    int next_rp = next_ron_player(chankan, c_p, any_ron);

    if (is_added_kan && any_ron) {
        chankan[next_rp].set(Action::PASS, true);
        for (int p = 0; p < 4; ++p) st.player_masks[p] = chankan[p];
        st.target = (int8_t)tile;
        st.last_player = (int8_t)c_p;
        st.current_player = (int8_t)next_rp;
        st.legal_mask = chankan[next_rp];
        st.kan_declared = 1;
        st.draw_next = 0;
        for (int k = 0; k < 5; ++k) {
            st.dora_indicators[k] = face_down_dora[k];
            st.ura_dora_indicators[k] = face_down_ura[k];
        }
        st.n_kan_doras = face_down_n_kan_doras;
    } else {
        for (int p = 0; p < 4; ++p) st.player_masks[p].clear();
        st.legal_mask.clear();
        st.target = -1;
        if (is_added_kan) st.last_player = (int8_t)c_p;
        st.kan_declared = 1;
        st.draw_next = 0;
    }
}

HAKU_HD inline void handle_riichi(const HakuLUTs& luts, TableState& st) {
    int c_p = st.current_player;
    bool disc_tenpai[37];
    int8_t tmp34[34];
    for (int i = 0; i < 34; ++i) tmp34[i] = st.hand[c_p][i];

    bool tt_tenpai[34];
    for (int tt = 0; tt < 34; ++tt) {
        if (tmp34[tt] > 0) {
            --tmp34[tt];
            tt_tenpai[tt] = is_tenpai_34(luts, tmp34);
            ++tmp34[tt];
        } else {
            tt_tenpai[tt] = false;
        }
    }
    for (int t = 0; t < 37; ++t) {
        disc_tenpai[t] = (st.hand_with_red[c_p][t] > 0) && tt_tenpai[to_tile_type(t)];
    }

    Mask87 pm;
    pm.clear();
    for (int t = 0; t < 37; ++t) {
        if (disc_tenpai[t]) pm.set(t, true);
    }
    int ld = st.last_draw;
    if (ld >= 0 && ld < 37) {
        pm.set(ld, (st.hand_with_red[c_p][ld] >= 2) && disc_tenpai[ld]);
        pm.set(Action::TSUMOGIRI, disc_tenpai[ld]);
    }
    st.player_masks[c_p] = pm;
    st.legal_mask = pm;
    st.riichi_declared[c_p] = 1;
    st.draw_next = 0;
}

HAKU_HD inline void handle_ron(TableState& st, const RuleConfig& cfg) {
    int c_p = st.current_player;
    bool is_ippatsu = (st.ippatsu[c_p] != 0) && (st.riichi[c_p] != 0);
    bool is_dbl_riichi = (st.double_riichi[c_p] != 0);
    bool robbing_kan = (st.kan_declared != 0);
    bool is_houtei = (st.is_haitei != 0) && !robbing_kan;
    bool is_yakuman = (st.fu[c_p][COL_CURRENT_TILE] == 0);

    int32_t fan = st.fan[c_p][COL_CURRENT_TILE];
    if (!is_yakuman) {
        fan += (is_ippatsu ? 1 : 0) + (is_dbl_riichi ? 1 : 0) + (robbing_kan ? 1 : 0) + (is_houtei ? 1 : 0);
    }
    int32_t basic = yaku_basic_score(fan, st.fu[c_p][COL_CURRENT_TILE]);
    int32_t sc = calc_win_score(basic, st.dealer == c_p);

    bool is_first_ron = !(st.pending_winners[0] | st.pending_winners[1] | st.pending_winners[2] | st.pending_winners[3]);
    int32_t honba_pts = is_first_ron ? (st.honba * HONBA_SCORE) : 0;

    float rew[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool is_pao = false;
    int pao_p = 0;
    check_pao(st, c_p, is_pao, pao_p);
    if (cfg.enable_pao && is_pao) {
        rew[c_p] = (float)(sc + honba_pts);
        rew[pao_p] += -(float)sc * 0.5f - (float)honba_pts;
        rew[st.last_player] += -(float)sc * 0.5f;
    } else {
        rew[c_p] = (float)(sc + honba_pts);
        rew[st.last_player] = (float)(-sc - honba_pts);
    }
    if (is_first_ron) {
        rew[c_p] += (float)(RIICHI_BET_SCORE * (int32_t)st.kyotaku);
    }

    for (int p = 0; p < 4; ++p) {
        st.pending_rewards[p] = (is_first_ron ? 0.0f : st.pending_rewards[p]) + rew[p];
    }
    st.pending_winners[c_p] = 1;

    Mask87 rem_ron[4];
    for (int p = 0; p < 4; ++p) {
        rem_ron[p].clear();
        if (p != c_p && st.player_masks[p].get(Action::RON)) rem_ron[p].set(Action::RON, true);
    }
    bool any_rem_ron = false;
    int next_rp = next_ron_player(rem_ron, st.last_player, any_rem_ron);

    Mask87 open_c = claims_open_to(st.player_masks, c_p);
    st.player_masks[c_p] = st.player_masks[c_p] & (~open_c);

    int n_winners = (int)st.pending_winners[0] + (int)st.pending_winners[1] +
                    (int)st.pending_winners[2] + (int)st.pending_winners[3];
    bool is_triple_ron = cfg.enable_special_abortive_draw && (n_winners >= 3);
    if (is_triple_ron) {
        int lp = st.last_player;
        for (int dist = 0; dist < 4; ++dist) {
            int seat = (lp + dist) & 3;
            if (st.pending_winners[seat] != 0) write_action_history(st, seat, Action::RON, true);
        }
        for (int p = 0; p < 4; ++p) {
            st.pending_rewards[p] = 0.0f;
            st.pending_winners[p] = 0;
        }
        trigger_special_abortive_draw(st);
        return;
    }

    if (cfg.allow_double_ron && any_rem_ron) {
        st.current_player = (int8_t)next_rp;
        st.player_masks[next_rp].set(Action::PASS, true);
        st.legal_mask = st.player_masks[next_rp];
        st.draw_next = 0;
    } else {
        settle_ron(st);
    }
}

HAKU_HD inline void handle_tsumo(TableState& st, const RuleConfig& cfg) {
    int c_p = st.current_player;
    bool after_kan = (st.can_after_kan != 0);
    bool is_ippatsu = (st.ippatsu[c_p] != 0) && (st.riichi[c_p] != 0);
    bool is_dbl_riichi = (st.double_riichi[c_p] != 0);
    bool is_haitei = (st.is_haitei != 0) && !after_kan;
    bool pure_first = is_uninterrupted_first_turn(st, st.next_deck_ix);
    bool hand_yakuman = (st.fu[c_p][COL_CURRENT_TILE] == 0);
    bool is_yakuman = hand_yakuman || pure_first;

    int32_t fan = st.fan[c_p][COL_CURRENT_TILE];
    if (hand_yakuman) fan += (pure_first ? 1 : 0);
    else if (pure_first) fan = 1;

    if (!is_yakuman) {
        fan += (after_kan ? 1 : 0) + (is_ippatsu ? 1 : 0) + (is_dbl_riichi ? 1 : 0) + (is_haitei ? 1 : 0);
    }
    int32_t fu = is_yakuman ? 0 : st.fu[c_p][COL_CURRENT_TILE];
    int32_t basic = yaku_basic_score(fan, fu);

    int32_t honba_pp = st.honba * HONBA_PER_PAYER;
    float normal_rew[4];
    calc_tsumo_payments(c_p, st.dealer, basic, honba_pp, normal_rew);

    float rew[4] = {normal_rew[0], normal_rew[1], normal_rew[2], normal_rew[3]};
    bool is_pao = false;
    int pao_p = 0;
    check_pao(st, c_p, is_pao, pao_p);
    if (cfg.enable_pao && is_pao) {
        for (int p = 0; p < 4; ++p) rew[p] = 0.0f;
        rew[c_p] = normal_rew[c_p];
        rew[pao_p] = -normal_rew[c_p];
    }
    rew[c_p] += (float)(RIICHI_BET_SCORE * (int32_t)st.kyotaku);

    st.terminated_round = 1;
    st.kyotaku = 0;
    st.has_won[c_p] = 1;
    Mask87 dm;
    dm.clear();
    dm.set(Action::DUMMY, true);
    for (int p = 0; p < 4; ++p) {
        st.rewards[p] = rew[p];
        st.score[p] = (int32_t)((float)st.score[p] + rew[p]);
        st.player_masks[p] = dm;
    }
    st.legal_mask = dm;
}

HAKU_HD inline void handle_pass(TableState& st, const RuleConfig& cfg) {
    int c_p = st.current_player;
    bool robbing_kan = (st.kan_declared != 0);
    bool was_ron_p = st.player_masks[c_p].get(Action::RON);
    if (was_ron_p) st.furiten_by_pass[c_p] = 1;

    Mask87 open_c = claims_open_to(st.player_masks, c_p);
    st.player_masks[c_p] = st.player_masks[c_p] & (~open_c);

    Mask87 post_ron[4];
    for (int p = 0; p < 4; ++p) {
        post_ron[p].clear();
        if (st.player_masks[p].get(Action::RON)) post_ron[p].set(Action::RON, true);
    }
    bool any_ron = false;
    int next_rp = next_ron_player(post_ron, st.last_player, any_ron);
    bool is_post_ron = (st.pending_winners[0] | st.pending_winners[1] | st.pending_winners[2] | st.pending_winners[3]) != 0;

    bool any_meld = false;
    int next_mp = next_meld_player(st.player_masks, st.last_player, any_meld);
    bool no_meld = !any_meld;
    bool abort_normal = live_wall_is_empty(st);

    if (is_post_ron) {
        if (cfg.allow_double_ron && any_ron) {
            st.current_player = (int8_t)next_rp;
            st.player_masks[next_rp].set(Action::PASS, true);
            st.legal_mask = st.player_masks[next_rp];
            st.draw_next = 0;
        } else {
            settle_ron(st);
        }
    } else if (no_meld) {
        st.current_player = robbing_kan ? st.last_player : (int8_t)((st.last_player + 1) & 3);
        st.target = -1;
        st.draw_next = robbing_kan ? 0 : 1;
        st.is_abortive_draw_normal = abort_normal ? 1 : 0;
        st.legal_mask = st.player_masks[st.current_player];
    } else {
        st.current_player = (int8_t)next_mp;
        st.player_masks[next_mp].set(Action::PASS, true);
        st.legal_mask = st.player_masks[next_mp];
    }

    bool four_kan_draw = cfg.enable_special_abortive_draw && !robbing_kan && is_four_kan_draw(st);
    if (four_kan_draw && !is_post_ron && no_meld) {
        accept_riichi(st, cfg);
        trigger_special_abortive_draw(st);
    }
}

// -----------------------------------------------------------------------------
// Advance to Next Decision (_draw, _draw_rinshan, _abortive_draw_normal)
// -----------------------------------------------------------------------------
HAKU_HD inline void perform_draw(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg) {
    accept_riichi(st, cfg);
    int c_p = st.current_player;
    int32_t pre_next_ix = st.next_deck_ix;

    bool special_draw = is_four_wind_draw(st) ||
        (st.riichi[0] != 0 && st.riichi[1] != 0 && st.riichi[2] != 0 && st.riichi[3] != 0);
    if (cfg.enable_special_abortive_draw && special_draw) {
        trigger_special_abortive_draw(st);
        return;
    }

    bool haitei = (pre_next_ix == (int32_t)st.last_deck_ix);
    int new_tile = st.deck[pre_next_ix];
    st.hand_with_red[c_p][new_tile] += 1;
    sync_hand34_row(st, c_p);

    st.is_haitei = haitei ? 1 : 0;
    Mask87 m = (st.riichi[c_p] != 0)
        ? build_mask_after_draw_in_riichi(luts, st, c_p, new_tile, haitei)
        : build_mask_after_draw(
              luts, st, cfg, c_p, new_tile, haitei,
              /*live_draws_left=*/pre_next_ix - (int32_t)st.last_deck_ix,
              /*next_ix_for_kyuushu=*/pre_next_ix - 1);

    promote_next_draw_yaku(st, c_p);
    clear_furiten_by_pass(st, c_p);
    st.target = -1;
    st.next_deck_ix = pre_next_ix - 1;
    st.last_draw = (int8_t)new_tile;
    st.player_masks[c_p] = m;
    st.legal_mask = m;
    st.draw_next = 0;
}

HAKU_HD inline void perform_draw_rinshan(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg) {
    reveal_pending_kan_dora(st, cfg);
    int c_p = st.current_player;
    int sk = sum_n_kan(st);
    int rinshan_tile = st.deck[RINSHAN_IX + sk];
    bool pre_flipped = ((int)st.n_kan_doras > sk);

    for (int p = 0; p < 4; ++p) st.ippatsu[p] = 0;
    st.can_after_kan = 1;
    st.n_kan[c_p] += 1;
    st.kan_declared = 0;
    if (!pre_flipped) st.last_deck_ix += 1;

    // Recompute 13-tile waits post-kan BEFORE adding rinshan_tile
    st.can_win_bits[c_p] = compute_can_win_bits(luts, st.hand[c_p]);

    st.hand_with_red[c_p][rinshan_tile] += 1;
    sync_hand34_row(st, c_p);

    bool eval_haitei = live_wall_is_empty(st);
    Mask87 m = (st.riichi[c_p] != 0)
        ? build_mask_after_draw_in_riichi(luts, st, c_p, rinshan_tile, eval_haitei)
        : build_mask_after_draw(
              luts, st, cfg, c_p, rinshan_tile, eval_haitei,
              /*live_draws_left=*/st.next_deck_ix - (int32_t)st.last_deck_ix + 1,
              /*next_ix_for_kyuushu=*/st.next_deck_ix - 1);

    promote_next_draw_yaku(st, c_p);
    st.is_haitei = 0; // Rinshan draw itself is never Haitei
    st.last_draw = (int8_t)rinshan_tile;
    st.player_masks[c_p] = m;
    st.legal_mask = m;
}

HAKU_HD inline void perform_abortive_draw_normal(TableState& st, const RuleConfig& cfg) {
    bool any_nm = cfg.enable_nagashi_mangan &&
        ((st.has_nagashi_mangan[0] | st.has_nagashi_mangan[1] |
          st.has_nagashi_mangan[2] | st.has_nagashi_mangan[3]) != 0);

    int32_t rew_i[4] = {0, 0, 0, 0};
    if (any_nm) {
        int32_t mangan_basic = yaku_basic_score(5, 30); // 2000
        for (int w = 0; w < 4; ++w) {
            if (st.has_nagashi_mangan[w] != 0) {
                float mp[4];
                calc_tsumo_payments(w, st.dealer, mangan_basic, 0, mp);
                for (int p = 0; p < 4; ++p) rew_i[p] += (int32_t)mp[p];
            }
        }
    } else {
        int n_tp = 0;
        bool tp[4];
        for (int p = 0; p < 4; ++p) {
            tp[p] = (st.can_win_bits[p] != 0ULL);
            if (tp[p]) ++n_tp;
        }
        if (n_tp > 0 && n_tp < 4) {
            int32_t win_share = NOTEN_PENALTY_SCORE / n_tp;
            int32_t lose_share = -NOTEN_PENALTY_SCORE / (4 - n_tp);
            for (int p = 0; p < 4; ++p) rew_i[p] = tp[p] ? win_share : lose_share;
        }
    }

    Mask87 dm;
    dm.clear();
    dm.set(Action::DUMMY, true);
    for (int p = 0; p < 4; ++p) {
        st.rewards[p] = (float)rew_i[p];
        st.score[p] += rew_i[p];
        st.player_masks[p] = dm;
    }
    st.legal_mask = dm;
    st.terminated_round = 1;
    st.draw_next = 0;
}

HAKU_HD inline void advance_to_next_decision(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg) {
    if (st.draw_next != 0 && st.is_abortive_draw_normal == 0) {
        perform_draw(luts, st, cfg);
    }
    bool any_ron = st.player_masks[0].get(Action::RON) || st.player_masks[1].get(Action::RON) ||
                   st.player_masks[2].get(Action::RON) || st.player_masks[3].get(Action::RON);
    if (st.kan_declared != 0 && st.is_abortive_draw_normal == 0 && !any_ron) {
        perform_draw_rinshan(luts, st, cfg);
    }
    if (st.is_abortive_draw_normal != 0 && st.dummy_count == 0 && st.terminated == 0) {
        perform_abortive_draw_normal(st, cfg);
    }
    st.legal_mask = claims_open_to(st.player_masks, st.current_player);
}

// -----------------------------------------------------------------------------
// Top-Level `step_table` and `step_skip_forced_table` (Exact Mahjong4p.step)
// -----------------------------------------------------------------------------
HAKU_HD inline void step_table(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, int action) {
    if (st.terminated || st.truncated) {
        if (cfg.auto_reset_on_terminate) {
            reset_table(luts, st, cfg, splitmix64_next(st.rng_state));
        } else {
            for (int p = 0; p < 4; ++p) st.rewards[p] = 0.0f;
            return;
        }
    }

    bool is_illegal = !st.legal_mask.get(action);
    int prev_cp = st.current_player;
    for (int p = 0; p < 4; ++p) {
        st.order_points[p] = cfg.order_points[p];
        st.rewards[p] = 0.0f;
    }

    if (is_illegal) {
        for (int p = 0; p < 4; ++p) st.rewards[p] = 3.0f;
        st.rewards[prev_cp] = -1.0f;
        st.terminated = 1;
        st.player_masks[st.current_player].set_all();
        st.legal_mask.set_all();
        return;
    }

    // 1. Append to action_history (PASS and RON are not recorded here)
    bool record_now = (action != Action::PASS) && (action != Action::RON);
    write_action_history(st, st.current_player, action, record_now);

    // 2. Dispatch ONLY the active action branch (true SIMT branching!)
    if ((action >= 0 && action < 37) || action == Action::TSUMOGIRI) {
        handle_discard(luts, st, cfg, action);
    } else if ((action >= 37 && action < 71) || action == Action::OPEN_KAN) {
        handle_kan(luts, st, cfg, action);
    } else if (action == Action::RIICHI) {
        handle_riichi(luts, st);
    } else if (action == Action::RON) {
        handle_ron(st, cfg);
    } else if (action == Action::TSUMO) {
        handle_tsumo(st, cfg);
    } else if (action == Action::PON || action == Action::PON_RED) {
        handle_pon(st, cfg, action);
    } else if (action >= Action::CHI_L && action <= Action::CHI_R_RED) {
        handle_chi(st, cfg, action);
    } else if (action == Action::PASS) {
        handle_pass(st, cfg);
    } else if (action == Action::KYUUSHU) {
        // Special abortive draw -> dealer continues, honba + 1
        carry_over_to_next_round(luts, st, cfg, /*dealer_cont=*/true);
    } else if (action == Action::DUMMY && cfg.round_end == 1) {
        // Confirm round_end mode
        if (st.dummy_count == 3) {
            bool dc = will_dealer_continue(st);
            if (is_game_end(st, dc)) {
                st.terminated = 1;
                st.current_player = st.dealer;
                st.dummy_count = 0;
            } else {
                carry_over_to_next_round(luts, st, cfg, dc);
                st.current_player = st.dealer;
                st.dummy_count = 0;
            }
        } else {
            bool dc = will_dealer_continue(st);
            bool ge = is_game_end(st, dc);
            if (st.dummy_count == 0 && ge) {
                int32_t fs[4];
                compute_final_score(st, fs);
                for (int p = 0; p < 4; ++p) {
                    st.rewards[p] = (float)(fs[p] - st.score[p]);
                    st.score[p] = fs[p];
                }
                st.terminated = 1;
            }
            st.current_player = (int8_t)((st.current_player + 1) & 3);
            st.dummy_count += 1;
            st.legal_mask = st.player_masks[st.current_player];
        }
    }

    // 3. Advance to next decision
    advance_to_next_decision(luts, st, cfg);
    st.step_count += 1;

    // 4. Single-round mode check
    bool one_round = (cfg.round_mode == 0);
    if (st.terminated_round && one_round) {
        st.terminated = 1;
    }

    // 5. Auto round_end transition (no DUMMY steps)
    if (cfg.round_end == 0 && !one_round && st.terminated_round && !st.terminated) {
        int32_t fs[4];
        compute_final_score(st, fs);
        bool dc = will_dealer_continue(st);
        if (is_game_end(st, dc)) {
            for (int p = 0; p < 4; ++p) {
                st.rewards[p] += (float)(fs[p] - st.score[p]);
                st.score[p] = fs[p];
            }
            st.terminated = 1;
        } else {
            float keep_rew[4] = {st.rewards[0], st.rewards[1], st.rewards[2], st.rewards[3]};
            int32_t keep_sc = st.step_count;
            carry_over_to_next_round(luts, st, cfg, dc);
            st.current_player = st.dealer;
            st.legal_mask = claims_open_to(st.player_masks, st.current_player);
            for (int p = 0; p < 4; ++p) st.rewards[p] = keep_rew[p];
            st.step_count = keep_sc;
        }
    }

    if (st.terminated) {
        st.player_masks[st.current_player].set_all();
        st.legal_mask.set_all();
    }
}

HAKU_HD inline void step_skip_forced_table(
    const HakuLUTs& luts,
    TableState& st,
    const RuleConfig& cfg,
    int action,
    float out_acc_rewards[4],
    int max_skip = 16
) {
    step_table(luts, st, cfg, action);
    for (int p = 0; p < 4; ++p) out_acc_rewards[p] = st.rewards[p];

    for (int i = 0; i < max_skip; ++i) {
        if (st.terminated || st.legal_mask.popcount() != 1) break;
        int forced = st.legal_mask.first_action();
        step_table(luts, st, cfg, forced);
        for (int p = 0; p < 4; ++p) out_acc_rewards[p] += st.rewards[p];
    }
}

// -----------------------------------------------------------------------------
// Single-Round Context Injection / Extraction (Phase 1A trainer bridge)
// -----------------------------------------------------------------------------
// Exact twin of colab_mahjax_v1 `init_single_ctx` (phase2_ab_trainer / phase2d_arm_bplusplus_v2):
//   d  = dealer dealt by the plain init (kept),  j = (p - d) % 4  (dealer-relative index of absolute seat p)
//   score[p] = scores_rel[j],  init_wind[p] = (round_idx + j) % 4,  round / honba / kyotaku replaced,
//   and RIICHI re-gated for the current player's affordability (fast_mahjax.init_single_with_context).
// Applied AFTER the round was set up with the default round=0 / score=250 (as Mahjax does), so every cached
// field computed during the deal (yaku lookahead, masks) is bit-identical to Mahjax's post-hoc `replace`.
HAKU_HD inline void apply_single_round_context(
    TableState& st,
    const int32_t scores_rel[4],
    int32_t round_idx,
    int32_t honba,
    int32_t kyotaku
) {
    const int d = st.dealer;
    for (int p = 0; p < 4; ++p) {
        const int j = (p - d + 4) & 3;
        st.score[p] = scores_rel[j];
        st.init_wind[p] = (int8_t)((((round_idx + j) % 4) + 4) % 4);
    }
    st.round = (int8_t)round_idx;
    st.honba = honba;
    st.kyotaku = (int8_t)kyotaku;
    const int c_p = st.current_player;
    if (st.score[c_p] < RIICHI_BET_SCORE) {
        st.player_masks[c_p].set(Action::RIICHI, false);
        st.legal_mask.set(Action::RIICHI, false);
    }
}

HAKU_HD inline void skip_forced_after_reset(const HakuLUTs& luts, TableState& st, const RuleConfig& cfg, int max_skip = 16) {
    for (int i = 0; i < max_skip && !st.terminated && st.legal_mask.popcount() == 1; ++i) {
        step_table(luts, st, cfg, st.legal_mask.first_action());
    }
}

// ctx (12,) f32 == phase2_ab_trainer.ctx_of(state): [score x4 (abs), round, honba, kyotaku, dealer, init_wind x4 (abs)]
HAKU_HD HAKU_INLINE void write_context_f32(const TableState& st, float* __restrict__ out12) {
    for (int p = 0; p < 4; ++p) out12[p] = (float)st.score[p];
    out12[4] = (float)st.round;
    out12[5] = (float)st.honba;
    out12[6] = (float)st.kyotaku;
    out12[7] = (float)st.dealer;
    for (int p = 0; p < 4; ++p) out12[8 + p] = (float)st.init_wind[p];
}

// Inputs of phase2_ab_trainer.phi_after(gp, st) for a state whose single-mode kyoku just ended:
//   game_end = mj_logic._is_game_end(st, wc),  final_score = mj_logic._final_score(st),
//   next_ctx = ctx_of(mj_logic._carry_over(st, wc))  with  wc = mj_logic._will_dealer_continue(st).
HAKU_HD HAKU_INLINE void write_phi_inputs_f32(
    const TableState& st,
    float* __restrict__ next_ctx12,   // nullable
    float* __restrict__ final_score4, // nullable
    uint8_t* __restrict__ game_end1   // nullable
) {
    const bool wc = will_dealer_continue(st);
    if (next_ctx12 != nullptr) {
        const bool has_winner = (st.has_won[0] | st.has_won[1] | st.has_won[2] | st.has_won[3]) != 0;
        const int next_dealer = wc ? (int)st.dealer : (((int)st.dealer + 1) & 3);
        const int8_t next_round = wc ? st.round : (int8_t)(st.round + 1);
        const int32_t next_honba = (!has_winner || wc) ? (st.honba + 1) : 0;
        for (int p = 0; p < 4; ++p) next_ctx12[p] = (float)st.score[p];
        next_ctx12[4] = (float)next_round;
        next_ctx12[5] = (float)next_honba;
        next_ctx12[6] = (float)st.kyotaku;
        next_ctx12[7] = (float)next_dealer;
        for (int p = 0; p < 4; ++p) next_ctx12[8 + p] = (float)st.init_wind[p];
    }
    if (final_score4 != nullptr) {
        int32_t fs[4];
        compute_final_score(st, fs);
        for (int p = 0; p < 4; ++p) final_score4[p] = (float)fs[p];
    }
    if (game_end1 != nullptr) *game_end1 = is_game_end(st, wc) ? 1 : 0;
}

} // namespace haku
