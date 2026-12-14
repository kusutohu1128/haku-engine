#pragma once
// HakuEngine: L2-Resident 18-Bit Packed Shanten, Agari Bitset & Full Tenhou Yaku/Fu/Score Judge
// 100% bit-exact parity with Mahjax 0.3.3 (hand.py, shanten.py, yaku.py).

#include "haku_types.h"

namespace haku {

static constexpr int32_t POW5[9] = {1953125 / 5, 78125, 15625, 3125, 625, 125, 25, 5, 1}; // 5^8 .. 5^0
// Note: 5^8 = 390625
static constexpr int32_t HONOR_OFFSET = 1953125; // 5^9
static constexpr int16_t DP_BIG = 16000;         // Safe from int16 overflow under 4x sum
static constexpr int32_t SHANTEN_INT_BIG = 0x7FFFFFFF;

static constexpr int KOKUSHI_TILES[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
static constexpr uint64_t KOKUSHI_BITMASK =
    (1ULL << 0) | (1ULL << 8) | (1ULL << 9) | (1ULL << 17) | (1ULL << 18) | (1ULL << 26) |
    (1ULL << 27) | (1ULL << 28) | (1ULL << 29) | (1ULL << 30) | (1ULL << 31) | (1ULL << 32) | (1ULL << 33);

// -----------------------------------------------------------------------------
// 1. Packed 18-bit Shanten & Min-Plus Block DP
// -----------------------------------------------------------------------------
struct BlockDP {
    int16_t wo[5]; // without pair, 0..4 sets
    int16_t wi[5]; // with pair, 0..4 sets
};

HAKU_HD HAKU_INLINE int32_t tile_block_weight(int t) {
    if (t < 27) return POW5[t % 9];
    return POW5[2 + (t - 27)];
}

HAKU_HD HAKU_INLINE int tile_block_idx(int t) {
    return (t < 27) ? (t / 9) : 3;
}

HAKU_HD HAKU_INLINE void compute_block_codes(const int8_t hand34[34], int32_t codes[4]) {
    for (int s = 0; s < 3; ++s) {
        int32_t c = 0;
        const int8_t* row = hand34 + s * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) c += (int32_t)row[i] * POW5[i];
        codes[s] = c;
    }
    int32_t hc = HONOR_OFFSET;
    #pragma unroll
    for (int j = 0; j < 7; ++j) hc += (int32_t)hand34[27 + j] * POW5[2 + j];
    codes[3] = hc;
}

HAKU_HD HAKU_INLINE BlockDP load_block_dp(const HakuLUTs& luts, int32_t code) {
    uint32_t p = HAKU_LDG(&luts.shanten_packed[code]);
    BlockDP d;
    d.wo[0] = 0;
    d.wo[1] = (int16_t)(p & 3u);
    d.wo[2] = (int16_t)(d.wo[1] + ((p >> 2) & 3u));
    d.wo[3] = (int16_t)(d.wo[2] + ((p >> 4) & 3u));
    d.wo[4] = (int16_t)(d.wo[3] + ((p >> 6) & 3u));
    d.wi[0] = (int16_t)((p >> 8) & 3u);
    d.wi[1] = (int16_t)(d.wi[0] + ((p >> 10) & 3u));
    d.wi[2] = (int16_t)(d.wi[1] + ((p >> 12) & 3u));
    d.wi[3] = (int16_t)(d.wi[2] + ((p >> 14) & 3u));
    d.wi[4] = (int16_t)(d.wi[3] + ((p >> 16) & 3u));
    return d;
}

HAKU_HD HAKU_INLINE BlockDP min_plus_conv(const BlockDP& x, const BlockDP& y) {
    BlockDP z;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        z.wo[k] = DP_BIG;
        z.wi[k] = DP_BIG;
    }
    #pragma unroll
    for (int k1 = 0; k1 < 5; ++k1) {
        int16_t x0 = x.wo[k1];
        int16_t x1 = x.wi[k1];
        for (int k2 = 0; k2 < 5 - k1; ++k2) {
            int k = k1 + k2;
            int16_t v0 = (int16_t)(x0 + y.wo[k2]);
            if (v0 < z.wo[k]) z.wo[k] = v0;
            int16_t a = (int16_t)(x0 + y.wi[k2]);
            int16_t b = (int16_t)(x1 + y.wo[k2]);
            int16_t v1 = (a < b) ? a : b;
            if (v1 < z.wi[k]) z.wi[k] = v1;
        }
    }
    return z;
}

HAKU_HD HAKU_INLINE int32_t close_pair_dp(const BlockDP& u, const BlockDP& rest, int n_set) {
    int32_t best = DP_BIG;
    for (int k = 0; k <= n_set; ++k) {
        int32_t a = (int32_t)u.wo[k] + (int32_t)rest.wi[n_set - k];
        int32_t b = (int32_t)u.wi[k] + (int32_t)rest.wo[n_set - k];
        int32_t v = (a < b) ? a : b;
        if (v < best) best = v;
    }
    return best;
}

HAKU_HD HAKU_INLINE int32_t seven_pairs_raw(const int8_t hand34[34]) {
    int n_pair = 0, n_kind = 0;
    #pragma unroll
    for (int i = 0; i < 34; ++i) {
        int c = hand34[i];
        n_pair += (c >= 2);
        n_kind += (c > 0);
    }
    int extra = (7 - n_kind > 0) ? (7 - n_kind) : 0;
    return 7 - n_pair + extra;
}

HAKU_HD HAKU_INLINE int32_t thirteen_orphan_raw(const int8_t hand34[34]) {
    int n_pair = 0, n_kind = 0;
    #pragma unroll
    for (int idx = 0; idx < 13; ++idx) {
        int c = hand34[KOKUSHI_TILES[idx]];
        n_pair += (c >= 2);
        n_kind += (c > 0);
    }
    return 14 - n_kind - (n_pair > 0 ? 1 : 0);
}

HAKU_HD HAKU_INLINE int32_t normal_shanten_raw(const HakuLUTs& luts, const int8_t hand34[34]) {
    int n = 0;
    for (int i = 0; i < 34; ++i) n += hand34[i];
    int n_set = n / 3;
    if (n_set > 4) n_set = 4;
    int32_t codes[4];
    compute_block_codes(hand34, codes);
    BlockDP b0 = load_block_dp(luts, codes[0]);
    BlockDP b1 = load_block_dp(luts, codes[1]);
    BlockDP b2 = load_block_dp(luts, codes[2]);
    BlockDP b3 = load_block_dp(luts, codes[3]);
    BlockDP c01 = min_plus_conv(b0, b1);
    BlockDP c23 = min_plus_conv(b2, b3);
    return close_pair_dp(c01, c23, n_set);
}

HAKU_HD HAKU_INLINE int32_t shanten_number(const HakuLUTs& luts, const int8_t hand34[34]) {
    int32_t nr = normal_shanten_raw(luts, hand34);
    int32_t sp = seven_pairs_raw(hand34);
    int32_t to = thirteen_orphan_raw(hand34);
    int32_t m = (nr < sp) ? nr : sp;
    if (to < m) m = to;
    return m - 1;
}

// Compute normal-only cur and after[t] (for held t) using pre-convolved complements (4+held_cnt LUT loads)
HAKU_HD HAKU_INLINE void normal_cur_and_discard_shanten(
    const HakuLUTs& luts,
    const int8_t hand34[34],
    int32_t& out_cur_normal,
    int32_t out_after_normal[34]
) {
    int n = 0;
    for (int i = 0; i < 34; ++i) n += hand34[i];
    int n_set_cur = (n / 3 < 4) ? (n / 3) : 4;
    int n_set_aft = ((n - 1) / 3 < 4) ? ((n - 1) / 3) : 4;
    if (n_set_aft < 0) n_set_aft = 0;

    int32_t codes[4];
    compute_block_codes(hand34, codes);
    BlockDP base[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) base[b] = load_block_dp(luts, codes[b]);

    BlockDP c01 = min_plus_conv(base[0], base[1]);
    BlockDP c23 = min_plus_conv(base[2], base[3]);
    out_cur_normal = close_pair_dp(c01, c23, n_set_cur) - 1;

    // Complements of each single block b in {0, 1, 2, 3}
    BlockDP comp[4];
    comp[0] = min_plus_conv(base[1], c23);
    comp[1] = min_plus_conv(base[0], c23);
    comp[2] = min_plus_conv(c01, base[3]);
    comp[3] = min_plus_conv(c01, base[2]);

    for (int t = 0; t < 34; ++t) {
        if (hand34[t] > 0) {
            int b = tile_block_idx(t);
            BlockDP dt = load_block_dp(luts, codes[b] - tile_block_weight(t));
            out_after_normal[t] = close_pair_dp(dt, comp[b], n_set_aft) - 1;
        } else {
            out_after_normal[t] = SHANTEN_INT_BIG;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Fast Agari / Wait Bitset (`Hand.can_tsumo`, `Hand.can_ron`, `can_win_bits`)
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE bool hand_cache_test(const HakuLUTs& luts, int32_t code) {
    uint32_t word = HAKU_LDG(&luts.hand_cache[(uint32_t)code >> 5]);
    return ((word >> (code & 31)) & 1u) != 0u;
}

HAKU_HD HAKU_INLINE bool can_tsumo_34(const HakuLUTs& luts, const int8_t hand34[34]) {
    // 1. Thirteen Orphans
    int ko_sum = 0;
    bool ko_all = true;
    #pragma unroll
    for (int idx = 0; idx < 13; ++idx) {
        int c = hand34[KOKUSHI_TILES[idx]];
        if (c <= 0) ko_all = false;
        ko_sum += c;
    }
    if (ko_all && ko_sum == 14) return true;

    // 2. Seven Pairs
    int n_pairs = 0;
    for (int i = 0; i < 34; ++i) n_pairs += (hand34[i] == 2);
    if (n_pairs == 7) return true;

    // 3. Normal Mentsu + 1 Head
    int heads = 0;
    for (int j = 0; j < 7; ++j) {
        int c = hand34[27 + j];
        if (c == 1 || c == 4) return false;
        if (c == 2) ++heads;
    }
    for (int s = 0; s < 3; ++s) {
        int32_t code = 0;
        int ssum = 0;
        const int8_t* row = hand34 + s * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = row[i];
            code += c * POW5[i];
            ssum += c;
        }
        if ((ssum % 3) == 2) ++heads;
        if (!hand_cache_test(luts, code)) return false;
    }
    return heads == 1;
}

// Compute all 34 `Hand.can_ron(hand34, u)` bits incrementally in ~30 L2 bit lookups!
HAKU_HD HAKU_INLINE uint64_t compute_can_win_bits(const HakuLUTs& luts, const int8_t hand34[34]) {
    // Base stats on the 3k+1 hand
    int ko_missing = 0, ko_missing_tile = -1, ko_sum = 0;
    #pragma unroll
    for (int idx = 0; idx < 13; ++idx) {
        int t = KOKUSHI_TILES[idx];
        int c = hand34[t];
        ko_sum += c;
        if (c == 0) { ++ko_missing; ko_missing_tile = t; }
    }

    int base_pairs = 0;
    for (int i = 0; i < 34; ++i) base_pairs += (hand34[i] == 2);

    int32_t suit_code[3];
    int suit_sum[3];
    bool suit_ok[3];
    int suit_head[3];
    for (int s = 0; s < 3; ++s) {
        int32_t c = 0;
        int ss = 0;
        for (int i = 0; i < 9; ++i) {
            c += (int32_t)hand34[s * 9 + i] * POW5[i];
            ss += hand34[s * 9 + i];
        }
        suit_code[s] = c;
        suit_sum[s] = ss;
        suit_ok[s] = hand_cache_test(luts, c);
        suit_head[s] = ((ss % 3) == 2) ? 1 : 0;
    }

    int honor_bad = 0;
    int honor_heads = 0;
    for (int j = 0; j < 7; ++j) {
        int c = hand34[27 + j];
        if (c == 1 || c == 4) ++honor_bad;
        if (c == 2) ++honor_heads;
    }

    int total_suit_heads = suit_head[0] + suit_head[1] + suit_head[2];
    bool all_suits_ok = suit_ok[0] && suit_ok[1] && suit_ok[2];

    uint64_t mask = 0ULL;
    for (int u = 0; u < 34; ++u) {
        int cu = hand34[u];
        if (cu >= 4) continue; // Cannot wait on 5th tile

        bool win = false;
        // Check Kokushi
        if (((KOKUSHI_BITMASK >> u) & 1ULL) != 0ULL && ko_sum == 13) {
            if (ko_missing == 0 || (ko_missing == 1 && ko_missing_tile == u)) win = true;
        }
        // Check Chiitoitsu (adding u makes pairs == 7)
        if (!win) {
            int np = base_pairs + (cu == 1 ? 1 : 0) - (cu == 2 ? 1 : 0);
            if (np == 7) win = true;
        }
        // Check Normal Mentsu
        if (!win) {
            if (u < 27) {
                if (honor_bad == 0) {
                    int s = u / 9;
                    bool other_ok = (s == 0 ? (suit_ok[1] && suit_ok[2])
                                   : (s == 1 ? (suit_ok[0] && suit_ok[2])
                                             : (suit_ok[0] && suit_ok[1])));
                    if (other_ok) {
                        int new_heads = total_suit_heads - suit_head[s] + (((suit_sum[s] + 1) % 3 == 2) ? 1 : 0) + honor_heads;
                        if (new_heads == 1 && hand_cache_test(luts, suit_code[s] + POW5[u % 9])) {
                            win = true;
                        }
                    }
                }
            } else {
                // Honor u in 27..33
                if (all_suits_ok) {
                    int new_cu = cu + 1;
                    int new_bad = honor_bad - ((cu == 1 || cu == 4) ? 1 : 0) + ((new_cu == 1 || new_cu == 4) ? 1 : 0);
                    if (new_bad == 0) {
                        int new_hh = honor_heads - (cu == 2 ? 1 : 0) + (new_cu == 2 ? 1 : 0);
                        if (total_suit_heads + new_hh == 1) win = true;
                    }
                }
            }
        }
        if (win) mask |= (1ULL << u);
    }
    return mask;
}

HAKU_HD HAKU_INLINE bool is_tenpai_34(const HakuLUTs& luts, const int8_t hand34[34]) {
    return compute_can_win_bits(luts, hand34) != 0ULL;
}

HAKU_HD HAKU_INLINE bool can_riichi_34(const HakuLUTs& luts, const int8_t hand34[34]) {
    int8_t tmp[34];
    #pragma unroll
    for (int i = 0; i < 34; ++i) tmp[i] = hand34[i];
    for (int i = 0; i < 34; ++i) {
        if (tmp[i] > 0) {
            --tmp[i];
            bool tp = is_tenpai_34(luts, tmp);
            ++tmp[i];
            if (tp) return true;
        }
    }
    return false;
}

HAKU_HD HAKU_INLINE bool can_kyuushu_34(const int8_t hand34[34]) {
    int cnt = 0;
    #pragma unroll
    for (int idx = 0; idx < 13; ++idx) {
        if (hand34[KOKUSHI_TILES[idx]] > 0) ++cnt;
    }
    return cnt >= 9;
}

// -----------------------------------------------------------------------------
// 3. Full Tenhou Yaku / Fu / Score Judge (Bit-Exact Replica of Mahjax Yaku)
// -----------------------------------------------------------------------------
namespace YakuId {
    static constexpr int FullyConcealedHand = 0;
    static constexpr int Riichi = 1;
    static constexpr int Ippatsu = 2;
    static constexpr int RobbingKan = 3;
    static constexpr int DrawAfterKan = 4;
    static constexpr int BottomOfTheSea = 5;
    static constexpr int BottomOfTheRiver = 6;
    static constexpr int Pinfu = 7;
    static constexpr int AllSimples = 8;
    static constexpr int PureDoubleChis = 9;
    static constexpr int SeatWindEast = 10;
    static constexpr int PrevalentWindEast = 14;
    static constexpr int WhiteDragon = 18;
    static constexpr int GreenDragon = 19;
    static constexpr int RedDragon = 20;
    static constexpr int DoubleRiichi = 21;
    static constexpr int SevenPairs = 22;
    static constexpr int OutsideHand = 23;
    static constexpr int PureStraight = 24;
    static constexpr int MixedTripleChis = 25;
    static constexpr int TriplePons = 26;
    static constexpr int ThreeKans = 27;
    static constexpr int AllPons = 28;
    static constexpr int ThreeConcealedPons = 29;
    static constexpr int LittleThreeDragons = 30;
    static constexpr int AllTerminalsAndHonors = 31;
    static constexpr int TwicePureDoubleChis = 32;
    static constexpr int TerminalsInAllSets = 33;
    static constexpr int HalfFlush = 34;
    static constexpr int FullFlush = 35;
    static constexpr int BigThreeDragons = 39;
    static constexpr int FourConcealedPons = 40;
    static constexpr int CompletedFourConcealedPons = 41;
    static constexpr int AllHonors = 42;
    static constexpr int AllGreen = 43;
    static constexpr int AllTerminals = 44;
    static constexpr int NineGates = 45;
    static constexpr int PureNineGates = 46;
    static constexpr int ThirteenOrphans = 47;
    static constexpr int CompletedThirteenOrphans = 48;
    static constexpr int BigFourWinds = 49;
    static constexpr int LittleFourWinds = 50;
    static constexpr int FourKans = 51;
    static constexpr int NUM_YAKU = 52;
} // namespace YakuId

HAKU_HD HAKU_INLINE int yaku_fan_value(int yaku_id, bool closed) {
    using namespace YakuId;
    switch (yaku_id) {
        case FullyConcealedHand: return closed ? 1 : 0;
        case Riichi: return closed ? 1 : 0;
        case Pinfu: return closed ? 1 : 0;
        case AllSimples: return 1;
        case PureDoubleChis: return closed ? 1 : 0;
        case SeatWindEast: case SeatWindEast + 1: case SeatWindEast + 2: case SeatWindEast + 3: return 1;
        case PrevalentWindEast: case PrevalentWindEast + 1: case PrevalentWindEast + 2: case PrevalentWindEast + 3: return 1;
        case WhiteDragon: case GreenDragon: case RedDragon: return 1;
        case SevenPairs: return 2;
        case OutsideHand: return closed ? 2 : 1;
        case PureStraight: return closed ? 2 : 1;
        case MixedTripleChis: return closed ? 2 : 1;
        case TriplePons: return 2;
        case ThreeKans: return 2;
        case AllPons: return 2;
        case ThreeConcealedPons: return 2;
        case LittleThreeDragons: return 2;
        case AllTerminalsAndHonors: return 2;
        case TwicePureDoubleChis: return closed ? 3 : 0;
        case TerminalsInAllSets: return closed ? 3 : 2;
        case HalfFlush: return closed ? 3 : 2;
        case FullFlush: return closed ? 6 : 5;
        default: return 0;
    }
}

HAKU_HD HAKU_INLINE int32_t yaku_basic_score(int32_t fan, int32_t fu) {
    if (fu == 0) return 8000 * fan;
    static constexpr int32_t SCORES[12] = {2000, 2000, 3000, 3000, 4000, 4000, 4000, 6000, 6000, 8000, 8000, 8000};
    int32_t f_cap = (fan < 5) ? fan : 5;
    int32_t raw = fu << (f_cap + 2);
    if (raw < 2000) return raw;
    int idx = fan - 4;
    if (idx < 0) idx = 0;
    if (idx > 11) idx = 11;
    return SCORES[idx];
}

HAKU_HD HAKU_INLINE bool is_pure_straight(int32_t chow) {
    return ((chow & 0b1001001) == 0b1001001) ||
           (((chow >> 9) & 0b1001001) == 0b1001001) ||
           (((chow >> 18) & 0b1001001) == 0b1001001);
}

HAKU_HD HAKU_INLINE bool is_triple_chow(int32_t chow) {
    constexpr int32_t pat = (1 << 0) | (1 << 9) | (1 << 18);
    for (int s = 0; s < 8; ++s) {
        if (((chow >> s) & pat) == pat) return true;
    }
    return false;
}

HAKU_HD HAKU_INLINE bool is_triple_pung(int32_t pung) {
    constexpr int32_t pat = (1 << 0) | (1 << 9) | (1 << 18);
    for (int s = 0; s < 9; ++s) {
        if (((pung >> s) & pat) == pat) return true;
    }
    return false;
}

struct YakuResult {
    bool has_yaku;
    int32_t fan;
    int32_t fu;
};

HAKU_HD inline YakuResult judge_hand_yaku(
    const HakuLUTs& luts,
    const int8_t hand_with_red_in[37],
    const uint16_t melds[4],
    int n_meld,
    int last_tile,
    bool riichi,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const int8_t dora_counts[34],
    const int8_t ura_dora_counts[34],
    bool use_red_fives
) {
    int8_t h37[37];
    #pragma unroll
    for (int i = 0; i < 37; ++i) h37[i] = hand_with_red_in[i];
    if (last_tile >= 0 && last_tile < 37) h37[last_tile] += 1;

    int32_t red_fan = 0;
    if (use_red_fives) {
        red_fan = (int32_t)h37[34] + (int32_t)h37[35] + (int32_t)h37[36];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (MeldOp::contains_red(melds[m])) red_fan += 1;
        }
    }

    int8_t h34[34];
    #pragma unroll
    for (int i = 0; i < 34; ++i) h34[i] = h37[i];
    h34[4] += h37[34];
    h34[13] += h37[35];
    h34[22] += h37[36];

    int last_tt = to_tile_type(last_tile);
    int seat_tt = 27 + seat_wind;
    int prev_tt = 27 + prevalent_wind;

    bool is_concealed = true;
    bool melds_have_outside = true;
    int32_t meld_chow_bits = 0;
    int32_t meld_pung_bits = 0;
    int n_kan = 0;
    int n_closed_kan = 0;
    int32_t meld_fu_sum = 0;

    int8_t flatten[34];
    #pragma unroll
    for (int i = 0; i < 34; ++i) flatten[i] = h34[i];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint16_t mc = melds[m];
        if (mc == EMPTY_MELD) continue;
        if (!MeldOp::is_closed_kan(mc)) is_concealed = false;
        if (!MeldOp::has_outside(mc)) melds_have_outside = false;
        int act = MeldOp::action(mc);
        int tgt = MeldOp::target(mc);
        if (MeldOp::is_chi(mc)) {
            int pos = tgt - Action::chi_index(act);
            meld_chow_bits |= (1 << pos);
            int start = pos;
            if (start < 0) start = 0;
            if (start > 31) start = 31;
            flatten[start] += 1;
            flatten[start + 1] += 1;
            flatten[start + 2] += 1;
        } else {
            bool ik = MeldOp::is_kan(mc);
            bool ip = MeldOp::is_pon(mc);
            if ((ip || ik) && tgt < 27) meld_pung_bits |= (1 << tgt);
            if (ip) flatten[tgt] += 3;
            if (ik) {
                flatten[tgt] += 4;
                ++n_kan;
                if (MeldOp::is_closed_kan(mc)) ++n_closed_kan;
            }
        }
        meld_fu_sum += MeldOp::fu(mc);
    }

    bool pinfu_init = is_concealed && (n_meld == 0) && (last_tt >= 0 && last_tt < 27) &&
                      (h34[27] < 3 && h34[28] < 3 && h34[29] < 3 && h34[30] < 3) &&
                      (h34[seat_tt] == 0) && (h34[prev_tt] == 0) &&
                      (h34[31] == 0 && h34[32] == 0 && h34[33] == 0);

    int n_conc_pung_init = n_closed_kan;
    for (int t = 27; t < 34; ++t) if (h34[t] >= 3) ++n_conc_pung_init;
    if (is_ron && last_tt >= 27 && last_tt < 34 && h34[last_tt] >= 3) --n_conc_pung_init;

    bool seat_pair = (h34[seat_tt] == 2);
    bool prev_pair = (h34[prev_tt] == 2);
    bool renfu_pair = (seat_tt == prev_tt) && seat_pair;
    int32_t wind_pair_fu = renfu_pair ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    int32_t dragon_pair_fu = (h34[31] == 2 || h34[32] == 2 || h34[33] == 2) ? 2 : 0;
    int32_t honor_pung_fu = 0;
    for (int t = 27; t < 34; ++t) {
        if (h34[t] == 3) {
            int pen = (is_ron && last_tt == t) ? 1 : 0;
            honor_pung_fu += 4 * (2 - pen);
        }
    }
    int32_t honor_tanki_fu = (last_tt >= 27 && last_tt < 34 && h34[last_tt] == 2) ? 1 : 0;
    int32_t fu_init = (is_ron ? 0 : 2) + meld_fu_sum + wind_pair_fu + dragon_pair_fu + honor_pung_fu + honor_tanki_fu;

    int32_t codes[3];
    for (int s = 0; s < 3; ++s) {
        int32_t c = 0;
        for (int i = 0; i < 9; ++i) c += (int32_t)h34[s * 9 + i] * POW5[i];
        codes[s] = c;
    }

    bool is_pinfu[3] = {pinfu_init, pinfu_init, pinfu_init};
    bool has_outside[3] = {melds_have_outside, melds_have_outside, melds_have_outside};
    int32_t n_double_chow[3] = {0, 0, 0};
    int32_t all_chow[3] = {meld_chow_bits, meld_chow_bits, meld_chow_bits};
    int32_t all_pung[3] = {meld_pung_bits, meld_pung_bits, meld_pung_bits};
    int32_t n_conc_pung[3] = {n_conc_pung_init, n_conc_pung_init, n_conc_pung_init};
    bool nine_gates[3] = {false, false, false};
    int32_t fu[3] = {fu_init, fu_init, fu_init};

    int last_suit = (last_tt >= 0) ? (last_tt / 9) : -1;
    int last_pos = (last_tt >= 0) ? (last_tt % 9) : 0;

    for (int s = 0; s < 3; ++s) {
        bool in_range = (s == last_suit);
        for (int pat = 0; pat < 3; ++pat) {
            uint32_t entry = HAKU_LDG(&luts.yaku_cache[codes[s] * 3 + pat]);
            uint32_t head = entry & 0xFu;
            uint32_t chow = (entry >> 4) & 0x7Fu;
            uint32_t pung = (entry >> 11) & 0x1FFu;
            int32_t np = (int32_t)((entry >> 20) & 0x7u);
            int32_t ndc = (int32_t)((entry >> 23) & 0x3u);
            uint32_t out_b = (entry >> 25) & 1u;
            uint32_t ng_b = (entry >> 26);

            uint32_t open_end = ((chow ^ (chow & 1u)) << 2) | (chow ^ (chow & 0b1000000u));
            is_pinfu[pat] = is_pinfu[pat] && ((!in_range || (((open_end >> last_pos) & 1u) == 1u)) && (pung == 0u));
            has_outside[pat] = has_outside[pat] && (out_b == 1u);
            n_double_chow[pat] += ndc;
            all_chow[pat] |= ((int32_t)chow << (9 * s));
            all_pung[pat] |= ((int32_t)pung << (9 * s));
            uint32_t chow_range = chow | (chow << 1) | (chow << 2);
            int32_t loss = (is_ron && in_range && (((chow_range >> last_pos) & 1u) == 0u) && (((pung >> last_pos) & 1u) == 1u)) ? 1 : 0;
            n_conc_pung[pat] += np - loss;
            nine_gates[pat] = nine_gates[pat] || (ng_b == 1u);
            uint32_t outside_pung = pung & 0b100000001u;
            int32_t n_outside_pung = (int32_t)((outside_pung & 1u) + ((outside_pung >> 8) & 1u));
            uint32_t strong_mask = (1u << head) | ((chow & 1u) << 2) | (chow & 0b1000000u) | (chow << 1);
            int32_t strong = (in_range && (((strong_mask >> last_pos) & 1u) == 1u)) ? 1 : 0;
            int32_t outside_loss = (loss && (((outside_pung >> last_pos) & 1u) == 1u)) ? 1 : 0;
            fu[pat] += 4 * np + 4 * n_outside_pung - 2 * loss - 2 * outside_loss + 2 * strong;
        }
    }

    for (int pat = 0; pat < 3; ++pat) {
        if (is_pinfu[pat]) fu[pat] = 0;
        fu[pat] += 20 + ((is_concealed && is_ron) ? 10 : 0);
        if (!is_concealed && fu[pat] == 20) fu[pat] += 10;
    }

    int four_winds = (flatten[27] >= 3) + (flatten[28] >= 3) + (flatten[29] >= 3) + (flatten[30] >= 3);
    int three_dragons = (flatten[31] >= 3) + (flatten[32] >= 3) + (flatten[33] >= 3);
    bool has_tanyao = false;
    for (int s = 0; s < 3; ++s) {
        for (int n = 1; n <= 7; ++n) if (flatten[s * 9 + n] > 0) has_tanyao = true;
    }
    bool has_honor = false;
    for (int t = 27; t < 34; ++t) if (flatten[t] > 0) has_honor = true;

    int suits_present = 0;
    for (int s = 0; s < 3; ++s) {
        bool any_s = false;
        for (int n = 0; n < 9; ++n) if (flatten[s * 9 + n] > 0) any_s = true;
        if (any_s) ++suits_present;
    }
    bool is_flush = (suits_present == 1);

    uint64_t pat_yaku[3] = {0ULL, 0ULL, 0ULL};
    int32_t best_score_key = -1;
    int best_pat = 0;
    for (int pat = 0; pat < 3; ++pat) {
        uint64_t ym = 0ULL;
        if (is_pinfu[pat]) ym |= (1ULL << YakuId::Pinfu);
        if (is_concealed && n_double_chow[pat] == 1) ym |= (1ULL << YakuId::PureDoubleChis);
        if (n_double_chow[pat] == 2) ym |= (1ULL << YakuId::TwicePureDoubleChis);
        if (has_outside[pat] && has_honor && has_tanyao) ym |= (1ULL << YakuId::OutsideHand);
        if (has_outside[pat] && !has_honor) ym |= (1ULL << YakuId::TerminalsInAllSets);
        if (is_pure_straight(all_chow[pat])) ym |= (1ULL << YakuId::PureStraight);
        if (is_triple_chow(all_chow[pat])) ym |= (1ULL << YakuId::MixedTripleChis);
        if (is_triple_pung(all_pung[pat])) ym |= (1ULL << YakuId::TriplePons);
        if (all_chow[pat] == 0) ym |= (1ULL << YakuId::AllPons);
        if (n_conc_pung[pat] == 3) ym |= (1ULL << YakuId::ThreeConcealedPons);
        if (n_kan == 3) ym |= (1ULL << YakuId::ThreeKans);
        pat_yaku[pat] = ym;

        int32_t pfan = 0;
        uint64_t tmp = ym;
        while (tmp) {
#ifdef __CUDA_ARCH__
            int b = __ffsll((long long)tmp) - 1;
#else
            int b = __builtin_ctzll(tmp);
#endif
            pfan += yaku_fan_value(b, is_concealed);
            tmp &= (tmp - 1ULL);
        }
        int32_t key = pfan * 200 + fu[pat];
        if (key > best_score_key) {
            best_score_key = key;
            best_pat = pat;
        }
    }

    uint64_t yaku_best = pat_yaku[best_pat];
    int32_t fu_best = ((fu[best_pat] + 9) / 10) * 10;

    int n_exact_pairs = 0;
    for (int i = 0; i < 34; ++i) if (h34[i] == 2) ++n_exact_pairs;
    bool is_mentsu_hand = ((yaku_best >> YakuId::TwicePureDoubleChis) & 1ULL) != 0ULL || (n_exact_pairs < 7);
    if (!is_mentsu_hand) {
        yaku_best = (1ULL << YakuId::SevenPairs);
        fu_best = 25;
    }

    bool has_outside_in_flatten = (flatten[0] > 0 || flatten[8] > 0 || flatten[9] > 0 ||
                                   flatten[17] > 0 || flatten[18] > 0 || flatten[26] > 0);
    // Clear & set YAKU_BEST_UPDATE_INDICES + winds exactly like yaku.py lines 549-551
    constexpr uint64_t CLEAR_MASK =
        (1ULL << YakuId::AllSimples) | (1ULL << YakuId::HalfFlush) | (1ULL << YakuId::FullFlush) |
        (1ULL << YakuId::AllTerminalsAndHonors) | (1ULL << YakuId::WhiteDragon) |
        (1ULL << YakuId::GreenDragon) | (1ULL << YakuId::RedDragon) | (1ULL << YakuId::LittleThreeDragons) |
        (1ULL << YakuId::FullyConcealedHand) | (1ULL << YakuId::Riichi);
    yaku_best &= ~CLEAR_MASK;
    if (!(has_honor || has_outside_in_flatten)) yaku_best |= (1ULL << YakuId::AllSimples);
    if (is_flush && has_honor) yaku_best |= (1ULL << YakuId::HalfFlush);
    if (is_flush && !has_honor) yaku_best |= (1ULL << YakuId::FullFlush);
    if (!has_tanyao) yaku_best |= (1ULL << YakuId::AllTerminalsAndHonors);
    if (flatten[31] >= 3) yaku_best |= (1ULL << YakuId::WhiteDragon);
    if (flatten[32] >= 3) yaku_best |= (1ULL << YakuId::GreenDragon);
    if (flatten[33] >= 3) yaku_best |= (1ULL << YakuId::RedDragon);
    if (flatten[31] >= 2 && flatten[32] >= 2 && flatten[33] >= 2 && three_dragons >= 2)
        yaku_best |= (1ULL << YakuId::LittleThreeDragons);
    if (is_concealed && !is_ron) yaku_best |= (1ULL << YakuId::FullyConcealedHand);
    if (riichi) yaku_best |= (1ULL << YakuId::Riichi);

    if (flatten[prev_tt] >= 3) yaku_best |= (1ULL << (YakuId::PrevalentWindEast + prevalent_wind));
    else yaku_best &= ~(1ULL << (YakuId::PrevalentWindEast + prevalent_wind));
    if (flatten[seat_tt] >= 3) yaku_best |= (1ULL << (YakuId::SeatWindEast + seat_wind));
    else yaku_best &= ~(1ULL << (YakuId::SeatWindEast + seat_wind));

    // Yakuman checks (each yakuman counts 1 in Mahjax _Internal.YAKUMAN)
    int win_tile_count = (last_tt >= 0 && last_tt < 34) ? h34[last_tt] : 0;
    bool any_conc4 = (n_conc_pung[0] == 4) || (n_conc_pung[1] == 4) || (n_conc_pung[2] == 4);
    bool four_conc_tsumo = any_conc4 && (win_tile_count >= 3) && !is_ron;
    bool four_conc_single = any_conc4 && (win_tile_count == 2);

    bool kokushi = !has_tanyao;
    for (int idx = 0; idx < 13; ++idx) if (h34[KOKUSHI_TILES[idx]] <= 0) kokushi = false;
    bool kokushi_13 = kokushi && (win_tile_count == 2);

    bool any_ng = nine_gates[0] || nine_gates[1] || nine_gates[2];
    int ng_target_cnt = ((last_tt % 9 == 0) || (last_tt % 9 == 8)) ? 4 : 2;
    bool ng_9 = any_ng && (win_tile_count == ng_target_cnt);

    int flatten_sum = 0;
    for (int i = 0; i < 34; ++i) flatten_sum += flatten[i];
    int green_sum = flatten[19] + flatten[20] + flatten[21] + flatten[23] + flatten[25] + flatten[32];
    bool all_suited_zero = true;
    for (int i = 0; i < 27; ++i) if (flatten[i] != 0) all_suited_zero = false;

    int32_t yakuman_num = 0;
    if (three_dragons == 3) ++yakuman_num;
    if (four_winds == 4) ++yakuman_num;
    if (flatten[27] >= 2 && flatten[28] >= 2 && flatten[29] >= 2 && flatten[30] >= 2 && four_winds == 3) ++yakuman_num;
    if (any_ng && !ng_9) ++yakuman_num;
    if (ng_9) ++yakuman_num;
    if (kokushi && !kokushi_13) ++yakuman_num;
    if (kokushi_13) ++yakuman_num;
    if (!has_tanyao && !has_honor) ++yakuman_num; // Chinroutou
    if (all_suited_zero) ++yakuman_num;           // Tsuuiisou
    if (green_sum == flatten_sum) ++yakuman_num;  // Ryuuiisou
    if (four_conc_tsumo) ++yakuman_num;
    if (four_conc_single) ++yakuman_num;
    if (n_kan == 4) ++yakuman_num;

    if (yakuman_num > 0) {
        return {true, yakuman_num, 0};
    }

    int32_t fan_val = red_fan;
    uint64_t tmp = yaku_best;
    while (tmp) {
#ifdef __CUDA_ARCH__
        int b = __ffsll((long long)tmp) - 1;
#else
        int b = __builtin_ctzll(tmp);
#endif
        fan_val += yaku_fan_value(b, is_concealed);
        tmp &= (tmp - 1ULL);
    }
    for (int t = 0; t < 34; ++t) {
        int32_t dc = (int32_t)dora_counts[t] + (riichi ? (int32_t)ura_dora_counts[t] : 0);
        fan_val += (int32_t)flatten[t] * dc;
    }
    return {yaku_best != 0ULL, fan_val, fu_best};
}

} // namespace haku
