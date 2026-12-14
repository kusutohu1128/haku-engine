#pragma once
// HakuEngine: Unified CPU / CUDA C++17 Bitboard Types & Constants
// Bit-exact compatibility with Mahjax 0.3.3 (red_4p) + extensible RuleConfig for libriichi.

#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#define HAKU_HD __host__ __device__
#define HAKU_D __device__
#define HAKU_INLINE __forceinline__
#define HAKU_LDG(ptr) __ldg(ptr)
#else
#define HAKU_HD
#define HAKU_D
#define HAKU_INLINE inline
#define HAKU_LDG(ptr) (*(ptr))
#endif

namespace haku {

// -----------------------------------------------------------------------------
// Fundamental Constants
// -----------------------------------------------------------------------------
static constexpr int NUM_PLAYERS = 4;
static constexpr int NUM_TILE_TYPES = 34;
static constexpr int NUM_TILE_TYPES_WITH_RED = 37;
static constexpr int NUM_PHYSICAL_TILES = 136;
static constexpr int INITIAL_HAND_TILES = 13;
static constexpr int MAX_MELDS_PER_PLAYER = 4;
static constexpr int MAX_KANS_PER_ROUND = 4;
static constexpr int MAX_DISCARDS_PER_PLAYER = 24;
static constexpr int MAX_DORA_INDICATORS = 5;
static constexpr int DEAD_WALL_TILES = 14;
static constexpr int FIRST_DRAW_IDX = NUM_PHYSICAL_TILES - 1 - INITIAL_HAND_TILES * NUM_PLAYERS; // 83
static constexpr int RINSHAN_IX = 10;
static constexpr int FIRST_DORA_INDICATOR_IX = 9;
static constexpr int ACTION_HISTORY_CAP = 200;

static constexpr int STARTING_SCORE = 250;       // 25,000 / 100
static constexpr int TARGET_SCORE = 300;         // 30,000 / 100
static constexpr int RIICHI_BET_SCORE = 10;      // 1,000 / 100
static constexpr int HONBA_SCORE = 3;            // 300 / 100
static constexpr int HONBA_PER_PAYER = 1;        // 100 / 100
static constexpr int NOTEN_PENALTY_SCORE = 30;   // 3,000 / 100
static constexpr int MIN_LIVE_DRAWS_FOR_RIICHI = 4;
static constexpr int SUDDEN_DEATH_ROUNDS = 4;

static constexpr uint16_t EMPTY_MELD = 0xFFFFu;
static constexpr uint16_t EMPTY_RIVER = 0xFFFFu;

// Observation v7 dimensions
static constexpr int OBS_V7_TILE_CH = 63;
static constexpr int OBS_V7_GLOB_DIM = 76;
static constexpr int RIVER_TOKENS = 96;
static constexpr int RIVER_TOK_DIM = 31;
static constexpr int PRIV_DIM = 244;

// Action IDs (0..86)
namespace Action {
    // 0..36: Discard tile (0..33 normal, 34..36 red 5m/5p/5s)
    // 37..70: Self Kan (closed / added) for tile_type = action - 37
    static constexpr int SELF_KAN_START = 37;
    static constexpr int SELF_KAN_END = 71; // exclusive
    static constexpr int TSUMOGIRI = 71;
    static constexpr int RIICHI = 72;
    static constexpr int TSUMO = 73;
    static constexpr int RON = 74;
    static constexpr int PON = 75;
    static constexpr int PON_RED = 76;
    static constexpr int OPEN_KAN = 77;
    static constexpr int CHI_L = 78;
    static constexpr int CHI_L_RED = 79;
    static constexpr int CHI_M = 80;
    static constexpr int CHI_M_RED = 81;
    static constexpr int CHI_R = 82;
    static constexpr int CHI_R_RED = 83;
    static constexpr int PASS = 84;
    static constexpr int KYUUSHU = 85;
    static constexpr int DUMMY = 86;
    static constexpr int NUM_ACTION = 87;

    HAKU_HD HAKU_INLINE bool is_selfkan(int a) { return a >= 37 && a < 71; }
    HAKU_HD HAKU_INLINE bool is_chi(int a) { return a >= CHI_L && a <= CHI_R_RED; }
    HAKU_HD HAKU_INLINE bool is_red_chi(int a) {
        return a == CHI_L_RED || a == CHI_M_RED || a == CHI_R_RED;
    }
    HAKU_HD HAKU_INLINE int chi_index(int a) {
        if (a == CHI_L || a == CHI_L_RED) return 0;
        if (a == CHI_M || a == CHI_M_RED) return 1;
        if (a == CHI_R || a == CHI_R_RED) return 2;
        return -1;
    }
} // namespace Action

// Cached has_yaku / fan / fu columns
static constexpr int COL_CURRENT_TILE = 0;
static constexpr int COL_NEXT_DRAW = 1;

// Public event kinds for river tokens
static constexpr int EV_DISCARD = 0;
static constexpr int EV_RIICHI = 1;
static constexpr int EV_CALL = 2;

// -----------------------------------------------------------------------------
// 87-Bit Legal Action Bitboard
// -----------------------------------------------------------------------------
struct Mask87 {
    uint64_t lo; // actions 0..63
    uint32_t hi; // actions 64..86 (23 bits: 0x007FFFFFu)

    static constexpr uint32_t HI_ALL = (1u << (Action::NUM_ACTION - 64)) - 1u; // 0x007FFFFFu

    HAKU_HD HAKU_INLINE void clear() { lo = 0ULL; hi = 0u; }
    HAKU_HD HAKU_INLINE void set_all() { lo = ~0ULL; hi = HI_ALL; }

    HAKU_HD HAKU_INLINE bool get(int a) const {
        if ((unsigned)a >= (unsigned)Action::NUM_ACTION) return false;
        return (a < 64) ? (((lo >> a) & 1ULL) != 0ULL) : (((hi >> (a - 64)) & 1u) != 0u);
    }

    HAKU_HD HAKU_INLINE void set(int a, bool v) {
        if (a < 64) {
            uint64_t bit = 1ULL << a;
            lo = v ? (lo | bit) : (lo & ~bit);
        } else {
            uint32_t bit = 1u << (a - 64);
            hi = v ? (hi | bit) : (hi & ~bit);
        }
    }

    HAKU_HD HAKU_INLINE bool any() const { return (lo != 0ULL) || (hi != 0u); }

    HAKU_HD HAKU_INLINE int popcount() const {
#ifdef __CUDA_ARCH__
        return __popcll(lo) + __popc(hi);
#else
        return __builtin_popcountll(lo) + __builtin_popcount(hi);
#endif
    }

    HAKU_HD HAKU_INLINE int first_action() const {
        if (lo != 0ULL) {
#ifdef __CUDA_ARCH__
            return __ffsll((long long)lo) - 1;
#else
            return __builtin_ctzll(lo);
#endif
        }
        if (hi != 0u) {
#ifdef __CUDA_ARCH__
            return 64 + (__ffs((int)hi) - 1);
#else
            return 64 + __builtin_ctz(hi);
#endif
        }
        return -1;
    }

    HAKU_HD HAKU_INLINE Mask87 operator|(const Mask87& o) const { return {lo | o.lo, hi | o.hi}; }
    HAKU_HD HAKU_INLINE Mask87 operator&(const Mask87& o) const { return {lo & o.lo, hi & o.hi}; }
    HAKU_HD HAKU_INLINE Mask87 operator~() const { return {~lo, (~hi) & HI_ALL}; }
};

// -----------------------------------------------------------------------------
// Tile / Meld / River Bitwise Helpers (100% Mahjax-compatible encodings)
// -----------------------------------------------------------------------------
HAKU_HD HAKU_INLINE bool is_tile_red(int tile) { return tile >= NUM_TILE_TYPES; }

HAKU_HD HAKU_INLINE int to_tile_type(int tile) {
    if (tile >= NUM_TILE_TYPES) return (tile - NUM_TILE_TYPES) * 9 + 4;
    return tile;
}

HAKU_HD HAKU_INLINE int to_red_tile(int tile_type) {
    if (tile_type == 4) return 34;
    if (tile_type == 13) return 35;
    if (tile_type == 22) return 36;
    return tile_type;
}

HAKU_HD HAKU_INLINE bool is_tile_type_five(int tt) {
    return tt == 4 || tt == 13 || tt == 22;
}

HAKU_HD HAKU_INLINE bool is_yaochu(int tile) {
    int tt = to_tile_type(tile);
    if (tt >= 27) return true;
    int num = tt % 9;
    return num == 0 || num == 8;
}

HAKU_HD HAKU_INLINE int from_physical_id_to_tile(int tile_id, bool use_red_fives) {
    int tt = tile_id >> 2;
    if (use_red_fives) {
        if (tile_id == 16) return 34;
        if (tile_id == 52) return 35;
        if (tile_id == 88) return 36;
    }
    return tt;
}

HAKU_HD HAKU_INLINE int dora_indicator_to_dora(int ind) {
    if (ind < 0) return -1;
    int t = to_tile_type(ind);
    if (t < 0 || t >= NUM_TILE_TYPES) return -1;
    if (t < 27) return (t / 9) * 9 + ((t % 9 + 1) % 9);
    if (t < 31) return 27 + ((t - 27 + 1) % 4);
    return 31 + ((t - 31 + 1) % 3);
}

namespace MeldOp {
    HAKU_HD HAKU_INLINE uint16_t init(int action, int target, int src) {
        uint16_t red = is_tile_red(target) ? 1u : 0u;
        uint16_t tt = (uint16_t)to_tile_type(target);
        return (uint16_t)((red << 15) | (((uint16_t)src & 3u) << 13) | ((tt & 63u) << 7) | ((uint16_t)action & 127u));
    }
    HAKU_HD HAKU_INLINE bool is_empty(uint16_t m) { return m == EMPTY_MELD; }
    HAKU_HD HAKU_INLINE bool is_target_red(uint16_t m) { return (m != EMPTY_MELD) && (((m >> 15) & 1u) != 0u); }
    HAKU_HD HAKU_INLINE int src(uint16_t m) { return (m == EMPTY_MELD) ? -1 : (int)((m >> 13) & 3u); }
    HAKU_HD HAKU_INLINE int target(uint16_t m) { return (m == EMPTY_MELD) ? -1 : (int)((m >> 7) & 63u); }
    HAKU_HD HAKU_INLINE int action(uint16_t m) { return (m == EMPTY_MELD) ? -1 : (int)(m & 127u); }

    HAKU_HD HAKU_INLINE bool is_chi(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        int a = action(m);
        return a >= Action::CHI_L && a <= Action::CHI_R_RED;
    }
    HAKU_HD HAKU_INLINE bool is_pon(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        int a = action(m);
        return a == Action::PON || a == Action::PON_RED;
    }
    HAKU_HD HAKU_INLINE bool is_kan(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        int a = action(m);
        return a == Action::OPEN_KAN || Action::is_selfkan(a);
    }
    HAKU_HD HAKU_INLINE bool is_closed_kan(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        return (src(m) == 0) && Action::is_selfkan(action(m));
    }
    HAKU_HD HAKU_INLINE bool contains_red(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        int a = action(m);
        int t = target(m);
        bool red_kan = (a == Action::OPEN_KAN || Action::is_selfkan(a)) && is_tile_type_five(t);
        bool red_chi = Action::is_red_chi(a);
        return is_target_red(m) || (a == Action::PON_RED) || red_chi || red_kan;
    }
    HAKU_HD HAKU_INLINE bool is_outside(uint16_t m) {
        if (m == EMPTY_MELD) return false;
        int t = target(m);
        int a = action(m);
        bool pk = is_pon(m) || a == Action::OPEN_KAN || Action::is_selfkan(a);
        int num = t % 9;
        return pk && (t >= 27 || num == 0 || num == 8);
    }
    HAKU_HD HAKU_INLINE bool has_outside(uint16_t m) {
        if (m == EMPTY_MELD) return true;
        if (is_outside(m)) return true;
        if (!is_chi(m)) return false;
        int num = target(m) % 9;
        int ci = Action::chi_index(action(m));
        if (ci == 0) return num == 0 || num == 6;
        if (ci == 1) return num == 1 || num == 7;
        if (ci == 2) return num == 2 || num == 8;
        return false;
    }
    HAKU_HD HAKU_INLINE int fu(uint16_t m) {
        if (m == EMPTY_MELD) return 0;
        int a = action(m);
        int base = 0;
        if (is_pon(m)) base = 2;
        else if (a == Action::OPEN_KAN) base = 8;
        else if (Action::is_selfkan(a)) base = 8 * (1 + (src(m) == 0 ? 1 : 0));
        return base * (1 + (is_outside(m) ? 1 : 0));
    }
    HAKU_HD HAKU_INLINE int prohibitive_after_chi(int action, int target) {
        int ci = Action::chi_index(action);
        int tt = to_tile_type(target);
        if (ci == 0 && !(tt < 27 && (tt % 9 == 6))) return tt + 3;
        if (ci == 2 && !(tt < 27 && (tt % 9 == 2))) return tt - 3;
        return -1;
    }
} // namespace MeldOp

namespace RiverOp {
    static constexpr uint16_t TILE_MASK = 0x003Fu;
    static constexpr uint16_t BIT_RIICHI = (1u << 6);
    static constexpr uint16_t BIT_GRAY = (1u << 7);
    static constexpr uint16_t BIT_TSUMOGIRI = (1u << 8);
    static constexpr int SRC_SHIFT = 9;
    static constexpr int MT_SHIFT = 11;

    HAKU_HD HAKU_INLINE uint16_t encode_discard(int tile, bool is_tsumogiri, bool is_riichi) {
        uint16_t u = (uint16_t)tile & TILE_MASK;
        if (is_tsumogiri) u |= BIT_TSUMOGIRI;
        if (is_riichi) u |= BIT_RIICHI;
        return u;
    }
    HAKU_HD HAKU_INLINE uint16_t mark_meld(uint16_t cur, int action, int src) {
        uint16_t mt = 0;
        if (action == Action::PON || action == Action::PON_RED) mt = 1;
        else if (action == Action::OPEN_KAN) mt = 2;
        else if (action == Action::CHI_L || action == Action::CHI_L_RED) mt = 3;
        else if (action == Action::CHI_M || action == Action::CHI_M_RED) mt = 4;
        else if (action == Action::CHI_R || action == Action::CHI_R_RED) mt = 5;
        cur &= (uint16_t)~(BIT_GRAY | (3u << SRC_SHIFT) | (7u << MT_SHIFT));
        cur |= BIT_GRAY | (((uint16_t)src & 3u) << SRC_SHIFT) | ((mt & 7u) << MT_SHIFT);
        return cur;
    }
    HAKU_HD HAKU_INLINE int decode_tile(uint16_t r) {
        return (r == EMPTY_RIVER) ? -1 : (int)(r & TILE_MASK);
    }
    HAKU_HD HAKU_INLINE bool is_gray(uint16_t r) {
        return (r != EMPTY_RIVER) && ((r & BIT_GRAY) != 0u);
    }
} // namespace RiverOp

// -----------------------------------------------------------------------------
// Rule Configuration (Mahjax red_4p default + libriichi extensions)
// -----------------------------------------------------------------------------
struct alignas(8) RuleConfig {
    int32_t order_points[4];          // Uma in 100-pt units (Mahjax default {0,0,0,0}; Tenhou {300,100,-100,-300})
    uint8_t round_mode;               // 0 = single, 1 = east (limit 3), 2 = half (limit 7)
    uint8_t round_end;                // 0 = auto, 1 = confirm
    uint8_t use_red_fives;            // 1 = red 5m/5p/5s enabled
    uint8_t allow_double_ron;         // 1 = multi-ron enabled
    uint8_t enable_special_abortive_draw; // 1 = 4-wind, 4-riichi, 4-kan, kyuushu, triple-ron abortive draws
    uint8_t enable_pao;               // 1 = Daisangen / Daisuushii liability
    uint8_t enable_ippatsu;           // 1 = Ippatsu
    uint8_t enable_kan_dora;          // 1 = Kan dora
    uint8_t enable_ura_dora;          // 1 = Ura dora
    uint8_t enable_nagashi_mangan;    // 1 = Nagashi mangan on exhaustive draw
    uint8_t auto_reset_on_terminate;  // 1 = VecEnv auto-reset terminated tables on next step (optional)
    uint8_t _pad[5];

    HAKU_HD static RuleConfig mahjax_red_4p(uint8_t rmode = 2, uint8_t rend = 0) {
        RuleConfig c{};
        c.order_points[0] = 0; c.order_points[1] = 0; c.order_points[2] = 0; c.order_points[3] = 0;
        c.round_mode = rmode;
        c.round_end = rend;
        c.use_red_fives = 1;
        c.allow_double_ron = 1;
        c.enable_special_abortive_draw = 1;
        c.enable_pao = 1;
        c.enable_ippatsu = 1;
        c.enable_kan_dora = 1;
        c.enable_ura_dora = 1;
        c.enable_nagashi_mangan = 1;
        c.auto_reset_on_terminate = 0;
        return c;
    }
};

// -----------------------------------------------------------------------------
// Lookup Table Pointers (Shared across all GPU blocks / CPU threads)
// -----------------------------------------------------------------------------
struct HakuLUTs {
    const uint32_t* shanten_packed; // [2,031,250] 9x2-bit packed marginal costs (7.75 MiB)
    const uint32_t* hand_cache;     // [61,036] bitset for valid winning 9-tile suits (244 KiB)
    const uint32_t* yaku_cache;     // [1,953,125 * 3] pattern decomposition for Yaku.judge (22.35 MiB)
};

// -----------------------------------------------------------------------------
// Compact Per-Table State (~1.6 KB POD, 16-byte aligned, GPU-register friendly)
// -----------------------------------------------------------------------------
struct alignas(16) TableState {
    // PRNG state (PCG / SplitMix64) per table + optional deterministic next deck override
    uint64_t rng_state;

    // Legal action bitboards
    Mask87 legal_mask;                     // Active narrowed mask for current_player
    Mask87 player_masks[NUM_PLAYERS];      // Full pending masks per player

    // Per-player concealed hands & waits
    int8_t hand[NUM_PLAYERS][NUM_TILE_TYPES];               // 4x34 = 136 B
    int8_t hand_with_red[NUM_PLAYERS][NUM_TILE_TYPES_WITH_RED]; // 4x37 = 148 B
    uint64_t can_win_bits[NUM_PLAYERS];    // 34-bit wait mask per player! (32 B instead of 136 B)

    // Cached Yaku lookahead [player][0=CURRENT_TILE, 1=NEXT_DRAW]
    int32_t fan[NUM_PLAYERS][2];
    int32_t fu[NUM_PLAYERS][2];
    uint8_t has_yaku[NUM_PLAYERS][2];

    // Melds & River
    uint16_t melds[NUM_PLAYERS][MAX_MELDS_PER_PLAYER];      // 4x4x2 = 32 B
    int8_t meld_counts[NUM_PLAYERS];
    uint16_t river[NUM_PLAYERS][MAX_DISCARDS_PER_PLAYER];   // 4x24x2 = 192 B
    int8_t discard_counts[NUM_PLAYERS];
    uint8_t pon_info[NUM_PLAYERS][NUM_TILE_TYPES];          // (src << 2) | meld_idx, 0 if none (136 B)
    int8_t n_kan[NUM_PLAYERS];

    // Per-player bitflags (packed or byte arrays for fast indexing)
    uint8_t riichi[NUM_PLAYERS];
    uint8_t riichi_declared[NUM_PLAYERS];
    uint8_t double_riichi[NUM_PLAYERS];
    uint8_t ippatsu[NUM_PLAYERS];
    uint8_t furiten_by_discard[NUM_PLAYERS];
    uint8_t furiten_by_pass[NUM_PLAYERS];
    uint8_t is_hand_concealed[NUM_PLAYERS];
    uint8_t has_won[NUM_PLAYERS];
    uint8_t has_nagashi_mangan[NUM_PLAYERS];

    // Round & Hanchan scalar state
    int32_t score[NUM_PLAYERS];
    int32_t order_points[NUM_PLAYERS];
    float rewards[NUM_PLAYERS];
    float pending_rewards[NUM_PLAYERS];
    uint8_t pending_winners[NUM_PLAYERS];

    int32_t honba;
    int32_t step_count;
    int32_t round_step;
    int32_t next_deck_ix;

    int8_t current_player;
    int8_t round;
    int8_t round_limit;
    int8_t kyotaku;
    int8_t dealer;
    int8_t init_wind[NUM_PLAYERS];
    int8_t seat_wind[NUM_PLAYERS];
    int8_t last_deck_ix;
    int8_t last_draw;
    int8_t last_player;
    int8_t target;
    int8_t n_kan_doras;
    int8_t dummy_count;

    uint8_t terminated_round;
    uint8_t draw_next;
    uint8_t is_abortive_draw_normal;
    uint8_t is_haitei;
    uint8_t kan_declared;
    uint8_t can_after_kan;
    uint8_t can_robbing_kan;
    uint8_t history_overflow;
    uint8_t terminated;
    uint8_t truncated;

    // Wall & Dora indicators
    int8_t deck[NUM_PHYSICAL_TILES];
    int8_t dora_indicators[MAX_DORA_INDICATORS];
    int8_t ura_dora_indicators[MAX_DORA_INDICATORS];

    // Optional externally injected next-round deck (for 100% deterministic multi-round fuzzing vs Mahjax!)
    uint8_t has_injected_next_deck;
    int8_t injected_next_deck[NUM_PHYSICAL_TILES];

    // Exact action_history (3 x 200) + O(1) Incremental Bitboard/Counter Caches for obs_v7!
    int8_t action_history[3][ACTION_HISTORY_CAP];

    // Incremental O(1) caches (reset each round, updated in _write_action_history)
    uint8_t tedashi_cnt[NUM_PLAYERS][NUM_TILE_TYPES];
    uint8_t tsumogiri_cnt[NUM_PLAYERS][NUM_TILE_TYPES];
    uint64_t genbutsu_bits[NUM_PLAYERS];            // 34-bit mask of all discards recorded in action_history
    uint64_t passed_after_riichi_bits[NUM_PLAYERS]; // 34-bit mask of ANY discard at/after seat s's RIICHI
    int16_t riichi_recorded_step[NUM_PLAYERS];      // -1 if seat s hasn't recorded RIICHI
    int8_t riichi_decl_tile[NUM_PLAYERS];           // -1 or folded tile type of first discard after RIICHI
    uint8_t disc_ordinal_cnt[NUM_PLAYERS];
    uint8_t first_disc_ord[NUM_PLAYERS][NUM_TILE_TYPES];
    uint8_t last_disc_ord[NUM_PLAYERS][NUM_TILE_TYPES];

    // Compact public events for river_tokens (96):
    // bits 0..1: abs_seat, bits 2..3: kind (0=disc,1=riichi,2=call), bit 4: tsumogiri,
    // bits 5..10: raw_tile + 1 (0 = none, 1..37 = tile 0..36), bits 11..14: abs_riichi_mask (seats 0..3)
    uint16_t pub_ev_packed[ACTION_HISTORY_CAP];
    uint16_t n_pub_ev;
    int8_t last_disc_raw_tile;
};

} // namespace haku
