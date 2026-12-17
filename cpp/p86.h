// P86 Yatzy - rules engine, dice tables, turn optimiser, forced-column solver, game state.
// Header-only. C++17.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace p86 {

// ---------------------------------------------------------------- categories
enum Cat {
    ONES, TWOS, THREES, FOURS, FIVES, SIXES,            // upper section
    PAIR1, PAIR2, PAIR3, KIND3, KIND4, KIND5,
    STR_SMALL, STR_LARGE, STR_FULL,
    FULL_HOUSE /*3+2*/, CASTLE /*3+3*/, TOWER /*4+2*/,
    CHANCE, MAXI,
    NCAT
};
static const char* const CAT_NAME[NCAT] = {
    "Ones", "Twos", "Threes", "Fours", "Fives", "Sixes",
    "One pair", "Two pairs", "Three pairs", "Three of a kind", "Four of a kind", "Five of a kind",
    "Small straight", "Large straight", "Full straight",
    "Full house (3+2)", "Castle (3+3)", "Tower (4+2)", "Chance", "Maxi Yatzy"};

constexpr int NDICE = 6, NUPPER = 6, NLOWER = NCAT - NUPPER;
constexpr int BONUS_AT = 84;              // upper total is tracked capped at this value
constexpr int NU = BONUS_AT + 1;          // number of distinct upper-total states
constexpr int NKEEP = 924;                // multisets of 0..6 dice
constexpr int NROLL = 462;                // multisets of exactly 6 dice
constexpr int ROLL0 = NKEEP - NROLL;      // keep index of first full roll
constexpr uint32_t FULL_MASK = (1u << NCAT) - 1;
constexpr int NCOL = 6;
constexpr float NEG = -1e9f;

struct Config {
    int bonus = 75;          // upper bonus (P86 house rule)
    int full_straight = 21;  // some groups play 30
    int maxi = 100;
    // Card order, top to bottom. Column 4 follows it, column 5 follows it reversed.
    std::array<int, NCAT> card_order = {ONES, TWOS, THREES, FOURS, FIVES, SIXES, PAIR1, PAIR2, PAIR3,
                                        KIND3, KIND4, KIND5, STR_SMALL, STR_LARGE, STR_FULL,
                                        FULL_HOUSE, CASTLE, TOWER, CHANCE, MAXI};
    std::array<int, NCOL> weight = {1, 2, 3, 4, 5, 6};
};

// Score of a set of six dice (cnt[f] = number of dice showing f+1) in a category.
inline int score_counts(const uint8_t* cnt, int cat, const Config& cfg) {
    auto best_kind = [&](int n) { for (int f = 5; f >= 0; --f) if (cnt[f] >= n) return n * (f + 1); return 0; };
    int sum = 0, npairs = 0, pairsum = 0;
    for (int f = 0; f < 6; ++f) { sum += cnt[f] * (f + 1); if (cnt[f] >= 2) { ++npairs; pairsum += 2 * (f + 1); } }
    switch (cat) {
        case ONES: case TWOS: case THREES: case FOURS: case FIVES: case SIXES: return cnt[cat] * (cat + 1);
        case PAIR1: return best_kind(2);
        case PAIR2: {
            int n = 0, s = 0;
            for (int f = 5; f >= 0 && n < 2; --f) if (cnt[f] >= 2) { ++n; s += 2 * (f + 1); }
            return n == 2 ? s : 0;
        }
        case PAIR3: return npairs == 3 ? pairsum : 0;
        case KIND3: return best_kind(3);
        case KIND4: return best_kind(4);
        case KIND5: return best_kind(5);
        case STR_SMALL: return (cnt[0] && cnt[1] && cnt[2] && cnt[3] && cnt[4]) ? 15 : 0;
        case STR_LARGE: return (cnt[1] && cnt[2] && cnt[3] && cnt[4] && cnt[5]) ? 20 : 0;
        case STR_FULL: return (cnt[0] && cnt[1] && cnt[2] && cnt[3] && cnt[4] && cnt[5]) ? cfg.full_straight : 0;
        case FULL_HOUSE: case CASTLE: case TOWER: {
            int a = cat == TOWER ? 4 : 3, b = cat == FULL_HOUSE ? 2 : (cat == CASTLE ? 3 : 2), best = 0;
            for (int f = 0; f < 6; ++f) for (int g = 0; g < 6; ++g)
                if (f != g && cnt[f] >= a && cnt[g] >= b) best = std::max(best, a * (f + 1) + b * (g + 1));
            return best;
        }
        case CHANCE: return sum;
        case MAXI: for (int f = 0; f < 6; ++f) if (cnt[f] == 6) return cfg.maxi; return 0;
    }
    return 0;
}

// ---------------------------------------------------------------- dice tables
struct Tables {
    uint8_t cnt[NKEEP][6];          // face counts of each keep (sorted by size, rolls last)
    uint8_t size[NKEEP];
    int16_t add[NKEEP][6];          // keep + one die of face f   (size < 6)
    int16_t sub[NKEEP + 1][6];      // keep - one die of face f, or NKEEP (sentinel) if none
    float prob[NROLL];              // probability of each full roll
    std::vector<int16_t> index;     // code -> keep index
    uint8_t sc[NROLL][NCAT];        // score table
    float lows[NLOWER][NROLL];      // same for lower cats, laid out for fast loops
    Config cfg;

    static int code(const uint8_t* c) { int k = 0; for (int f = 5; f >= 0; --f) k = k * 7 + c[f]; return k; }

    explicit Tables(const Config& cfg_ = Config()) : cfg(cfg_) {
        std::vector<std::array<uint8_t, 6>> all;
        std::array<uint8_t, 6> c{};
        auto rec = [&](auto&& self, int f, int left) -> void {
            if (f == 6) { all.push_back(c); return; }
            for (int n = 0; n <= left; ++n) { c[f] = n; self(self, f + 1, left - n); }
            c[f] = 0;
        };
        rec(rec, 0, 6);
        auto sz = [](const std::array<uint8_t, 6>& a) { int s = 0; for (int x : a) s += x; return s; };
        std::stable_sort(all.begin(), all.end(), [&](auto& a, auto& b) { return sz(a) < sz(b); });
        if ((int)all.size() != NKEEP) { fprintf(stderr, "table size error\n"); exit(1); }
        index.assign(117649, -1);
        for (int k = 0; k < NKEEP; ++k) {
            for (int f = 0; f < 6; ++f) cnt[k][f] = all[k][f];
            size[k] = sz(all[k]);
            index[code(cnt[k])] = k;
        }
        for (int k = 0; k < NKEEP; ++k)
            for (int f = 0; f < 6; ++f) {
                uint8_t t[6]; std::copy(cnt[k], cnt[k] + 6, t);
                add[k][f] = -1; sub[k][f] = NKEEP;
                if (size[k] < 6) { t[f]++; add[k][f] = index[code(t)]; t[f]--; }
                if (t[f] > 0) { t[f]--; sub[k][f] = index[code(t)]; }
            }
        for (int f = 0; f < 6; ++f) sub[NKEEP][f] = NKEEP;
        static const double fact[7] = {1, 1, 2, 6, 24, 120, 720};
        for (int r = 0; r < NROLL; ++r) {
            const uint8_t* q = cnt[ROLL0 + r];
            double p = 720.0 / 46656.0;
            for (int f = 0; f < 6; ++f) p /= fact[q[f]];
            prob[r] = (float)p;
            for (int cat = 0; cat < NCAT; ++cat) {
                sc[r][cat] = (uint8_t)score_counts(q, cat, cfg);
                if (cat >= NUPPER) lows[cat - NUPPER][r] = sc[r][cat];
            }
        }
    }
    int roll_index(const uint8_t* c) const { return index[code(c)] - ROLL0; }
    const uint8_t* roll_counts(int r) const { return cnt[ROLL0 + r]; }
};

// ---------------------------------------------------------------- turn optimiser
// E[k] on entry holds values for full rolls (k >= ROLL0); on exit E[k] for every keep k is
// the expected value of holding k and rolling the remaining dice once.
inline void propagate(const Tables& T, float* E) {
    for (int k = ROLL0 - 1; k >= 0; --k) {
        const int16_t* a = T.add[k];
        E[k] = (E[a[0]] + E[a[1]] + E[a[2]] + E[a[3]] + E[a[4]] + E[a[5]]) * (1.0f / 6.0f);
    }
}
// B[k] = max of E over all sub-multisets of k (i.e. the best keep available from dice k).
// B must have NKEEP+1 entries.
inline void best_keep(const Tables& T, const float* E, float* B) {
    B[NKEEP] = -3e38f;
    for (int k = 0; k < NKEEP; ++k) {
        const int16_t* s = T.sub[k];
        float b = E[k];
        for (int f = 0; f < 6; ++f) b = std::max(b, B[s[f]]);
        B[k] = b;
    }
}
inline float expect(const Tables& T, const float* W) {
    double s = 0; for (int r = 0; r < NROLL; ++r) s += (double)T.prob[r] * W[r]; return (float)s;
}
// Value of a full three-throw turn whose final dice r are worth term[r].
inline float turn3(const Tables& T, const float* term) {
    float E[NKEEP], B[NKEEP + 1];
    std::copy(term, term + NROLL, E + ROLL0);
    propagate(T, E); best_keep(T, E, B);
    std::copy(B + ROLL0, B + NKEEP, E + ROLL0);
    propagate(T, E); best_keep(T, E, B);
    return expect(T, B + ROLL0);
}

// Value of a turn where only throws of all six dice count (column 6 on its own): after each
// throw, either stop and score term[r] or throw all six dice again. Optimal stopping, 3 throws.
inline float stop3(const Tables& T, const float* term) {
    float v = expect(T, term), w[NROLL];
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < NROLL; ++r) w[r] = std::max(term[r], v);
        v = expect(T, w);
    }
    return v;
}

// ---------------------------------------------------------------- forced columns
// V[k][u]: expected future raw score (incl. bonus) of a column played in the fixed order
// `order`, when k cells are filled and the (capped) upper total is u. Dedicated 3-throw turns.
struct ForcedTable {
    std::array<int, NCAT> order;
    float V[NCAT + 1][NU];
};
inline ForcedTable solve_forced(const Tables& T, const std::array<int, NCAT>& order) {
    ForcedTable F; F.order = order;
    for (int u = 0; u < NU; ++u) F.V[NCAT][u] = 0;
    float term[NROLL];
    for (int k = NCAT - 1; k >= 0; --k) {
        int c = order[k];
        for (int u = 0; u < NU; ++u) {
            for (int r = 0; r < NROLL; ++r) {
                int s = T.sc[r][c], u2 = u, b = 0;
                if (c < NUPPER) { u2 = std::min(BONUS_AT, u + s); if (u < BONUS_AT && u2 >= BONUS_AT) b = T.cfg.bonus; }
                term[r] = s + b + F.V[k + 1][u2];
            }
            F.V[k][u] = turn3(T, term);
        }
    }
    return F;
}

// ---------------------------------------------------------------- full game state
// Columns are 0-based here: 0,1,2 free; 3 top-to-bottom; 4 bottom-to-top;
// 5 only accepts dice that came from a throw of all six dice (any of the three throws).
struct Game {
    uint32_t mask[NCOL] = {0, 0, 0, 0, 0, 0};
    int upper[NCOL] = {0, 0, 0, 0, 0, 0};      // capped at BONUS_AT
    int pts[NCOL] = {0, 0, 0, 0, 0, 0};        // raw points incl. bonus
    bool bonus[NCOL] = {false, false, false, false, false, false};
    int8_t cell[NCOL][NCAT];
    int turn = 0;
    Game() { for (auto& col : cell) for (auto& x : col) x = -1; }

    static int filled(uint32_t m) { return __builtin_popcount(m); }
    bool done() const { return turn == NCOL * NCAT; }
    // Is placing in (col, cat) legal? all_six: the current dice came from throwing all six dice.
    bool legal(int col, int cat, bool all_six, const Config& cfg) const {
        if (mask[col] >> cat & 1) return false;
        if (col == 3) return cfg.card_order[filled(mask[3])] == cat;
        if (col == 4) return cfg.card_order[NCAT - 1 - filled(mask[4])] == cat;
        if (col == 5) return all_six;
        return true;
    }
    void place(int col, int cat, int roll, const Tables& T) {
        int s = T.sc[roll][cat];
        mask[col] |= 1u << cat; cell[col][cat] = (int8_t)s; pts[col] += s;
        if (cat < NUPPER) {
            int u2 = std::min(BONUS_AT, upper[col] + s);
            if (upper[col] < BONUS_AT && u2 >= BONUS_AT) { pts[col] += T.cfg.bonus; bonus[col] = true; }
            upper[col] = u2;
        }
        ++turn;
    }
    int total(const Config& cfg) const { int t = 0; for (int c = 0; c < NCOL; ++c) t += cfg.weight[c] * pts[c]; return t; }
};

// small fast RNG (xoshiro256**)
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) { for (auto& x : s) { seed += 0x9E3779B97F4A7C15ull; uint64_t z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; x = z ^ (z >> 31); } }
    uint64_t next() { auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }; uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
    int die() { return (int)((next() >> 11) % 6); }
};
// Roll: keep the dice in `keep` (face counts), throw the rest. Returns roll index.
inline int throw_dice(const Tables& T, Rng& rng, const uint8_t* keep) {
    uint8_t c[6]; int n = 0;
    for (int f = 0; f < 6; ++f) { c[f] = keep ? keep[f] : 0; n += c[f]; }
    for (; n < 6; ++n) c[rng.die()]++;
    return T.roll_index(c);
}

}  // namespace p86
