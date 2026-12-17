// P86 Yatzy self-play engine: state features, MLP correction model, player.
//
// Value of a game state = sum_c weight_c * V_c(state of column c)    (standalone column tables)
//                       + R(state)                                   (learned correction, MLP)
// R is trained by self-play to predict the remaining weighted points that the tables miss.
// With no model loaded (or an all-zero model), R = 0 and the player is the table-lookahead player.
#pragma once
#include "p86.h"
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace p86 {

// ---------------------------------------------------------------- features
// Per column (26): 20 filled-cell bits, upper/84, bonus reached, upper par deficit,
// bonus still possible, cells filled/20, standalone column value/200.  Global (1): turn/120.
// Keep in sync with train/features.py (check_parity.py verifies).
constexpr int FPC = 26;
constexpr int NFEAT = NCOL * FPC + 1;

inline void col_features(uint32_t mask, int u, float vstand, float* out) {
    for (int i = 0; i < NCAT; ++i) out[i] = (float)(mask >> i & 1);
    int par = 0, openmax = 0;
    for (int f = 0; f < NUPPER; ++f) (mask >> f & 1 ? par : openmax) += (mask >> f & 1 ? 4 : 6) * (f + 1);
    bool done = u >= BONUS_AT;
    out[20] = u / 84.0f;
    out[21] = done ? 1.0f : 0.0f;
    out[22] = done ? 0.0f : std::min(3.0f, std::max(-3.0f, (u - par) / 24.0f));
    out[23] = (done || u + openmax >= BONUS_AT) ? 1.0f : 0.0f;
    out[24] = __builtin_popcount(mask) / 20.0f;
    out[25] = vstand / 200.0f;
}

// ---------------------------------------------------------------- standalone tables
// A column table holds the expected future points for every (filled cells, upper total) state:
// 2^20 x 85 floats (357 MB). The compact format (.p86t) keeps only the values that can differ:
// upper totals above the highest reachable one are never used, and below the point where the
// bonus becomes unreachable all values are equal. Values are rounded to 0.05 points (uint16, 77 MB
// in memory). In the file they are delta-coded, zigzag-coded and split into a low-byte and a
// high-byte plane, which gzip compresses to about 26 MB (free columns) and 18 MB (column 6).
constexpr int P86T_STEP = 5;   // hundredths of a point per unit
inline void upper_range(uint32_t mask, int& dead, int& fmax) {
    int filled = 0, open = 0;
    for (int f = 0; f < NUPPER; ++f) (mask >> f & 1 ? filled : open) += 6 * (f + 1);
    fmax = std::min(filled, BONUS_AT);
    dead = std::max(0, std::min(BONUS_AT, BONUS_AT - open));
}

struct ColTable {
    bool compact = false;
    std::vector<float> full;                 // .bin: [mask * NU + u]
    std::vector<uint16_t> q;                 // .p86t: values in units of P86T_STEP hundredths
    std::vector<uint32_t> off;               // first entry of each mask
    std::vector<uint8_t> dead, fmax;

    void load(const std::string& dir, const std::string& name) {
        std::string pc = dir + "/" + name + ".p86t";
        if (FILE* f = fopen(pc.c_str(), "rb")) { load_compact(f, pc); return; }
        std::string pb = dir + "/" + name + ".bin";
        full.resize((size_t)(1u << NCAT) * NU);
        FILE* f = fopen(pb.c_str(), "rb");
        if (!f || fread(full.data(), sizeof(float), full.size(), f) != full.size()) {
            if (f) fclose(f);
            throw std::runtime_error("cannot read " + pb + " (create the column tables first)");
        }
        fclose(f);
    }
    void index() {
        off.resize((size_t)1 << NCAT); dead.resize(off.size()); fmax.resize(off.size());
        uint32_t k = 0;
        for (uint32_t m = 0; m < (1u << NCAT); ++m) {
            int d, fm; upper_range(m, d, fm);
            off[m] = k; dead[m] = (uint8_t)d; fmax[m] = (uint8_t)fm;
            k += (d > 0 ? 1 : 0) + (fm - d + 1);
        }
        q.resize(k);
    }
    void load_compact(FILE* f, const std::string& path) {
        char magic[4]; uint32_t hdr[4];
        bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "P86T", 4) && fread(hdr, 4, 4, f) == 4 &&
                  hdr[0] == 2 && hdr[1] == NU && hdr[3] == P86T_STEP;
        std::vector<uint8_t> planes;
        if (ok) { index(); planes.resize(2 * q.size()); ok = hdr[2] == q.size() && fread(planes.data(), 1, planes.size(), f) == planes.size(); }
        fclose(f);
        if (!ok) throw std::runtime_error("bad or outdated compact table " + path);
        size_t n = q.size(); int32_t acc = 0;
        for (size_t k = 0; k < n; ++k) {
            uint32_t z = planes[k] | (uint32_t)planes[n + k] << 8;
            acc += (int32_t)(z >> 1) ^ -(int32_t)(z & 1);
            q[k] = (uint16_t)acc;
        }
        compact = true;
    }
    float value(uint32_t mask, int u) const {
        if (!compact) return full[(size_t)mask * NU + u];
        int d = dead[mask], fm = fmax[mask];
        if (u > fm) u = fm;
        size_t i = off[mask] + (u < d ? 0 : (d > 0 ? 1 : 0) + (u - d));
        return q[i] * (P86T_STEP * 0.01f);
    }
    // writes the compact file (from a full table)
    void save_compact(const std::string& path) const {
        ColTable c; c.index();
        size_t n = c.q.size(), k = 0;
        std::vector<uint8_t> planes(2 * n);
        int32_t prev = 0;
        for (uint32_t m = 0; m < (1u << NCAT); ++m) {
            int d = c.dead[m], fm = c.fmax[m];
            auto put = [&](float v) {
                long x = std::lround(v * 100.0 / P86T_STEP);
                if (x < 0 || x > 65535) throw std::runtime_error("table value out of range for the compact format");
                int32_t delta = (int32_t)x - prev; prev = (int32_t)x;
                uint32_t z = ((uint32_t)delta << 1) ^ (uint32_t)(delta >> 31);
                if (z > 65535) throw std::runtime_error("table step too large for the compact format");
                planes[k] = (uint8_t)(z & 255); planes[n + k] = (uint8_t)(z >> 8); ++k;
            };
            if (d > 0) put(value(m, 0));
            for (int u = d; u <= fm; ++u) put(value(m, u));
        }
        FILE* f = fopen(path.c_str(), "wb");
        uint32_t hdr[4] = {2, (uint32_t)NU, (uint32_t)n, (uint32_t)P86T_STEP};
        if (!f || fwrite("P86T", 1, 4, f) != 4 || fwrite(hdr, 4, 4, f) != 4 || fwrite(planes.data(), 1, planes.size(), f) != planes.size()) {
            if (f) { fclose(f); }
            throw std::runtime_error("cannot write " + path);
        }
        fclose(f);
    }
};

struct Baseline {
    const Tables& T;
    ColTable VF, V6;
    ForcedTable F4, F5;
    Baseline(const Tables& T_, const std::string& dir) : T(T_) {
        VF.load(dir, "free"); V6.load(dir, "col6");
        std::array<int, NCAT> rev; for (int k = 0; k < NCAT; ++k) rev[k] = T.cfg.card_order[NCAT - 1 - k];
        F4 = solve_forced(T, T.cfg.card_order); F5 = solve_forced(T, rev);
    }
    float value(int col, uint32_t mask, int u) const {
        if (col <= 2) return VF.value(mask, u);
        if (col == 5) return V6.value(mask, u);
        return (col == 3 ? F4 : F5).V[__builtin_popcount(mask)][u];
    }
};

// ---------------------------------------------------------------- MLP
// One multilayer perceptron: hidden layers ReLU, last layer linear, one output.
struct MLP {
    std::vector<int> dims;
    std::vector<std::vector<float>> W, b;  // stored transposed (in x out): vectorisable, skips zero inputs
    bool read(FILE* f) {
        int nl; if (fread(&nl, 4, 1, f) != 1 || nl < 1 || nl > 8) return false;
        dims.resize(nl + 1); if (fread(dims.data(), 4, nl + 1, f) != (size_t)nl + 1) return false;
        for (int d : dims) if (d < 1 || d > 1024) return false;
        for (int l = 0; l < nl; ++l) {
            std::vector<float> w((size_t)dims[l] * dims[l + 1]), bb(dims[l + 1]), t(w.size());
            if (fread(w.data(), 4, w.size(), f) != w.size() || fread(bb.data(), 4, bb.size(), f) != bb.size()) return false;
            for (int o = 0; o < dims[l + 1]; ++o) for (int i = 0; i < dims[l]; ++i) t[(size_t)i * dims[l + 1] + o] = w[(size_t)o * dims[l] + i];
            W.push_back(std::move(t)); b.push_back(std::move(bb));
        }
        return dims.back() == 1;
    }
    int nin() const { return dims[0]; }
    int h1() const { return dims[1]; }
    void pre(const float* x, float* out) const {   // first-layer pre-activation
        std::copy(b[0].begin(), b[0].end(), out);
        for (int i = 0; i < dims[0]; ++i) if (x[i] != 0) { const float* w = &W[0][(size_t)i * dims[1]]; float xi = x[i]; for (int o = 0; o < dims[1]; ++o) out[o] += xi * w[o]; }
    }
    // add the effect of inputs [i0, i0+n) changing from xold to xnew
    void pre_delta(float* p, int i0, int n, const float* xold, const float* xnew) const {
        for (int i = 0; i < n; ++i) { float d = xnew[i] - xold[i]; if (d != 0) { const float* w = &W[0][(size_t)(i0 + i) * dims[1]]; for (int o = 0; o < dims[1]; ++o) p[o] += d * w[o]; } }
    }
    float finish(const float* p) const {           // rest of the network from a first-layer pre-activation
        if (W.size() == 1) return p[0];            // linear model
        float a[1024], c[1024]; int n = dims[1];
        for (int o = 0; o < n; ++o) a[o] = std::max(0.0f, p[o]);
        for (size_t l = 1; l < W.size(); ++l) {
            int m = dims[l + 1]; const float* w = W[l].data();
            std::copy(b[l].begin(), b[l].end(), c);
            for (int i = 0; i < n; ++i) if (a[i] != 0) { const float* wr = w + (size_t)i * m; float ai = a[i]; for (int o = 0; o < m; ++o) c[o] += ai * wr[o]; }
            if (l + 1 < W.size()) for (int o = 0; o < m; ++o) c[o] = std::max(0.0f, c[o]);
            std::copy(c, c + m, a); n = m;
        }
        return a[0];
    }
    float eval(const float* x) const { float p[1024]; pre(x, p); return finish(p); }
};

// ---------------------------------------------------------------- correction model
// Two architectures (chosen at training time, see train/model.py):
//   full   : one MLP on all NFEAT features.
//   percol : R = sum over columns c of MLP_c([column c features, context]); context = turn and,
//            for every column, cells filled and whether the bonus is still possible.
//            Each column's network sees only its own column in detail, which generalises better.
// File format (little endian): "P86M", int32 version=2, int32 kind (0 full, 1 percol), float32 scale,
// then per network: int32 nlayers, int32 dims[nlayers+1], per layer float32 W[out][in], float32 b[out].
constexpr int NCTX = 1 + 2 * NCOL;
constexpr int NCOLIN = FPC + NCTX;

inline void make_ctx(const float* x, float* ctx) {   // x: full features
    ctx[0] = x[NFEAT - 1];
    for (int c = 0; c < NCOL; ++c) { ctx[1 + c] = x[c * FPC + 24]; ctx[1 + NCOL + c] = x[c * FPC + 23]; }
}

struct Model {
    int kind = 0; float scale = 1;
    std::vector<MLP> nets;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
        char magic[4]; int ver;
        bool ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "P86M", 4) && fread(&ver, 4, 1, f) == 1 && ver == 2 &&
                  fread(&kind, 4, 1, f) == 1 && fread(&scale, 4, 1, f) == 1 && (kind == 0 || kind == 1);
        int n = kind == 0 ? 1 : NCOL;
        for (int i = 0; ok && i < n; ++i) { MLP m; ok = m.read(f) && m.nin() == (kind == 0 ? NFEAT : NCOLIN); nets.push_back(std::move(m)); }
        fclose(f);
        if (!ok) fprintf(stderr, "bad or incompatible model file %s\n", path.c_str());
        return ok;
    }
    static void col_input(const float* x, int c, const float* ctx, float* in) {
        std::copy(x + c * FPC, x + (c + 1) * FPC, in); std::copy(ctx, ctx + NCTX, in + FPC);
    }
    float eval(const float* x) const {
        if (kind == 0) return scale * nets[0].eval(x);
        float ctx[NCTX], in[NCOLIN], s = 0; make_ctx(x, ctx);
        for (int c = 0; c < NCOL; ++c) { col_input(x, c, ctx, in); s += nets[c].eval(in); }
        return scale * s;
    }

    // Fast evaluation of many afterstates of one turn: each differs from the base state (features xb,
    // already at turn+1) only in one column's block.
    struct Turn {
        const Model* m; const float* xb;
        float pre[1024];                 // full: first-layer pre-activation of the base state
        float ctx[NCTX];
        float others[NCOL][2];           // percol: sum of the other columns' outputs, by new bonus-possible flag
    };
    void prepare(const float* xb, Turn& t) const {
        t.m = this; t.xb = xb;
        if (kind == 0) { nets[0].pre(xb, t.pre); return; }
        make_ctx(xb, t.ctx);
        float in[NCOLIN], ctx2[NCTX];
        for (int c = 0; c < NCOL; ++c)
            for (int feas = 0; feas < 2; ++feas) {
                std::copy(t.ctx, t.ctx + NCTX, ctx2);
                ctx2[1 + c] = (std::round(t.ctx[1 + c] * 20) + 1) / 20.0f; ctx2[1 + NCOL + c] = (float)feas;
                float s = 0;
                for (int j = 0; j < NCOL; ++j) if (j != c) { col_input(xb, j, ctx2, in); s += nets[j].eval(in); }
                t.others[c][feas] = s;
            }
    }
    float after(const Turn& t, int col, const float* xcol) const {
        if (kind == 0) {
            float p[1024]; std::copy(t.pre, t.pre + nets[0].h1(), p);
            nets[0].pre_delta(p, col * FPC, FPC, t.xb + col * FPC, xcol);
            return scale * nets[0].finish(p);
        }
        float in[NCOLIN];
        std::copy(xcol, xcol + FPC, in); std::copy(t.ctx, t.ctx + NCTX, in + FPC);
        in[FPC + 1 + col] = xcol[24]; in[FPC + 1 + NCOL + col] = xcol[23];
        return scale * (t.others[col][xcol[23] > 0.5f ? 1 : 0] + nets[col].eval(in));
    }
};

// ---------------------------------------------------------------- full state helpers
inline void state_features(const Baseline& B, const Game& g, int turn, float* x, float* vcol = nullptr) {
    for (int c = 0; c < NCOL; ++c) {
        float v = B.value(c, g.mask[c], g.upper[c]);
        if (vcol) vcol[c] = v;
        col_features(g.mask[c], g.upper[c], v, x + c * FPC);
    }
    x[NFEAT - 1] = turn / 120.0f;
}

// One training record: the state before turn `turn` (turn 0..119) and the weighted points scored in it.
struct Record {
    uint32_t mask[NCOL];
    uint8_t upper[NCOL];
    uint8_t turn, col;  // col: column the points of this turn went to (0-5)
    float vcol[NCOL];   // standalone column values in this state
    float reward;       // weighted points scored on this turn
    float pred;         // model correction R for this state at play time
};
static_assert(sizeof(Record) == 64, "record size");

// ---------------------------------------------------------------- strategy
// Settings that nudge the player's decisions. All "points" are weighted (final-score) points.
struct Strategy {
    float trust = 1;               // multiplier on the learned correction (0 = tables-only player)
    int open5_min = 0;             // don't strike column 5's first cell (Maxi Yatzy) before this turn
    int open5_push_turn = 1000;    // from this turn on ...
    float open5_push = 0;          // ... add this many points to striking it (opens column 5 on a poor roll)
    float col_bias[NCOL] = {0, 0, 0, 0, 0, 0};  // points added to any placement in a column
    int c6_rule_n = 0;             // rule: place >= n of a value from a six-dice throw in column 6's
    int c6_rule_turn = 0;          //   upper section, from this turn on (0 = off)
    int forced_min = 0;            // columns 4 and 5: never fill an upper cell with 1..forced_min-1 dice
    float maxi_bonus = 0;          // points added to scoring a Maxi Yatzy in any column
    float kappa = 0;               // risk: value = average + kappa * spread (needs spread model)
    bool target_mode = false;      // maximise the chance of reaching `target` (needs spread model)
    float target = 0;
    float sd_trust = 0.25f;         // target mode: how much of the spread network's option-to-option
                                   //   differences to believe (0 = same spread for all options)
    double eps = 0, noise = 0;     // exploration (self-play only)
    bool needs_spread() const { return kappa != 0 || target_mode; }
};

inline float Phi(float x) { return 0.5f * std::erfc(-x * 0.70710678f); }

// ---------------------------------------------------------------- player
struct Player {
    const Tables& T; const Baseline& B; const Model* net; const Model* spread;

    struct Opt { int col, cat; float tab[7]; float base; float zero_bonus, hit_bonus; float sdt[7]; float sd; };
    struct Plan {
        const Strategy* s = nullptr; int turn = 0; bool hold5 = false;
        float C = 0;                    // expected final score = C + value of a placement
        std::vector<Opt> late, six;     // late: columns 1-5; six: column 6
        float t_any[NROLL], t_all[NROLL], E2[NKEEP], E3[NKEEP];
    };
    struct TurnInfo { int throws; bool rethrow6; int col, cat, roll; int points; };

    Player(const Tables& T_, const Baseline& B_, const Model* net_, const Model* spread_ = nullptr)
        : T(T_), B(B_), net(net_), spread(spread_) {}

    // learned correction, unscaled (expected remaining points beyond the tables)
    float R(const Game& g, int turn) const {
        if (!net) return 0;
        float x[NFEAT]; state_features(B, g, turn, x); return net->eval(x);
    }
    static float sd_from_raw(float v) { v = std::min(6.0f, std::max(-12.0f, v)); return 100.0f * std::exp(0.5f * v); }
    // spread (standard deviation) of the remaining score
    float sd_state(const Game& g, int turn) const {
        if (!spread) return 0;
        float x[NFEAT]; state_features(B, g, turn, x); return sd_from_raw(spread->eval(x));
    }
    // expected final score: points so far + tables + full correction
    float projection(const Game& g) const {
        float p = (float)g.total(T.cfg);
        for (int c = 0; c < NCOL; ++c) p += T.cfg.weight[c] * B.value(c, g.mask[c], g.upper[c]);
        return p + R(g, g.turn);
    }

    void build(const Game& g, Rng& rng, const Strategy& s, Plan& P) const {
        const Config& cfg = T.cfg;
        P.s = &s; P.turn = g.turn; P.late.clear(); P.six.clear();
        P.hold5 = g.mask[4] == 0 && g.turn < s.open5_min;
        bool need_sd = spread && s.needs_spread();
        bool use_net = net && s.trust != 0;
        float xb[NFEAT], vb[NCOL];
        state_features(B, g, g.turn + 1, xb, vb);
        P.C = (float)g.total(cfg);
        for (int c = 0; c < NCOL; ++c) P.C += cfg.weight[c] * vb[c];
        Model::Turn mt, st;
        if (use_net) net->prepare(xb, mt);
        // Placement values contain trust * R(after). For an unbiased level (target mode, displayed
        // values) add back the rest of the correction at the base position: (1 - trust) * R(base).
        if (net) P.C += (1 - (use_net ? s.trust : 0)) * net->eval(xb);
        float sd_base = 1;
        if (need_sd) { spread->prepare(xb, st); sd_base = sd_from_raw(spread->eval(xb)); }
        auto unif = [&]() { return (rng.next() >> 11) * (1.0 / 9007199254740992.0); };
        bool explore = s.eps > 0 && unif() < s.eps;
        for (int col = 0; col < NCOL; ++col)
            for (int cat = 0; cat < NCAT; ++cat) {
                if (!g.legal(col, cat, col == 5, cfg)) continue;
                Opt o; o.col = col; o.cat = cat; o.zero_bonus = 0; o.hit_bonus = 0; o.sd = 1;
                float w = (float)cfg.weight[col], cur = vb[col];
                uint32_t nm = g.mask[col] | 1u << cat; int u = g.upper[col];
                float bias = s.col_bias[col];
                if (explore) { double a = unif() + 1e-12, b = unif(); bias += (float)(s.noise * std::sqrt(-2 * std::log(a)) * std::cos(6.283185307 * b)); }
                if (col == 4 && g.mask[4] == 0 && g.turn >= s.open5_push_turn) o.zero_bonus += s.open5_push;
                if (cat == MAXI) o.hit_bonus += s.maxi_bonus;
                auto after = [&](int u2, float& Ra, float& sda) {
                    float xn[FPC];
                    col_features(nm, u2, B.value(col, nm, u2), xn);
                    Ra = use_net ? s.trust * net->after(mt, col, xn) : 0;
                    sda = need_sd ? sd_from_raw(spread->after(st, col, xn)) : 1;
                    if (need_sd && s.target_mode) sda = sd_base + s.sd_trust * (sda - sd_base);
                };
                if (cat < NUPPER) {
                    int last = -1; float Ra = 0, sda = 1;
                    for (int n = 0; n <= 6; ++n) {
                        int sc = n * (cat + 1), u2 = std::min(BONUS_AT, u + sc);
                        if (u2 != last) { after(u2, Ra, sda); last = u2; }
                        float v = w * (sc + ((u < BONUS_AT && u2 >= BONUS_AT) ? cfg.bonus : 0) + B.value(col, nm, u2) - cur) + Ra + bias;
                        if (need_sd && s.kappa != 0) v += s.kappa * sda;
                        if ((col == 3 || col == 4) && n >= 1 && n < s.forced_min) v = NEG;
                        o.tab[n] = v; o.sdt[n] = sda;
                    }
                    o.base = 0;
                } else {
                    float Ra, sda; after(u, Ra, sda);
                    o.base = w * (B.value(col, nm, u) - cur) + Ra + bias + ((need_sd && s.kappa != 0) ? s.kappa * sda : 0);
                    o.sd = sda;
                    for (int n = 0; n <= 6; ++n) { o.tab[n] = 0; o.sdt[n] = sda; }
                }
                (col == 5 ? P.six : P.late).push_back(o);
            }
    }
    // value of placing roll r with option o (points; a probability in target mode)
    float gain(const Plan& P, const Opt& o, int r) const {
        bool up = o.cat < NUPPER;
        int n = up ? T.cnt[ROLL0 + r][o.cat] : 0;
        float lin = up ? o.tab[n] : T.cfg.weight[o.col] * T.lows[o.cat - NUPPER][r] + o.base;
        if (lin < NEG / 2) return P.s->target_mode ? -10.0f : NEG;
        lin += T.sc[r][o.cat] == 0 ? o.zero_bonus : o.hit_bonus;
        // Target mode: chance of reaching the target, plus expected points as a small tie-breaker
        // (1e-5 per point), so that play stays sensible when the chance is near 0% or 100% for all options.
        if (P.s->target_mode) return Phi((P.C + lin - P.s->target) / (up ? o.sdt[n] : o.sd)) + 1e-5f * lin;
        return lin;
    }
    const Opt* best(const Plan& P, const std::vector<Opt>& opts, int r) const {
        const Opt* b = nullptr; float bv = -3e38f;
        for (const Opt& o : opts) { float v = gain(P, o, r); if (v > bv) { bv = v; b = &o; } }
        return b;
    }
    const Opt* pick_late(const Plan& P, int r) const {
        const Opt* b = nullptr; float bv = -3e38f;
        for (int pass = 0; pass < 2 && !b; ++pass)
            for (const Opt& o : P.late) {
                if (pass == 0 && P.hold5 && o.col == 4 && T.sc[r][o.cat] == 0) continue;
                float v = gain(P, o, r); if (v > bv) { bv = v; b = &o; }
            }
        return b;
    }
    const Opt* pick(const Plan& P, int r, bool all_six) const {
        const Strategy& s = *P.s;
        if (all_six && s.c6_rule_n > 0 && P.turn >= s.c6_rule_turn) {   // column 6 upper-section rule
            const Opt* b = nullptr; float bv = -3e38f;
            for (const Opt& o : P.six)
                if (o.cat < NUPPER && T.cnt[ROLL0 + r][o.cat] >= s.c6_rule_n) { float v = gain(P, o, r); if (v > bv) { bv = v; b = &o; } }
            if (b) return b;
        }
        const Opt* ol = pick_late(P, r); const Opt* o6 = all_six ? best(P, P.six, r) : nullptr;
        if (!ol) return o6; if (!o6) return ol;
        return gain(P, *o6, r) > gain(P, *ol, r) ? o6 : ol;
    }
    // Full plan for a turn: placement values and the value of every keep before throws 2 and 3.
    // E2[k] / E3[k]: value of keeping k before throw 2 / 3; k = 0 (keep nothing) = throw all six.
    void plan(const Game& g, Rng& rng, const Strategy& s, Plan& P) const {
        build(g, rng, s, P);
        for (int r = 0; r < NROLL; ++r) {
            const Opt* o = pick_late(P, r); P.t_any[r] = o ? gain(P, *o, r) : NEG;
            const Opt* o6 = best(P, P.six, r); P.t_all[r] = std::max(P.t_any[r], o6 ? gain(P, *o6, r) : NEG);
        }
        float B3[NKEEP + 1], W2[NROLL];
        std::copy(P.t_any, P.t_any + NROLL, P.E3 + ROLL0); propagate(T, P.E3); P.E3[0] = expect(T, P.t_all);
        best_keep(T, P.E3, B3);
        for (int r = 0; r < NROLL; ++r) W2[r] = std::max(B3[ROLL0 + r], P.t_all[r]);
        std::copy(B3 + ROLL0, B3 + NKEEP, P.E2 + ROLL0); propagate(T, P.E2); P.E2[0] = expect(T, W2);
    }
    int best_keep_of(int r, const float* E) const {
        const uint8_t* c = T.cnt[ROLL0 + r]; uint8_t k[6]; int bi = 0; float bv = -3e38f;
        for (k[0] = 0; k[0] <= c[0]; ++k[0]) for (k[1] = 0; k[1] <= c[1]; ++k[1]) for (k[2] = 0; k[2] <= c[2]; ++k[2])
        for (k[3] = 0; k[3] <= c[3]; ++k[3]) for (k[4] = 0; k[4] <= c[4]; ++k[4]) for (k[5] = 0; k[5] <= c[5]; ++k[5]) {
            int i = T.index[Tables::code(k)]; if (E[i] > bv) { bv = E[i]; bi = i; }
        }
        return bi;
    }
    TurnInfo play_turn(Game& g, Rng& rng, const Strategy& s) const {
        Plan P; plan(g, rng, s, P);
        auto finish = [&](int r, bool all_six, int th) -> TurnInfo {
            const Opt* o = pick(P, r, all_six);
            int before = g.pts[o->col];
            g.place(o->col, o->cat, r, T);
            return {th, o->col == 5 && th > 1, o->col, o->cat, r, T.cfg.weight[o->col] * (g.pts[o->col] - before)};
        };
        bool all_six = true;
        int r = throw_dice(T, rng, nullptr);
        for (int th = 1; th <= 2; ++th) {
            const float* E = th == 1 ? P.E2 : P.E3;
            float stop = all_six ? P.t_all[r] : P.t_any[r];
            int k = best_keep_of(r, E);
            if (stop >= E[k] || k == ROLL0 + r) return finish(r, all_six, th);
            all_six = (k == 0);
            r = throw_dice(T, rng, T.cnt[k]);
        }
        return finish(r, all_six, 3);
    }
};

}  // namespace p86
