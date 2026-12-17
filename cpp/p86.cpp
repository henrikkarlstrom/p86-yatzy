// P86 Yatzy dashboard engine. All output is JSON on stdout.
//
//   p86 simulate --tables D --model M [--spread S] --games N --seed S [strategy]
//   p86 match    --tables D --model M [--spread S] --players P --matches N --seed S [--pK.<strategy/policy>]
//   p86 analyze  --tables D --model M --card C --dice 1,2,3,4,5,6 --throw T --allsix 0|1 [strategy]
//   p86 position --tables D --model M --seed S [--turn-min A --turn-max B --throw T] [strategy]
//
// Strategy settings (see Strategy in engine.h): --trust --open5_min --open5_push_turn --open5_push
//   --bias1..--bias6 --c6_rule_n --c6_rule_turn --forced_min --maxi_bonus --kappa --target --sd_trust
// Match policy settings, per player K (1-based), e.g. --p1.trust 0.55 --p1.catchup 1:
//   --pK.catchup 0|1 --pK.cu_from T --pK.cu_deficit D --pK.cu_margin M
//   --pK.cruise 0|1 --pK.cr_trigger maxi|lead|either --pK.cr_lead L --pK.cr_kappa K
// Card format: six columns separated by ';', 20 cells each separated by ',', 'x' = empty,
// in card order (Ones .. Maxi Yatzy).
#include "engine.h"
#include <cstdarg>
#include <map>
#include <mutex>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace p86;

typedef std::map<std::string, std::string> Args;
static std::string get(const Args& a, const std::string& k, const std::string& d = "") { auto it = a.find(k); return it == a.end() ? d : it->second; }
static float getf(const Args& a, const std::string& k, float d) { auto it = a.find(k); return it == a.end() ? d : (float)atof(it->second.c_str()); }
static int geti(const Args& a, const std::string& k, int d) { auto it = a.find(k); return it == a.end() ? d : atoi(it->second.c_str()); }
// Output is collected in a string: printed by the program, returned by the library.
thread_local std::string g_out;
static void outf(const char* fmt, ...) {
    va_list ap, ap2; va_start(ap, fmt); va_copy(ap2, ap);
    int n = vsnprintf(nullptr, 0, fmt, ap); va_end(ap);
    size_t old = g_out.size(); g_out.resize(old + n + 1);
    vsnprintf(&g_out[old], n + 1, fmt, ap2); va_end(ap2);
    g_out.resize(old + n);
}
static void fail(const std::string& msg) { throw std::runtime_error(msg); }

static Strategy parse_strategy(const Args& a, const std::string& pre, float default_trust) {
    Strategy s;
    s.trust = getf(a, pre + "trust", default_trust);
    s.open5_min = geti(a, pre + "open5_min", 0);
    s.open5_push_turn = geti(a, pre + "open5_push_turn", 1000);
    s.open5_push = getf(a, pre + "open5_push", 0);
    for (int c = 0; c < NCOL; ++c) s.col_bias[c] = getf(a, pre + "bias" + std::to_string(c + 1), 0);
    s.c6_rule_n = geti(a, pre + "c6_rule_n", 0);
    s.c6_rule_turn = geti(a, pre + "c6_rule_turn", 0);
    s.forced_min = geti(a, pre + "forced_min", 0);
    s.maxi_bonus = getf(a, pre + "maxi_bonus", 0);
    s.kappa = getf(a, pre + "kappa", 0);
    if (a.count(pre + "target")) { s.target_mode = true; s.target = getf(a, pre + "target", 0); }
    s.sd_trust = getf(a, pre + "sd_trust", 0.25f);
    return s;
}

struct Policy {
    Strategy base;
    bool catchup = false; int cu_from = 60; float cu_deficit = 150, cu_margin = 0;
    bool cruise = false; int cr_trigger = 3; float cr_lead = 300, cr_kappa = -0.5f;  // trigger bits: 1 maxi, 2 lead
};
static Policy parse_policy(const Args& a, const std::string& pre, float default_trust) {
    Policy p; p.base = parse_strategy(a, pre, default_trust);
    p.catchup = geti(a, pre + "catchup", 0) != 0;
    p.cu_from = geti(a, pre + "cu_from", 60); p.cu_deficit = getf(a, pre + "cu_deficit", 150); p.cu_margin = getf(a, pre + "cu_margin", 0);
    p.cruise = geti(a, pre + "cruise", 0) != 0;
    std::string tr = get(a, pre + "cr_trigger", "either");
    p.cr_trigger = tr == "maxi" ? 1 : tr == "lead" ? 2 : 3;
    p.cr_lead = getf(a, pre + "cr_lead", 300); p.cr_kappa = getf(a, pre + "cr_kappa", -0.5f);
    return p;
}

static std::string jarr(const std::vector<double>& v, int prec = 3) {
    std::ostringstream o; o.setf(std::ios::fixed); o.precision(prec); o << "[";
    for (size_t i = 0; i < v.size(); ++i) o << (i ? ", " : "") << v[i];
    o << "]"; return o.str();
}
static std::string jstr(const std::string& s) { return "\"" + s + "\""; }

static bool parse_card(const std::string& card, const Tables& T, Game& g, std::string& err) {
    std::vector<std::string> cols; std::stringstream ss(card); std::string c;
    while (std::getline(ss, c, ';')) cols.push_back(c);
    if (cols.size() != NCOL) { err = "card must have 6 columns"; return false; }
    int filled = 0;
    for (int col = 0; col < NCOL; ++col) {
        std::stringstream cs(cols[col]); std::string v; int k = 0;
        while (std::getline(cs, v, ',')) {
            if (k >= NCAT) { err = "too many cells in column " + std::to_string(col + 1); return false; }
            if (v != "x" && !v.empty()) {
                int s = atoi(v.c_str());
                if (s < 0 || s > 100) { err = "bad score"; return false; }
                g.mask[col] |= 1u << k; g.cell[col][k] = (int8_t)s; g.pts[col] += s; ++filled;
                if (k < NUPPER) g.upper[col] += s;
            }
            ++k;
        }
        if (k != NCAT) { err = "column " + std::to_string(col + 1) + " needs 20 cells"; return false; }
        if (g.upper[col] >= BONUS_AT) { g.pts[col] += T.cfg.bonus; g.bonus[col] = true; }
        g.upper[col] = std::min(g.upper[col], BONUS_AT);
        int n = Game::filled(g.mask[col]);
        for (int i = 0; i < n && (col == 3 || col == 4); ++i) {
            int cat = col == 3 ? T.cfg.card_order[i] : T.cfg.card_order[NCAT - 1 - i];
            if (!(g.mask[col] >> cat & 1)) { err = std::string("column ") + (col == 3 ? "4 must be filled top to bottom" : "5 must be filled bottom to top"); return false; }
        }
    }
    if (filled >= NCOL * NCAT) { err = "the card is full"; return false; }
    g.turn = filled;
    return true;
}
static std::string card_string(const Game& g) {
    std::string s;
    for (int c = 0; c < NCOL; ++c) {
        if (c) s += ";";
        for (int k = 0; k < NCAT; ++k) { if (k) s += ","; s += (g.mask[c] >> k & 1) ? std::to_string(g.cell[c][k]) : "x"; }
    }
    return s;
}
static std::string dice_json(const Tables& T, int r) {
    std::vector<double> d; for (int f = 0; f < 6; ++f) for (int n = 0; n < T.cnt[ROLL0 + r][f]; ++n) d.push_back(f + 1);
    return jarr(d, 0);
}

// ------------------------------------------------------------------ simulate
static void simulate(const Args& a, const Tables& T, const Player& P, float trust) {
    long n = atol(get(a, "--games", "2000").c_str());
    long first = atol(get(a, "--first", "0").c_str());   // game numbers first..first+n-1 (for running in chunks)
    uint64_t seed = strtoull(get(a, "--seed", "1").c_str(), 0, 10);
    Strategy S = parse_strategy(a, "--", trust);
    if (S.needs_spread() && !P.spread) fail("risk and target settings need the spread model (spread.bin)");
    std::vector<double> tot(n), opened(n), maxi5(n), re6(n), thr(n);
    std::vector<std::array<double, NCOL>> raw(n), bon(n);
    std::vector<std::array<double, NCOL * NCAT>> cells(n);
    #pragma omp parallel for schedule(dynamic, 4)
    for (long i = 0; i < n; ++i) {
        Rng rng(seed * 1000003ull + first + i); Game g; int op = -1; double rt = 0, th = 0;
        while (!g.done()) {
            auto ti = P.play_turn(g, rng, S); rt += ti.rethrow6; th += ti.throws;
            if (op < 0 && g.mask[4]) op = g.turn;
        }
        tot[i] = g.total(T.cfg); opened[i] = op; maxi5[i] = g.cell[4][MAXI] > 0; re6[i] = rt; thr[i] = th / 120;
        for (int c = 0; c < NCOL; ++c) { raw[i][c] = g.pts[c]; bon[i][c] = g.bonus[c]; for (int k = 0; k < NCAT; ++k) cells[i][c * NCAT + k] = g.cell[c][k]; }
    }
    auto mean = [&](auto f) { double s = 0; for (long i = 0; i < n; ++i) s += f(i); return s / n; };
    std::vector<double> colraw(NCOL), colbon(NCOL), cm(NCOL * NCAT);
    for (int c = 0; c < NCOL; ++c) { colraw[c] = mean([&](long i) { return raw[i][c]; }); colbon[c] = mean([&](long i) { return bon[i][c]; }); }
    for (int j = 0; j < NCOL * NCAT; ++j) cm[j] = mean([&](long i) { return cells[i][j]; });
    outf("{\"games\": %ld, \"seed\": %llu,\n \"totals\": %s,\n \"col_raw\": %s, \"col_bonus_rate\": %s,\n \"cell_mean\": %s,\n"
           " \"col5_open_turn\": %.3f, \"col5_maxi_rate\": %.4f, \"col6_after_rethrow\": %.3f, \"throws_per_turn\": %.4f",
           n, (unsigned long long)seed, jarr(tot, 0).c_str(), jarr(colraw).c_str(), jarr(colbon, 4).c_str(), jarr(cm).c_str(),
           mean([&](long i) { return opened[i]; }), mean([&](long i) { return maxi5[i]; }), mean([&](long i) { return re6[i]; }), mean([&](long i) { return thr[i]; }));
    if (S.target_mode) outf(",\n \"target\": %.1f, \"p_target\": %.4f", S.target, mean([&](long i) { return tot[i] >= S.target ? 1.0 : 0.0; }));
    outf("}\n");
}

// ------------------------------------------------------------------ match
static void match(const Args& a, const Tables& T, const Player& P, float trust) {
    int np = geti(a, "--players", 4);
    if (np < 2 || np > 6) fail("players must be 2-6");
    long n = atol(get(a, "--matches", "2000").c_str());
    long first = atol(get(a, "--first", "0").c_str());
    uint64_t seed = strtoull(get(a, "--seed", "1").c_str(), 0, 10);
    std::vector<Policy> pol;
    for (int p = 0; p < np; ++p) {
        pol.push_back(parse_policy(a, "--p" + std::to_string(p + 1) + ".", trust));
        if ((pol[p].base.needs_spread() || pol[p].catchup || pol[p].cruise) && !P.spread)
            fail("catch-up, cruising, risk and target settings need the spread model (spread.bin)");
    }
    std::vector<std::vector<double>> win(np, std::vector<double>(n)), tot(np, std::vector<double>(n)),
        cu(np, std::vector<double>(n)), cr(np, std::vector<double>(n));
    #pragma omp parallel for schedule(dynamic, 2)
    for (long m = 0; m < n; ++m) {
        std::vector<Game> g(np); std::vector<Rng> rng;
        for (int p = 0; p < np; ++p) rng.emplace_back(seed * 1000003ull + (first + m) * 7919ull + p);
        std::vector<int> ncu(np, 0), ncr(np, 0);
        for (int t = 0; t < NCOL * NCAT; ++t) {
            std::vector<float> proj(np);
            bool any_mode = false;
            for (int p = 0; p < np; ++p) any_mode |= pol[p].catchup || pol[p].cruise;
            if (any_mode) for (int p = 0; p < np; ++p) proj[p] = P.projection(g[p]);
            for (int p = 0; p < np; ++p) {
                const Policy& q = pol[p];
                Strategy s = q.base;
                if (q.catchup || q.cruise) {
                    float best_other = -1e9; for (int o = 0; o < np; ++o) if (o != p) best_other = std::max(best_other, proj[o]);
                    bool behind = q.catchup && t >= q.cu_from && proj[p] < best_other - q.cu_deficit;
                    bool cruise = q.cruise && (((q.cr_trigger & 1) && g[p].cell[4][MAXI] > 0) || ((q.cr_trigger & 2) && proj[p] - best_other >= q.cr_lead));
                    if (behind) { s.target_mode = true; s.target = best_other + q.cu_margin; s.kappa = 0; ++ncu[p]; }
                    else if (cruise) { s.kappa = q.cr_kappa; s.target_mode = false; ++ncr[p]; }
                }
                P.play_turn(g[p], rng[p], s);
            }
        }
        int best = -1; int nbest = 0;
        for (int p = 0; p < np; ++p) { tot[p][m] = g[p].total(T.cfg); cu[p][m] = ncu[p] / 120.0; cr[p][m] = ncr[p] / 120.0; }
        for (int p = 0; p < np; ++p) if (best < 0 || tot[p][m] > tot[best][m]) best = p;
        for (int p = 0; p < np; ++p) nbest += tot[p][m] == tot[best][m];
        for (int p = 0; p < np; ++p) win[p][m] = tot[p][m] == tot[best][m] ? 1.0 / nbest : 0;
    }
    outf("{\"matches\": %ld, \"players\": [\n", n);
    for (int p = 0; p < np; ++p) {
        double w = 0, mu = 0, v = 0, c1 = 0, c2 = 0;
        for (long m = 0; m < n; ++m) { w += win[p][m]; mu += tot[p][m]; c1 += cu[p][m]; c2 += cr[p][m]; }
        w /= n; mu /= n; for (long m = 0; m < n; ++m) v += (tot[p][m] - mu) * (tot[p][m] - mu);
        outf("  {\"win_rate\": %.5f, \"win_se\": %.5f, \"mean\": %.2f, \"sd\": %.2f, \"catchup_share\": %.4f, \"cruise_share\": %.4f, \"totals\": %s}%s\n",
               w, std::sqrt(w * (1 - w) / n), mu, std::sqrt(v / std::max(1L, n - 1)), c1 / n, c2 / n, jarr(tot[p], 0).c_str(), p + 1 < np ? "," : "");
    }
    outf("]}\n");
}

// ------------------------------------------------------------------ analyze
static void print_analysis(const Tables& T, const Player& P, const Game& g, int r, int th, bool all_six, const Strategy& S) {
    Rng rng(1); Player::Plan PL; P.plan(g, rng, S, PL);
    struct Item { std::string json; float v; };
    std::vector<Item> places, keeps;
    auto add_place = [&](const Player::Opt& o) {
        float v = PL.C + P.gain(PL, o, r);
        if (v < NEG / 2) return;
        char buf[256];
        snprintf(buf, sizeof buf, "{\"col\": %d, \"cat\": %d, \"name\": \"%s\", \"score\": %d, \"value\": %.2f}", o.col + 1, o.cat, CAT_NAME[o.cat], T.sc[r][o.cat], v);
        places.push_back({buf, v});
    };
    for (const auto& o : PL.late) add_place(o);
    if (all_six) for (const auto& o : PL.six) add_place(o);
    if (th < 3) {
        const float* E = th == 1 ? PL.E2 : PL.E3;
        const uint8_t* c = T.cnt[ROLL0 + r]; uint8_t k[6];
        for (k[0] = 0; k[0] <= c[0]; ++k[0]) for (k[1] = 0; k[1] <= c[1]; ++k[1]) for (k[2] = 0; k[2] <= c[2]; ++k[2])
        for (k[3] = 0; k[3] <= c[3]; ++k[3]) for (k[4] = 0; k[4] <= c[4]; ++k[4]) for (k[5] = 0; k[5] <= c[5]; ++k[5]) {
            int i = T.index[Tables::code(k)];
            if (i >= ROLL0) continue;   // keeping all six dice = stopping, covered by placements
            std::vector<double> d; for (int f = 0; f < 6; ++f) for (int m = 0; m < k[f]; ++m) d.push_back(f + 1);
            char buf[256]; snprintf(buf, sizeof buf, "{\"keep\": %s, \"value\": %.2f}", jarr(d, 0).c_str(), PL.C + E[i]);
            keeps.push_back({buf, PL.C + E[i]});
        }
    }
    auto srt = [](std::vector<Item>& v) { std::sort(v.begin(), v.end(), [](const Item& a, const Item& b) { return a.v > b.v; }); };
    srt(places); srt(keeps);
    auto list = [](const std::vector<Item>& v) { std::string s = "["; for (size_t i = 0; i < v.size(); ++i) s += (i ? ",\n  " : "\n  ") + v[i].json; return s + "]"; };
    outf("{\"turn\": %d, \"points\": %d, \"expected_now\": %.2f, \"throw\": %d, \"allsix\": %s, \"dice\": %s, \"card\": %s,\n \"places\": %s,\n \"keeps\": %s}\n",
           g.turn, g.total(T.cfg), PL.C + std::max(places.empty() ? -1e9f : places[0].v - PL.C, keeps.empty() ? -1e9f : keeps[0].v - PL.C),
           th, all_six ? "true" : "false", dice_json(T, r).c_str(), jstr(card_string(g)).c_str(), list(places).c_str(), list(keeps).c_str());
}

static int parse_dice(const Tables& T, const std::string& s) {
    uint8_t c[6] = {0}; int n = 0; std::stringstream ss(s); std::string v;
    while (std::getline(ss, v, ',')) { int d = atoi(v.c_str()); if (d < 1 || d > 6) return -1; c[d - 1]++; ++n; }
    return n == 6 ? T.roll_index(c) : -1;
}

// Tables, column values and networks, loaded once and shared by all calls (read-only afterwards).
static Config make_config(int bonus, int maxi) { Config c; c.bonus = bonus; c.maxi = maxi; return c; }
struct Context {
    Config cfg; Tables T; Baseline B; Model net, spread; bool has_net = false, has_spread = false;
    // The tables in `tables` must have been solved with the same bonus and Maxi Yatzy values.
    Context(const std::string& tables, const std::string& model, const std::string& sp, int bonus, int maxi)
        : cfg(make_config(bonus, maxi)), T(cfg), B(T, tables) {
        if (!model.empty()) { if (!net.load(model)) throw std::runtime_error("cannot load model " + model); has_net = true; }
        if (!sp.empty()) { if (!spread.load(sp)) throw std::runtime_error("cannot load spread model " + sp); has_spread = true; }
    }
};
// Contexts are cached by tables/model/scoring; up to three are kept (e.g. one per scoring scenario).
static std::shared_ptr<Context> get_context(const std::string& t, const std::string& m, const std::string& sp, int bonus, int maxi) {
    static std::mutex mu; static std::vector<std::pair<std::string, std::shared_ptr<Context>>> cache;
    std::lock_guard<std::mutex> lk(mu);
    std::string k = t + "|" + m + "|" + sp + "|" + std::to_string(bonus) + "|" + std::to_string(maxi);
    for (size_t i = 0; i < cache.size(); ++i)
        if (cache[i].first == k) { auto c = cache[i].second; cache.erase(cache.begin() + i); cache.insert(cache.begin(), {k, c}); return c; }
#ifndef P86_CONTEXTS
#define P86_CONTEXTS 3
#endif
    if (cache.size() >= P86_CONTEXTS) cache.pop_back();
    auto c = std::make_shared<Context>(t, m, sp, bonus, maxi);
    cache.insert(cache.begin(), {k, c});
    return c;
}

static void run_command(int argc, char** argv) {
    if (argc < 2) fail("usage: p86 simulate|match|analyze|position|load|pack ...");
    std::string cmd = argv[1];
    Args a; for (int i = 2; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    if (cmd == "pack") {   // full .bin tables -> compact .p86t tables
        for (const char* name : {"free", "col6"}) {
            ColTable t; t.load(get(a, "--tables", "tables"), name);
            if (t.compact) fail("the tables in --tables are already compact");
            t.save_compact(get(a, "--out") + "/" + name + ".p86t");
        }
        outf("{\"ok\": true}\n");
        return;
    }
    auto ctx = get_context(get(a, "--tables", "tables"), get(a, "--model"), get(a, "--spread"), geti(a, "--bonus", 75), geti(a, "--maxi", 100));
    const Tables& T = ctx->T;
    const Model* np = ctx->has_net ? &ctx->net : nullptr;
    const Model* sp = ctx->has_spread ? &ctx->spread : nullptr;
    float trust = np ? getf(a, "--default_trust", 1.0f) : 0.0f;
    Player P(T, ctx->B, np, sp);
    if (cmd == "load") { outf("{\"ok\": true}\n"); return; }   // just load tables and networks
    if (cmd == "simulate") simulate(a, T, P, trust);
    else if (cmd == "match") match(a, T, P, trust);
    else if (cmd == "analyze") {
        Game g; std::string err;
        if (!parse_card(get(a, "--card"), T, g, err)) fail(err);
        int r = parse_dice(T, get(a, "--dice"));
        if (r < 0) fail("dice must be six values 1-6");
        int th = geti(a, "--throw", 1); if (th < 1 || th > 3) fail("throw must be 1, 2 or 3");
        bool all_six = th == 1 || geti(a, "--allsix", 0) != 0;
        Strategy S = parse_strategy(a, "--", trust);
        if (S.needs_spread() && !sp) fail("risk settings need the spread model");
        print_analysis(T, P, g, r, th, all_six, S);
    } else if (cmd == "position") {
        // play a game with the model up to a random turn, then into that turn up to a random throw
        uint64_t seed = strtoull(get(a, "--seed", "1").c_str(), 0, 10);
        Rng rng(seed * 2654435761ull + 17);
        int t0 = geti(a, "--turn-min", 0), t1 = std::min(NCOL * NCAT - 1, geti(a, "--turn-max", NCOL * NCAT - 1));
        int target_turn = t0 + (int)(rng.next() % (uint64_t)std::max(1, t1 - t0 + 1));
        int want_throw = geti(a, "--throw", 0); if (want_throw < 1 || want_throw > 3) want_throw = 1 + (int)(rng.next() % 3);
        Strategy S = parse_strategy(a, "--", trust); S.kappa = 0; S.target_mode = false;
        Game g;
        while (g.turn < target_turn) P.play_turn(g, rng, S);
        Player::Plan PL; P.plan(g, rng, S, PL);
        bool all_six = true; int r = throw_dice(T, rng, nullptr), th = 1;
        while (th < want_throw) {
            const float* E = th == 1 ? PL.E2 : PL.E3;
            float stop = all_six ? PL.t_all[r] : PL.t_any[r];
            int k = P.best_keep_of(r, E);
            if (stop >= E[k] || k == ROLL0 + r) break;   // the model would stop here
            all_six = (k == 0); r = throw_dice(T, rng, T.cnt[k]); ++th;
        }
        print_analysis(T, P, g, r, th, all_six, S);
    } else fail("unknown command " + cmd);
}

static std::string json_escape(const std::string& x) {
    std::string r; for (char c : x) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r;
}
// Runs one command and returns its JSON output; errors become {"error": "..."}.
std::string p86_run(int argc, char** argv) {
    g_out.clear();
    try { run_command(argc, argv); }
    catch (const std::exception& e) { g_out = "{\"error\": \"" + json_escape(e.what()) + "\"}\n"; }
    std::string r; r.swap(g_out); return r;
}

#ifndef P86_LIB
int main(int argc, char** argv) {
    std::string out = p86_run(argc, argv);
    fputs(out.c_str(), stdout);
    return out.rfind("{\"error\"", 0) == 0 ? 2 : 0;
}
#endif
