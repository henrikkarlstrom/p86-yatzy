// P86 Yatzy self-play / evaluation.
//   ./selfplay --tables DIR [--model M.bin] --games N [--seed S] [--out data.bin] [--json stats.json]
//              [--open5 T] [--eps E --noise SIGMA] [--features feats.bin]
// --out      : training records (see Record in engine.h), 120 per game, in game order.
// --json     : summary statistics of the games.
// --features : also dump the feature vector of every record (float32[NFEAT]), for parity checks.
#include "engine.h"
#include <chrono>
#include <map>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace p86;

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
    std::string tables = get("--tables", "tables"), model = get("--model", ""), out = get("--out", ""),
                json = get("--json", ""), featp = get("--features", "");
    long n = atol(get("--games", "1000").c_str());
    uint64_t seed = strtoull(get("--seed", "1").c_str(), 0, 10);
    Config cfg;
    cfg.bonus = atoi(get("--bonus", "75").c_str()); cfg.maxi = atoi(get("--maxi", "100").c_str());
    Tables T(cfg); Baseline B(T, tables);
    Model net; const Model* np = nullptr;
    if (!model.empty()) { if (!net.load(model)) return 1; np = &net; }
    // --model-scale a: use a * R instead of R (a = 0 is the tables-only player)
    if (np) net.scale *= (float)atof(get("--model-scale", "1").c_str());
    if (np && a.count("--selftest")) {
        // fast afterstate evaluation must equal full evaluation of the afterstate
        Rng rng(5); double worst = 0; int n_checked = 0;
        for (int game = 0; game < 20; ++game) {
            Game g;
            while (!g.done()) {
                float xb[NFEAT]; state_features(B, g, g.turn + 1, xb); Model::Turn mt; net.prepare(xb, mt);
                int r = throw_dice(T, rng, nullptr);
                std::vector<std::pair<int, int>> opts;
                for (int c = 0; c < NCOL; ++c) for (int k = 0; k < NCAT; ++k) if (g.legal(c, k, true, cfg)) opts.push_back({c, k});
                for (auto [c, k] : opts) {
                    Game h = g; h.place(c, k, r, T); h.turn = g.turn + 1;
                    float xa[NFEAT]; state_features(B, h, g.turn + 1, xa);
                    double d = std::fabs(net.after(mt, c, xa + c * FPC) - net.eval(xa));
                    worst = std::max(worst, d); ++n_checked;
                }
                auto o = opts[rng.next() % opts.size()]; g.place(o.first, o.second, r, T);
            }
        }
        printf("afterstate check: %d states, max diff %.2e\n", n_checked, worst);
        return worst < 1e-2 ? 0 : 1;
    }
    Player P(T, B, np);
    Strategy S;   // the model's own scale (--model-scale) is applied to the network itself
    S.open5_min = atoi(get("--open5", "0").c_str());
    S.eps = atof(get("--eps", "0").c_str()); S.noise = atof(get("--noise", "0").c_str());

    std::vector<Record> recs(out.empty() && featp.empty() ? 0 : (size_t)n * 120);
    std::vector<int> totals(n), opened(n);
    std::vector<std::array<int, NCOL>> pts(n);
    std::vector<std::array<bool, NCOL>> bon(n);
    std::vector<std::array<std::array<int8_t, NCAT>, NCOL>> cells(n);
    std::vector<double> throws(n), re6(n), pred0(n);
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 4)
    for (long i = 0; i < n; ++i) {
        Rng rng(seed * 1000003ull + i); Game g; int op = -1; double th = 0, rt = 0;
        pred0[i] = P.R(g, 0);
        while (!g.done()) {
            Record* rec = recs.empty() ? nullptr : &recs[(size_t)i * 120 + g.turn];
            if (rec) {
                float x[NFEAT];
                state_features(B, g, g.turn, x, rec->vcol);
                for (int c = 0; c < NCOL; ++c) { rec->mask[c] = g.mask[c]; rec->upper[c] = (uint8_t)g.upper[c]; }
                rec->turn = (uint8_t)g.turn; rec->col = 0;
                rec->pred = np ? net.eval(x) : 0;
            }
            auto ti = P.play_turn(g, rng, S);
            if (rec) { rec->reward = (float)ti.points; rec->col = (uint8_t)ti.col; }
            th += ti.throws; rt += ti.rethrow6;
            if (op < 0 && g.mask[4]) op = g.turn;
        }
        totals[i] = g.total(cfg); opened[i] = op; throws[i] = th; re6[i] = rt;
        for (int c = 0; c < NCOL; ++c) { pts[i][c] = g.pts[c]; bon[i][c] = g.bonus[c]; for (int k = 0; k < NCAT; ++k) cells[i][c][k] = g.cell[c][k]; }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!out.empty()) {
        FILE* f = fopen(out.c_str(), "wb");
        if (!f || fwrite(recs.data(), sizeof(Record), recs.size(), f) != recs.size()) { fprintf(stderr, "write failed\n"); return 1; }
        fclose(f);
    }
    if (!featp.empty()) {
        FILE* f = fopen(featp.c_str(), "wb");
        for (const Record& r : recs) {
            Game g; for (int c = 0; c < NCOL; ++c) { g.mask[c] = r.mask[c]; g.upper[c] = r.upper[c]; }
            float x[NFEAT]; state_features(B, g, r.turn, x); fwrite(x, sizeof(float), NFEAT, f);
        }
        fclose(f);
    }
    // ---- statistics
    std::vector<int> s = totals; std::sort(s.begin(), s.end());
    double m = 0, v = 0; for (int t : s) m += t; m /= n; for (int t : s) v += (t - m) * (t - m); double sd = std::sqrt(v / std::max(1L, n - 1));
    auto mean = [&](auto f) { double t = 0; for (long i = 0; i < n; ++i) t += f(i); return t / n; };
    std::string J = "{\n";
    char buf[256];
    auto add = [&](const char* k, double x, bool last = false) { snprintf(buf, sizeof buf, "  \"%s\": %.4f%s\n", k, x, last ? "" : ","); J += buf; };
    add("games", n); add("mean", m); add("sd", sd); add("se", sd / std::sqrt((double)n));
    add("p05", s[n / 20]); add("p25", s[n / 4]); add("p50", s[n / 2]); add("p75", s[3 * n / 4]); add("p95", s[n - 1 - n / 20]);
    add("throws_per_turn", mean([&](long i) { return throws[i] / 120; }));
    add("col6_after_rethrow", mean([&](long i) { return re6[i]; }));
    add("col5_open_turn", mean([&](long i) { return (double)opened[i]; }));
    add("col5_maxi_rate", mean([&](long i) { return cells[i][4][MAXI] > 0 ? 1.0 : 0.0; }));
    add("pred_R_start", mean([&](long i) { return pred0[i]; }));
    add("open5", S.open5_min); add("seconds", secs); add("games_per_sec", n / secs);
    auto arr = [&](const char* k, auto f, int len, bool last = false) {
        J += std::string("  \"") + k + "\": [";
        for (int c = 0; c < len; ++c) { snprintf(buf, sizeof buf, "%s%.4f", c ? ", " : "", f(c)); J += buf; }
        J += last ? "]\n" : "],\n";
    };
    arr("col_raw", [&](int c) { return mean([&](long i) { return (double)pts[i][c]; }); }, NCOL);
    arr("col_bonus_rate", [&](int c) { return mean([&](long i) { return bon[i][c] ? 1.0 : 0.0; }); }, NCOL);
    arr("col5_open_hist", [&](int b) { return mean([&](long i) { return opened[i] / 10 == b ? 1.0 : 0.0; }); }, 12);
    J += "  \"cell_mean\": [\n";
    for (int c = 0; c < NCOL; ++c) {
        J += "    [";
        for (int k = 0; k < NCAT; ++k) { snprintf(buf, sizeof buf, "%s%.3f", k ? ", " : "", mean([&](long i) { return (double)cells[i][c][k]; })); J += buf; }
        J += c + 1 < NCOL ? "],\n" : "]\n";
    }
    J += "  ]\n}\n";
    if (!json.empty()) { FILE* f = fopen(json.c_str(), "w"); fputs(J.c_str(), f); fclose(f); }
    fprintf(stderr, "%ld games, mean %.1f (s.e. %.1f), %.1f games/s\n", n, m, sd / std::sqrt((double)n), n / secs);
    return 0;
}
