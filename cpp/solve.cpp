// P86 Yatzy column solvers.
//   ./solve [outdir] [--quick] [--full-straight N] [--bonus N]
// Writes: category_stats.csv, forced_col4.csv, forced_col5.csv, free.bin, col6.bin
// free.bin / col6.bin: float32[2^20 * 85], index = mask*85 + upper_total (capped at 84),
//   mask bit i = category i filled (order of enum Cat). Value = expected future raw points.
#include "p86.h"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace p86;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Standalone value table of a free-order column. rerolls=true: normal column (keep any dice).
// rerolls=false: column 6 (only whole six-dice throws count, so the only choice is stop or rethrow all).
static std::vector<float> solve_free(const Tables& T, bool rerolls, const char* label) {
    std::vector<float> V((size_t)(1u << NCAT) * NU, 0.0f);
    std::vector<std::vector<uint32_t>> layer(NCAT + 1);
    for (uint32_t m = 0; m <= FULL_MASK; ++m) layer[__builtin_popcount(m)].push_back(m);
    double t0 = now(); long long evals = 0;
    for (int L = NCAT - 1; L >= 0; --L) {
        const auto& ms = layer[L];
        #pragma omp parallel for schedule(dynamic, 256) reduction(+ : evals)
        for (long long i = 0; i < (long long)ms.size(); ++i) {
            uint32_t mask = ms[i];
            float* row = &V[(size_t)mask * NU];
            int fmax = 0, rem = 0;
            for (int f = 0; f < 6; ++f) (mask >> f & 1 ? fmax : rem) += 6 * (f + 1);
            fmax = std::min(fmax, BONUS_AT);
            auto eval = [&](int u) -> float {
                float term[NROLL];
                std::fill(term, term + NROLL, NEG);
                for (int c = NUPPER; c < NCAT; ++c) if (!(mask >> c & 1)) {
                    float nv = V[(size_t)(mask | 1u << c) * NU + u];
                    const float* ls = T.lows[c - NUPPER];
                    for (int r = 0; r < NROLL; ++r) term[r] = std::max(term[r], ls[r] + nv);
                }
                for (int c = 0; c < NUPPER; ++c) if (!(mask >> c & 1)) {
                    float tab[7];
                    const float* nrow = &V[(size_t)(mask | 1u << c) * NU];
                    for (int n = 0; n <= 6; ++n) {
                        int s = n * (c + 1), u2 = std::min(BONUS_AT, u + s);
                        tab[n] = s + ((u < BONUS_AT && u2 >= BONUS_AT) ? T.cfg.bonus : 0) + nrow[u2];
                    }
                    for (int r = 0; r < NROLL; ++r) term[r] = std::max(term[r], tab[T.cnt[ROLL0 + r][c]]);
                }
                ++evals;
                return rerolls ? turn3(T, term) : stop3(T, term);
            };
            // u < dead_hi: bonus can no longer be reached, value does not depend on u.
            int dead_hi = std::max(0, std::min(BONUS_AT, BONUS_AT - rem));
            if (dead_hi > 0) { float v = eval(0); for (int u = 0; u < dead_hi; ++u) row[u] = v; }
            for (int u = dead_hi; u <= fmax; ++u) row[u] = eval(u);
            for (int u = std::max(fmax + 1, dead_hi); u < NU; ++u) row[u] = row[u - 1];  // unreachable
        }
        fprintf(stderr, "\r[%s] layer %2d done, %lld states, %.0fs   ", label, L, evals, now() - t0);
    }
    fprintf(stderr, "\n");
    return V;
}

static void write_bin(const std::string& path, const std::vector<float>& V) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f || fwrite(V.data(), sizeof(float), V.size(), f) != V.size()) throw std::runtime_error("cannot write " + path);
    fclose(f);
}

static void write_forced(const std::string& path, const Tables& T, const ForcedTable& F) {
    FILE* f = fopen(path.c_str(), "w");
    fprintf(f, "cells_filled,next_category,upper_total,expected_future_points\n");
    // reachable upper totals only
    std::vector<char> reach(NU, 0); reach[0] = 1;
    for (int k = 0; k < NCAT; ++k) {
        int c = F.order[k];
        for (int u = 0; u < NU; ++u) if (reach[u]) fprintf(f, "%d,%s,%d,%.3f\n", k, CAT_NAME[c], u, F.V[k][u]);
        if (c < NUPPER) { std::vector<char> nr(NU, 0); for (int u = 0; u < NU; ++u) if (reach[u]) for (int n = 0; n <= 6; ++n) nr[std::min(BONUS_AT, u + n * (c + 1))] = 1; reach = nr; }
    }
    fclose(f);
    (void)T;
}

int solve_main(int argc, char** argv) {
    Config cfg; std::string out = "tables"; bool quick = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quick") quick = true;
        else if (a == "--full-straight" && i + 1 < argc) cfg.full_straight = atoi(argv[++i]);
        else if (a == "--bonus" && i + 1 < argc) cfg.bonus = atoi(argv[++i]);
        else if (a == "--maxi" && i + 1 < argc) cfg.maxi = atoi(argv[++i]);
        else out = a;
    }
    std::filesystem::create_directories(out);
    Tables T(cfg);

    // --- single-cell statistics
    {
        FILE* f = fopen((out + "/category_stats.csv").c_str(), "w");
        fprintf(f, "category,exp_score_3_throws,p_hit_3_throws,exp_score_six_dice_only,p_hit_six_dice_only,hit_definition\n");
        printf("%-18s %9s %9s %9s %9s\n", "category", "E(normal)", "P(normal)", "E(col 6)", "P(col 6)");
        float term[NROLL], ind[NROLL];
        for (int c = 0; c < NCAT; ++c) {
            for (int r = 0; r < NROLL; ++r) {
                term[r] = T.sc[r][c];
                ind[r] = c < NUPPER ? (T.cnt[ROLL0 + r][c] >= 4) : (T.sc[r][c] > 0);
            }
            float e3 = turn3(T, term), p3 = turn3(T, ind), e1 = stop3(T, term), p1 = stop3(T, ind);
            fprintf(f, "%s,%.3f,%.5f,%.3f,%.5f,%s\n", CAT_NAME[c], e3, p3, e1, p1, c < NUPPER ? "at least four of the face" : "non-zero score");
            printf("%-18s %9.2f %8.2f%% %9.2f %8.2f%%\n", CAT_NAME[c], e3, 100 * p3, e1, 100 * p1);
        }
        fclose(f);
        printf("normal = three throws keeping any dice; col 6 = up to three throws of all six dice.\n"
               "P for upper cells = chance of at least four of the face; E maximises points, P maximises hit chance.\n\n");
    }

    // --- forced columns
    std::array<int, NCAT> rev; for (int k = 0; k < NCAT; ++k) rev[k] = cfg.card_order[NCAT - 1 - k];
    ForcedTable F4 = solve_forced(T, cfg.card_order), F5 = solve_forced(T, rev);
    write_forced(out + "/forced_col4.csv", T, F4);
    write_forced(out + "/forced_col5.csv", T, F5);
    printf("Standalone expected raw score, column 4 (top-down):  %.2f\n", F4.V[0][0]);
    printf("Standalone expected raw score, column 5 (bottom-up): %.2f\n", F5.V[0][0]);
    printf("  column 5 after the Maxi Yatzy cell is settled:     %.2f\n\n", F5.V[1][0]);
    if (quick) return 0;

    // --- free columns
    { auto V = solve_free(T, true, "free 1-3"); printf("Standalone expected raw score, free column (1-3):    %.2f\n", V[0]); write_bin(out + "/free.bin", V); }
    { auto V = solve_free(T, false, "column 6"); printf("Standalone expected raw score, column 6:            %.2f\n", V[0]); write_bin(out + "/col6.bin", V); }
    return 0;
}

#ifndef P86_LIB
int main(int argc, char** argv) {
    try { return solve_main(argc, argv); }
    catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
#endif
