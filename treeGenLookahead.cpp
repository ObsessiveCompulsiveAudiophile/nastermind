// Mastermind (4 pegs, 6 colours): estimated-cost heuristic with beam lookahead.
//
// Instead of maximising a (weighted) entropy, every guess is scored by an
// estimate of the TOTAL number of guesses still needed for all remaining codes:
//
//     cost(S, g) = |S| + sum over feedback classes P != "4 black" of est(P)
//
// depth 1:  est(P) = f(|P|), with f(1)=1, f(2)=3, f(n)=n*(B + A*ln n)
// depth d:  est(P) = min over the BEAM best depth-1 guesses of cost at depth d-1
//
// Results over all 1296 secrets, first guess 1123 (optimal is 5625 = 4.3403):
//     depth 1            5678  4.3812   (instant)
//     depth 2, beam 40   5629  4.3434   (~1 s)
//     depth 3, beam 50   5626  4.3410   (~30 s)
//     depth 3, beam 90   5625  4.3403   (~90 s, equals the optimum)
// Worst case is 6 guesses in every configuration above.
//
// Build:  g++ -O3 -std=c++17 treeGenLookahead.cpp -o treeGenLookahead
// Usage:  ./treeGenLookahead [depth=3] [beam=50] [A=0.5] [B=1.0] [-v]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

const int S = 1296;            // number of codes
const int F = 14;              // number of feedback classes
const int WIN = 13;            // feedback index of "4 black"
const int FIRST_GUESS = 8;     // 1123
const double EPS = 1e-9;

typedef std::vector<short> Set;

static int codes[S];
static unsigned char fb[S][S]; // fb[guess][secret]
static double f_est[S + 1];    // estimated total cost of a set of size n
static int g_depth = 3, g_beam = 50;
static bool g_verbose = false;
static int length_hist[16];

static int feedbackIndex(int g, int s) {
    if (g == s) return WIN;
    int a[4], b[4], p = 0, m = 0;
    for (int i = 3; i >= 0; --i) { a[i] = g % 10; b[i] = s % 10; g /= 10; s /= 10; }
    for (int i = 0; i < 4; ++i) if (a[i] == b[i]) { p++; a[i] = 0; b[i] = -1; }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (a[i] != 0 && a[i] == b[j]) { m++; b[j] = -1; break; }
    return (p * (11 - p)) / 2 + m; // 0..12, same indexing as the other programs
}

static void init(double A, double B) {
    int k = 0;
    for (int a = 1; a <= 6; ++a) for (int b = 1; b <= 6; ++b)
        for (int c = 1; c <= 6; ++c) for (int d = 1; d <= 6; ++d)
            codes[k++] = a * 1000 + b * 100 + c * 10 + d;
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) fb[i][j] = (unsigned char)feedbackIndex(codes[i], codes[j]);
    f_est[0] = 0; f_est[1] = 1; f_est[2] = 3;
    for (int n = 3; n <= S; ++n) f_est[n] = n * (B + A * std::log((double)n));
}

// Depth-1 cost of every useful guess, cheapest first (candidates win ties).
static void rankGuesses(const Set& s, const std::vector<char>& in, std::vector<std::pair<double, int>>& out) {
    const int n = (int)s.size();
    out.clear();
    for (int g = 0; g < S; ++g) {
        int c[F] = { 0 };
        for (short x : s) c[fb[g][x]]++;
        double v = n;
        bool useless = false;
        for (int i = 0; i < WIN; ++i) { if (c[i] == n) useless = true; v += f_est[c[i]]; }
        if (!useless) out.push_back({ v - (in[g] ? 1e-7 : 0.0), g });
    }
    std::sort(out.begin(), out.end());
}

// Estimated total cost of solving set s with `depth` plies of lookahead.
static double evaluate(const Set& s, int depth, int* best_guess) {
    const int n = (int)s.size();
    if (n <= 2) { if (best_guess) *best_guess = s[0]; return n == 1 ? 1 : 3; }

    std::vector<char> in(S, 0);
    for (short x : s) in[x] = 1;
    std::vector<std::pair<double, int>> cand;
    rankGuesses(s, in, cand);

    // Depth 1, or a candidate that separates every code (provably optimal).
    if (depth <= 1 || (in[cand[0].second] && cand[0].first < 2 * n - 1 + 1e-6)) {
        if (best_guess) *best_guess = cand[0].second;
        return cand[0].first;
    }
    if ((int)cand.size() > g_beam) cand.resize(g_beam);

    double best = 1e18; int bg = -1;
    for (const auto& pr : cand) {
        const int g = pr.second;
        Set part[F];
        for (short x : s) part[fb[g][x]].push_back(x);
        double v = n;
        for (int i = 0; i < WIN && v < best + EPS; ++i)
            if (!part[i].empty()) v += evaluate(part[i], depth - 1, nullptr);
        if (v < best - EPS || (v < best + EPS && in[g] && !in[bg])) { best = v; bg = g; }
    }
    if (best_guess) *best_guess = bg;
    return best;
}

// Builds the strategy tree below s; returns the total number of guesses.
static long long solve(const Set& s, int turn, int forced, const std::string& path) {
    int g = forced;
    if (g < 0) evaluate(s, g_depth, &g);
    Set part[F];
    for (short x : s) part[fb[g][x]].push_back(x);
    const std::string here = path + std::to_string(codes[g]) + " ";
    long long total = (long long)s.size();
    if (!part[WIN].empty()) {
        length_hist[turn]++;
        if (g_verbose) std::printf("%8d | %s-> %d\n", codes[g], here.c_str(), turn);
    }
    for (int i = 0; i < WIN; ++i)
        if (!part[i].empty()) total += solve(part[i], turn + 1, -1, here);
    return total;
}

int main(int argc, char** argv) {
    std::vector<char*> args;
    for (int i = 1; i < argc; ++i) { if (!std::strcmp(argv[i], "-v")) g_verbose = true; else args.push_back(argv[i]); }
    if (args.size() > 0) g_depth = std::atoi(args[0]);
    if (args.size() > 1) g_beam = std::atoi(args[1]);
    const double A = args.size() > 2 ? std::atof(args[2]) : 0.5;
    const double B = args.size() > 3 ? std::atof(args[3]) : 1.0;
    init(A, B);

    Set all(S);
    std::iota(all.begin(), all.end(), (short)0);
    const long long total = solve(all, 1, FIRST_GUESS, "");

    std::printf("depth %d, beam %d, f(n) = n*(%.3f + %.3f*ln n)\n", g_depth, g_beam, B, A);
    std::printf("Total turns for %d games: %lld\n", S, total);
    std::printf("Average game length: %.8f\n", (double)total / S);
    int games = 0;
    for (int t = 1; t < 16; ++t) if (length_hist[t]) { std::printf("  %d turns: %4d games\n", t, length_hist[t]); games += length_hist[t]; }
    std::printf("Games solved: %d\n", games);
    return 0;
}
