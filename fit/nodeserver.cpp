// Exact node tables for Mastermind (4 pegs, 6 colours), used by fit_table.py.
//
// A "node" is a set of still-possible codes plus the number D of guesses that may still
// be used.  For a node this program computes, by exhaustive branch and bound,
//   * C*  : the minimum total number of guesses needed to find every code of the set
//           (summed over the codes, each found within D guesses);
//   * for every distinct guess (distinct = different vector of the 14 class sizes) its
//           regret Q(guess) - C*, where Q(guess) is the best total achievable when that
//           guess is played first.  Regrets are capped at REGRET_CAP.
//
// It runs as a server.  Each stdin line "D n c_1 ... c_n" (codes as indices 0..1295)
// makes sure the file <dir>/<hash>_<D>.bin exists and answers "<hash> <k> <C*>".
// File layout:  int32 n, D, k, C*;  k records { int16 guess, int16 regret, uint16 sizes[14] };
//               int16 codes[n].
//
// Check:  ./nodeserver --optimum [CODE [MAXGUESSES]]   solves the whole game after first
//         guess CODE (default 1123) with at most MAXGUESSES (default 6) guesses per code and
//         prints the optimal total; the defaults must give 5625, the optimum of Koyama & Lai.
//
// Build:  g++ -O3 -march=native -std=c++17 nodeserver.cpp -o nodeserver
// Usage:  ./nodeserver <node directory> [<output file for the feedback table and hash keys>]
#include <bits/stdc++.h>
#include <sys/stat.h>
using namespace std;
const int S = 1296, F = 14, WIN = 13; // codes, feedback classes, index of "4 black"
static uint8_t fb[S][S];              // fb[guess][secret]: feedback index
static int codes[S];                  // 1111 .. 6666
static uint64_t ZOB[S];               // random key per code; a set of codes hashes to the XOR of its keys
static uint64_t DK[16];               // random key per number of guesses left
static int Ltab[S + 2];               // Ltab[m]: lower bound on the total cost of any set of m codes
const int INF = 1000000;

// Feedback index p * (11 - p) / 2 + m for p blacks and m whites, as in the treeGen programs.
static int fbi(int g, int s) {
    if (g == s) return 13;
    int a[4], b[4], p = 0, m = 0;
    for (int i = 3; i >= 0; --i) {
        a[i] = g % 10;
        b[i] = s % 10;
        g /= 10;
        s /= 10;
    }
    for (int i = 0; i < 4; i++)
        if (a[i] == b[i]) {
            p++;
            a[i] = 0;
            b[i] = -1;
        }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            if (a[i] != 0 && a[i] == b[j]) {
                m++;
                b[j] = -1;
                break;
            }
    return (p * (11 - p)) / 2 + m;
}
static void initCommon() {
    int k = 0;
    for (int a = 1; a <= 6; a++)
        for (int b = 1; b <= 6; b++)
            for (int c = 1; c <= 6; c++)
                for (int d = 1; d <= 6; d++) codes[k++] = a * 1000 + b * 100 + c * 10 + d;
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) fb[i][j] = fbi(codes[i], codes[j]);
    mt19937_64 r(987654321);
    for (int i = 0; i < S; i++) ZOB[i] = r();
    for (int i = 0; i < 16; i++) DK[i] = r();
    // Lower bound: the guess is one of the m codes and the other m-1 split in the best possible
    // way into at most 13 classes, each of which again costs at least its own lower bound.
    static int g[14][S + 2];
    for (int k2 = 0; k2 < 14; k2++)
        for (int r2 = 0; r2 <= S; r2++) g[k2][r2] = INF;
    for (int k2 = 0; k2 < 14; k2++) g[k2][0] = 0;
    Ltab[0] = 0;
    Ltab[1] = 1;
    // g[k][r]: cheapest way (by this bound) to put r codes into at most k classes
    for (int m = 1; m <= S; m++) { // L[m] known -> compute g[k][m]
        for (int k2 = 1; k2 <= 13; k2++) {
            int best = g[k2 - 1][m];
            for (int x = 1; x <= m; x++) {
                int v = Ltab[x] + g[k2 - 1][m - x];
                if (v < best) best = v;
            }
            g[k2][m] = best;
        }
        if (m + 1 <= S + 1) Ltab[m + 1] = (m + 1) + g[13][m];
    }
}
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Transposition table: (set of codes, guesses left) -> exact cost, or a proven lower bound.
struct Memo {
    struct E {
        uint64_t key;
        int32_t val;
        int32_t exact;
    };
    vector<E> tab;
    uint64_t mask;
    Memo(int bits = 24) {
        tab.assign(1ULL << bits, E{0, 0, 0});
        mask = (1ULL << bits) - 1;
    }
    E *find(uint64_t k) {
        uint64_t i = mix64(k) & mask;
        for (int p = 0; p < 4; p++) {
            E &e = tab[(i + p) & mask];
            if (e.key == k) return &e;
        }
        return nullptr;
    }
    void put(uint64_t k, int val, int exact) {
        uint64_t i = mix64(k) & mask;
        E *slot = nullptr;
        for (int p = 0; p < 4; p++) {
            E &e = tab[(i + p) & mask];
            if (e.key == k) {
                slot = &e;
                break;
            }
            if (e.key == 0 && !slot) { slot = &e; }
        }
        if (!slot) slot = &tab[(i + (k >> 60) % 4) & mask];
        if (slot->key == k) {
            if (exact || (!slot->exact && val > slot->val)) {
                slot->val = val;
                slot->exact = exact;
            }
        } else {
            slot->key = k;
            slot->val = val;
            slot->exact = exact;
        }
    }
};
// Exhaustive branch and bound.
// solve(s, n, D, ub, ...) = the minimum total number of guesses needed to find every one of the n
// codes in s, each within D guesses.  If that minimum is >= ub, some lower bound >= ub is returned
// instead (INF when the set cannot be finished within D guesses).  buf is scratch space, h the hash
// of the set.
struct Exact {
    Memo memo;
    long long nodes = 0;
    Exact(int bits = 24) : memo(bits) {}
    int solve(const short *s, int n, int D, int ub, short *buf, uint64_t h, int *bestg = nullptr) {
        if (n == 1) {
            if (bestg) *bestg = s[0];
            return D >= 1 ? 1 : INF;
        }
        if (n == 2) {
            if (bestg) *bestg = s[0];
            return D >= 2 ? 3 : INF;
        }
        if (D <= 1) return INF;
        if (!bestg && Ltab[n] >= ub) return Ltab[n];
        uint64_t key = h ^ DK[D];
        if (!bestg) {
            Memo::E *e = memo.find(key);
            if (e) {
                if (e->exact) return e->val;
                if (e->val >= ub) return e->val;
            }
        }
        nodes++;
        struct Cand {
            int qlb;
            short g;
            short k;
            bool cons;
        };
        Cand cands[S];
        int nc = 0;
        // Candidate guesses with a lower bound on their cost.  With 2 guesses left every remaining
        // class must be a single code; with 3 left no class may exceed 14 codes (13 classes + the guess).
        for (int x = 0; x < S; x++) {
            const uint8_t *row = fb[x];
            int c[F] = {0};
            for (int k = 0; k < n; k++) c[row[s[k]]]++;
            int q = n, kk = 0;
            bool bad = false;
            for (int i = 0; i < WIN; i++) {
                if (c[i]) {
                    if (c[i] == n) {
                        bad = true;
                        break;
                    }
                    kk++;
                    q += Ltab[c[i]];
                    if (D == 2 && c[i] > 1) {
                        bad = true;
                        break;
                    }
                    if (D == 3 && c[i] > 14) {
                        bad = true;
                        break;
                    }
                }
            }
            if (bad) continue;
            if (q < ub || bestg) cands[nc++] = Cand{q, (short)x, (short)kk, c[WIN] > 0};
        }
        sort(cands, cands + nc, [](const Cand &a, const Cand &b) {
            if (a.qlb != b.qlb) return a.qlb < b.qlb;
            if (a.cons != b.cons) return a.cons;
            return a.g < b.g;
        });
        int best = ub;
        int bg = -1;
        unordered_set<uint64_t> seen;
        if (nc > 64) seen.reserve(nc * 2);
        for (int ci = 0; ci < nc; ci++) {
            const Cand &cd = cands[ci];
            if (cd.qlb >= best) break;
            const uint8_t *row = fb[cd.g];
            int cnt[F] = {0};
            for (int k = 0; k < n; k++) cnt[row[s[k]]]++;
            int off[F];
            int o = 0;
            for (int i = 0; i < F; i++) {
                off[i] = o;
                o += cnt[i];
            }
            int pos[F];
            memcpy(pos, off, sizeof pos);
            uint64_t hh[F] = {0};
            for (int k = 0; k < n; k++) {
                int f = row[s[k]];
                buf[pos[f]++] = s[k];
                hh[f] ^= ZOB[s[k]];
            }
            // guesses that split the set into the same classes cost the same: evaluate one of them
            uint64_t sig = cnt[WIN] ? 0x9e3779b97f4a7c15ULL : 0;
            for (int i = 0; i < WIN; i++)
                if (cnt[i]) sig += mix64(hh[i]);
            if (!seen.insert(sig).second) continue;
            int cost = n, rest = cd.qlb - n;
            bool ok = true;
            // solve the classes, largest first, giving up as soon as this guess cannot beat the best
            int order[16], no = 0;
            for (int i = 0; i < WIN; i++)
                if (cnt[i] >= 3) order[no++] = i;
            sort(order, order + no, [&](int a, int b) { return cnt[a] > cnt[b]; });
            for (int i = 0; i < WIN; i++)
                if (cnt[i] && cnt[i] < 3) {
                    cost += Ltab[cnt[i]];
                    rest -= Ltab[cnt[i]];
                }
            for (int q = 0; q < no; q++) {
                int i = order[q];
                rest -= Ltab[cnt[i]];
                int lim = best - cost - rest;
                if (lim <= 0) {
                    ok = false;
                    break;
                }
                int c = solve(buf + off[i], cnt[i], D - 1, lim, buf + n, hh[i]);
                cost += c;
                if (cost + rest >= best) {
                    ok = false;
                    break;
                }
            }
            if (ok && cost < best) {
                best = cost;
                bg = cd.g;
            }
        }
        if (best < ub) {
            memo.put(key, best, 1);
        } else {
            memo.put(key, ub, 0);
        }
        if (bestg) *bestg = bg;
        return best;
    }
};

// ---------------------------------------------------------------------------------------------
// Node tables
// ---------------------------------------------------------------------------------------------
const int REGRET_CAP = 6;

// All distinct class-size vectors of a node, each with the lowest-index guess that produces it.
// Guesses that leave every code in one (non-winning) class are dropped.
struct NodeInfo {
    int k = 0;
    vector<uint16_t> cnt;
    vector<short> rep;
};
static NodeInfo distinctGuesses(const short *s, int n) {
    NodeInfo ni;
    unordered_map<string, int> seen;
    seen.reserve(512);
    for (int x = 0; x < S; x++) {
        const uint8_t *row = fb[x];
        uint16_t c[F] = {0};
        for (int k = 0; k < n; k++) c[row[s[k]]]++;
        bool useless = false;
        for (int i = 0; i < WIN; i++)
            if (c[i] == n) {
                useless = true;
                break;
            }
        if (useless) continue;
        string key((const char *)c, sizeof c);
        if (seen.emplace(key, 1).second) {
            ni.cnt.insert(ni.cnt.end(), c, c + F);
            ni.rep.push_back(x);
            ni.k++;
        }
    }
    return ni;
}

static Exact *ex;
static vector<short> xbuf;

// Best total when guess g is played first on the set s (n codes, D guesses left); returns `limit` if it is >= limit.
static int costOfGuess(const short *s, int n, int D, int g, int limit) {
    const uint8_t *row = fb[g];
    int cnt[F] = {0};
    for (int k = 0; k < n; k++) cnt[row[s[k]]]++;
    short *buf = xbuf.data();
    int off[F];
    int o = 0;
    for (int i = 0; i < F; i++) {
        off[i] = o;
        o += cnt[i];
    }
    int pos[F];
    memcpy(pos, off, sizeof pos);
    uint64_t hh[F] = {0};
    for (int k = 0; k < n; k++) {
        int f = row[s[k]];
        buf[pos[f]++] = s[k];
        hh[f] ^= ZOB[s[k]];
    }
    int cost = n, rest = 0;
    int order[16], no = 0;
    for (int i = 0; i < WIN; i++)
        if (cnt[i]) {
            rest += Ltab[cnt[i]];
            order[no++] = i;
        }
    if (cost + rest >= limit) return limit;
    sort(order, order + no, [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (int q = 0; q < no; q++) {
        int i = order[q];
        rest -= Ltab[cnt[i]];
        int lim = limit - cost - rest;
        if (lim <= 0) return limit;
        int c = ex->solve(buf + off[i], cnt[i], D - 1, lim, buf + n, hh[i]);
        cost += c;
        if (cost + rest >= limit) return limit;
    }
    return cost;
}

int main(int argc, char **argv) {
    initCommon();
    ex = new Exact(25);
    xbuf.resize(S * 24);
    vector<short> sbuf(S * 24);

    if (argc > 1 && string(argv[1]) == "--optimum") {
        int first = 8, maxGuesses = 6; // 8 = 1123
        if (argc > 2) {
            first = -1;
            for (int x = 0; x < S; x++)
                if (codes[x] == atoi(argv[2])) first = x;
            if (first < 0) return 1;
        }
        if (argc > 3) maxGuesses = atoi(argv[3]);
        vector<short> cls[F];
        for (int x = 0; x < S; x++) cls[fb[first][x]].push_back(x);
        long long total = S;
        for (int i = 0; i < WIN; i++) {
            if (cls[i].empty()) continue;
            uint64_t h = 0;
            for (short x : cls[i]) h ^= ZOB[x];
            total += ex->solve(cls[i].data(), cls[i].size(), maxGuesses - 1, INF, sbuf.data(), h);
        }
        if (total >= INF)
            printf("first guess %d: impossible within %d guesses\n", codes[first], maxGuesses);
        else
            printf("optimal total after first guess %d, at most %d guesses: %lld\n", codes[first], maxGuesses, total);
        return 0;
    }

    string dir = argc > 1 ? argv[1] : "nodes";
    mkdir(dir.c_str(), 0755);
    if (argc > 2) {
        FILE *f = fopen(argv[2], "wb");
        fwrite(fb, 1, S * S, f);
        fwrite(ZOB, 8, S, f);
        fclose(f);
    }
    int D, n;
    while (scanf("%d %d", &D, &n) == 2) {
        vector<short> s(n);
        for (int i = 0; i < n; i++) {
            int x;
            if (scanf("%d", &x) != 1) return 1;
            s[i] = x;
        }
        sort(s.begin(), s.end());
        uint64_t h = 0;
        for (short x : s) h ^= ZOB[x];
        char fn[512];
        snprintf(fn, sizeof fn, "%s/%016llx_%d.bin", dir.c_str(), (unsigned long long)h, D);
        FILE *f = fopen(fn, "rb");
        int k = 0, cstar = 0;
        if (f) {
            int32_t hd[4];
            if (fread(hd, 4, 4, f) != 4) return 1;
            k = hd[2];
            cstar = hd[3];
            fclose(f);
        } else {
            NodeInfo ni = distinctGuesses(s.data(), n);
            k = ni.k;
            cstar = ex->solve(s.data(), n, D, INF, sbuf.data(), h);
            f = fopen((string(fn) + ".tmp").c_str(), "wb");
            int32_t hd[4] = {n, D, k, cstar};
            fwrite(hd, 4, 4, f);
            for (int q = 0; q < k; q++) {
                int qq = costOfGuess(s.data(), n, D, ni.rep[q], cstar + REGRET_CAP);
                int16_t e[2] = {(int16_t)ni.rep[q], (int16_t)(qq - cstar)};
                fwrite(e, 2, 2, f);
                fwrite(&ni.cnt[q * F], 2, F, f);
            }
            fwrite(s.data(), 2, n, f);
            fclose(f);
            rename((string(fn) + ".tmp").c_str(), fn);
        }
        printf("%016llx %d %d\n", (unsigned long long)h, k, cstar);
        fflush(stdout);
    }
    return 0;
}
