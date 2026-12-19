#!/usr/bin/env python3
"""Fit the estimated-cost table used by ../treeGenCostTable.cpp.

The one-step rule plays the guess with the lowest

    score(guess) = sum over the 13 non-winning feedback classes i of COST[i][class size].

This script looks for a COST table under which that rule plays an optimal strategy
(5625 guesses over the 1296 codes, at most 6 per code), and for the simplest such
table it can find.

Method
  1. ./nodeserver gives, for any position, the exact optimal cost and the regret of
     every distinct guess (exhaustive search, at most 6 guesses per code).
  2. Reference tree: an optimal strategy tree, chosen as close as possible to what the
     current table plays by itself (among the optimal guesses of a position, the one
     the table scores best).
  3. Linear program: table values such that, at every position of the reference tree
     and at the root, the reference guess scores lower than every other guess by a
     margin.  The 13 feedback classes share one common value per class size; a class
     may deviate from it at a price, and the LP minimises the (reweighted) sum of the
     deviations, which drives the number of exceptions down.
  4. Steps 2-3 are repeated from the new table.  The table with the fewest exceptions
     that really plays 5625 (at most 6 guesses) is kept.
  5. The numbers are rounded one at a time (2 decimals for table entries, 3 for the
     tail), re-maximising the margin over the remaining ones after each step.

Parametrisation, per feedback class i: explicit costs for class sizes 3..M (M = 10) and
a tail m * (b + a ln m) for larger classes.  A class of 1 costs 1, a class of 2 costs 3.

Usage:  g++ -O3 -march=native -std=c++17 nodeserver.cpp -o nodeserver
        python3 fit_table.py
Needs numpy and scipy.  The first run builds the node tables in ./nodes; later runs
reuse them.
"""
import os
import struct
import subprocess
import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
S = 1296
CLASSES = 13            # non-winning feedback classes; feedback index 13 is "4 black"
WIN = 13
M = 10                  # class sizes 3..M are tabulated; per class: T[3..M], a, b  -> M numbers
DIM = CLASSES * M
MAX_TURNS = 6
FIRST_GUESS = 8         # index of 1123
ROOT_TYPES = [8, 0, 1, 7, 51]   # 1123 (reference), 1111, 1112, 1122, 1234: the 5 kinds of first guess
OPTIMUM = 5625
MARGIN = 0.05           # score gap required by the LP before rounding
MIN_MARGIN = 0.01       # smallest gap accepted while rounding
ITERATIONS = 10
CLASS_NAMES = ['0 black 0 white', '0 black 1 white', '0 black 2 white', '0 black 3 white', '0 black 4 white',
               '1 black 0 white', '1 black 1 white', '1 black 2 white', '1 black 3 white',
               '2 black 0 white', '2 black 1 white', '2 black 2 white', '3 black 0 white']

# Starting table: average optimal cost of a class of 3..10 codes measured on this game,
# and a log-linear fit of the same averages for larger classes.
START_COST = [5.056172436316134, 7.1440272662305535, 9.259066961899672, 11.453541946630832,
              13.691454233258487, 16.009670259987317, 18.400326036329762, 20.840842598010532]
START_TAIL_A, START_TAIL_B = 0.45398025476094117, 1.0406844637215558

# Bounds.  A class of m codes costs at least 2m-1 and at most m(m+1)/2.
COMMON_TAIL_A = (0.3, 0.8)
COMMON_TAIL_B = (0.8, 1.6)
CLASS_TAIL_A = (0.0, 2.0)
CLASS_TAIL_B = (0.0, 4.0)
MIN_STEP = 1.0          # one more code in a class costs at least this much more


def pos(i, m):
    """index of COST[class i][size m], 3 <= m <= M"""
    return i * M + (m - 3)


def pos_a(i):
    return i * M + (M - 2)


def pos_b(i):
    return i * M + (M - 1)


# ----------------------------------------------------------------------------------------
# Exact game data (client of ./nodeserver)
# ----------------------------------------------------------------------------------------
class Game:
    def __init__(self):
        self.node_dir = os.path.join(HERE, 'nodes')
        table_file = os.path.join(HERE, 'fbzob.bin')
        self.proc = subprocess.Popen([os.path.join(HERE, 'nodeserver'), self.node_dir, table_file],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._ask(2, [0, 1])    # the server has written table_file once it answers
        raw = open(table_file, 'rb').read()
        self.fb = np.frombuffer(raw[:S * S], dtype=np.uint8).reshape(S, S)      # fb[guess][secret]
        self.zobrist = np.frombuffer(raw[S * S:], dtype=np.uint64)
        self.codes = [a * 1000 + b * 100 + c * 10 + d for a in range(1, 7) for b in range(1, 7)
                      for c in range(1, 7) for d in range(1, 7)]
        self._nodes = {}
        self._children = {}

    def _ask(self, depth, members):
        self.proc.stdin.write(f'{depth} {len(members)} ' + ' '.join(map(str, members)) + '\n')
        self.proc.stdin.flush()
        return self.proc.stdout.readline().split()

    def node(self, members, depth):
        """Exact data of the position `members` (code indices) with `depth` guesses left:
        k distinct guesses with representative rep[j], class sizes cnt[j] and regret reg[j]."""
        key = ('%016x' % int(np.bitwise_xor.reduce(self.zobrist[members])), depth)
        nd = self._nodes.get(key)
        if nd is not None:
            return nd
        path = os.path.join(self.node_dir, f'{key[0]}_{depth}.bin')
        if not os.path.exists(path):
            reply = self._ask(depth, members)
            assert reply[0] == key[0], (reply, key)
        raw = open(path, 'rb').read()
        n, depth2, k, cstar = struct.unpack('iiii', raw[:16])
        rec = np.frombuffer(raw[16:16 + 32 * k], dtype=np.int16).reshape(k, 16)
        cnt = rec[:, 2:].astype(np.uint16).astype(int)
        c0, phi = features(cnt)
        nd = dict(key=key, n=n, depth=depth, k=k, cstar=cstar, rep=rec[:, 0].astype(int), reg=rec[:, 1].astype(int),
                  cnt=cnt, members=np.frombuffer(raw[16 + 32 * k:], dtype=np.int16).astype(int), c0=c0, phi=phi)
        nd['winners'] = tie_break_winners(nd)
        self._nodes[key] = nd
        return nd

    def children(self, nd, j):
        """the non-empty, non-winning classes of position nd after its j-th distinct guess"""
        ck = (nd['key'], j)
        out = self._children.get(ck)
        if out is None:
            members = nd['members']
            f = self.fb[nd['rep'][j]][members]
            out = [members[f == i] for i in range(CLASSES) if (f == i).any()]
            self._children[ck] = out
        return out

    def root_children(self):
        f = self.fb[FIRST_GUESS]
        return [np.where(f == i)[0] for i in range(CLASSES) if (f == i).any()]


# ----------------------------------------------------------------------------------------
# The one-step rule as a linear function of the table: score = c0 + phi @ theta
# ----------------------------------------------------------------------------------------
def features(cnt):
    c = cnt[:, :CLASSES]
    c0 = (c == 1).sum(1) * 1.0 + (c == 2).sum(1) * 3.0
    phi = np.zeros((len(c), DIM))
    cf = c.astype(float)
    for i in range(CLASSES):
        ci = c[:, i]
        rows = np.where((ci >= 3) & (ci <= M))[0]
        if len(rows):
            phi[rows, i * M + (ci[rows] - 3)] += 1.0
        big = np.where(ci > M)[0]
        if len(big):
            phi[big, pos_a(i)] += cf[big, i] * np.log(cf[big, i])
            phi[big, pos_b(i)] += cf[big, i]
    return c0, phi


def tie_break_winners(nd):
    """Guesses with identical features always score the same, whatever the table.  Keep one
    per group: the one the tie-break picks (a still-possible code first, then lowest index)."""
    rounded = np.round(np.column_stack([nd['c0'], nd['phi']]), 10)
    groups = {}
    order = []
    for j in range(nd['k']):
        kb = rounded[j].tobytes()
        if kb not in groups:
            groups[kb] = [j]
            order.append(kb)
        else:
            groups[kb].append(j)
    winners = []
    for kb in order:
        grp = groups[kb]
        possible = [j for j in grp if nd['cnt'][j, WIN] > 0]
        winners.append(possible[0] if possible else grp[0])
    return np.array(winners)


def select(theta, nd):
    """the distinct guess the rule plays at position nd"""
    score = nd['c0'] + nd['phi'] @ theta
    near = np.where(score < score.min() + 1e-9)[0]
    possible = near[nd['cnt'][near, WIN] > 0]
    return int(possible[0]) if len(possible) else int(near[0])


def play(game, theta):
    """Play all 1296 games with the rule (first guess 1123).  Returns total guesses, longest game."""
    longest = [1]

    def rec(members, turn):
        n = len(members)
        if n == 1:
            longest[0] = max(longest[0], turn)
            return 1
        if n == 2:
            longest[0] = max(longest[0], turn + 1)
            return 3
        depth = MAX_TURNS + 1 - turn
        if depth < 2:       # cannot finish within MAX_TURNS
            longest[0] = max(longest[0], turn + n - 1)
            return n * (n + 1) // 2 + 2 * n
        nd = game.node(members, depth)
        j = select(theta, nd)
        if nd['cnt'][j, WIN] > 0:
            longest[0] = max(longest[0], turn)
        return n + sum(rec(ch, turn + 1) for ch in game.children(nd, j))

    total = S + sum(rec(ch, 2) for ch in game.root_children())
    return total, longest[0]


def reference_tree(game, theta):
    """An optimal tree: at each position the zero-regret guess that theta scores best."""
    visited = []

    def rec(members, turn):
        n = len(members)
        if n == 1:
            return 1
        if n == 2:
            return 3
        nd = game.node(members, MAX_TURNS + 1 - turn)
        score = nd['c0'] + nd['phi'] @ theta
        optimal = nd['winners'][nd['reg'][nd['winners']] == 0]
        if len(optimal) == 0:
            raise RuntimeError('no optimal guess survives the tie-break at a position')
        j = int(optimal[np.argmin(score[optimal])])
        visited.append((nd, j))
        return n + sum(rec(ch, turn + 1) for ch in game.children(nd, j))

    total = S + sum(rec(ch, 2) for ch in game.root_children())
    assert total == OPTIMUM, total
    return visited


def preference_rows(game, visited):
    """Rows (A, b): A @ theta >= b + margin  <=>  the reference guess beats every other guess by the margin."""
    A, b = [], []
    for nd, j in visited:
        others = nd['winners'][nd['winners'] != j]
        if len(others):
            A.append(nd['phi'][others] - nd['phi'][j])
            b.append(-(nd['c0'][others] - nd['c0'][j]))
    # the root: 1123 must beat the four other kinds of first guess
    cnt = np.array([np.bincount(game.fb[g], minlength=14) for g in ROOT_TYPES])
    c0, phi = features(cnt)
    A.append(phi[1:] - phi[0])
    b.append(-(c0[1:] - c0[0]))
    Ab = np.unique(np.round(np.column_stack([np.vstack(A), np.concatenate(b)]), 9), axis=0)
    return Ab[:, :-1], Ab[:, -1]


def root_choice(game, theta):
    cnt = np.array([np.bincount(game.fb[g], minlength=14) for g in ROOT_TYPES])
    c0, phi = features(cnt)
    return game.codes[ROOT_TYPES[int(np.argmin(c0 + phi @ theta))]]


# ----------------------------------------------------------------------------------------
# Linear programs
# ----------------------------------------------------------------------------------------
class TableLP:
    def __init__(self):
        self.column = np.array([j % M for j in range(DIM)])      # which common value an entry belongs to
        bounds = [None] * DIM
        rows, lower = [], []
        for i in range(CLASSES):
            for m in range(3, M + 1):
                bounds[pos(i, m)] = (2 * m - 1, m * (m + 1) / 2)
            bounds[pos_a(i)] = CLASS_TAIL_A
            bounds[pos_b(i)] = CLASS_TAIL_B
            for m in range(3, M):                                 # costs increase with the class size
                r = np.zeros(DIM)
                r[pos(i, m + 1)] = 1
                r[pos(i, m)] = -1
                rows.append(r)
                lower.append(MIN_STEP)
            r = np.zeros(DIM)                                     # ... and the tail continues above the table
            r[pos_a(i)] = (M + 1) * np.log(M + 1)
            r[pos_b(i)] = M + 1
            r[pos(i, M)] = -1
            rows.append(r)
            lower.append(MIN_STEP)
        self.bounds = bounds
        self.shape_rows = sp.csr_matrix(np.array(rows))
        self.shape_lower = np.array(lower)
        self.common_bounds = [(2 * m - 1, m * (m + 1) / 2) for m in range(3, M + 1)] + [COMMON_TAIL_A, COMMON_TAIL_B]
        self.to_common = sp.csr_matrix((np.ones(DIM), (np.arange(DIM), self.column)), shape=(DIM, M))

    def fewest_exceptions(self, A, b, weights):
        """min sum weights * |theta - common value of its column|  s.t.  A theta >= b + MARGIN and the shape rows.
        Variables: theta (DIM), common (M), deviation (DIM)."""
        As = sp.csr_matrix(A)
        eye = sp.identity(DIM, format='csr')
        zero = lambda r, c: sp.csr_matrix((r, c))
        A_ub = sp.vstack([sp.hstack([-As, zero(A.shape[0], M + DIM)]),
                          sp.hstack([-self.shape_rows, zero(self.shape_rows.shape[0], M + DIM)]),
                          sp.hstack([eye, -self.to_common, -eye]),
                          sp.hstack([-eye, self.to_common, -eye])]).tocsr()
        b_ub = np.concatenate([-(b + MARGIN), -self.shape_lower, np.zeros(2 * DIM)])
        res = linprog(np.concatenate([np.zeros(DIM + M), weights]), A_ub=A_ub, b_ub=b_ub,
                      bounds=self.bounds + self.common_bounds + [(0, None)] * DIM, method='highs')
        if res.status != 0:
            return None, None
        return res.x[:DIM], res.x[DIM + M:]

    def reduced(self, support):
        """Free numbers z = [common values (M), exceptions (K)] and the matrix E with theta = E z."""
        idx = np.where(support)[0]
        cols = [M + int(np.searchsorted(idx, j)) if support[j] else self.column[j] for j in range(DIM)]
        E = sp.csr_matrix((np.ones(DIM), (np.arange(DIM), cols)), shape=(DIM, M + len(idx)))
        return E, list(self.common_bounds) + [self.bounds[j] for j in idx], idx

    def max_margin(self, A, b, support, fixed=None):
        """max t  s.t.  A E z >= b + t and the shape rows; `fixed` pins some of the numbers."""
        E, zbounds, _ = self.reduced(support)
        nz = E.shape[1]
        AE = sp.csr_matrix(A) @ E
        NE = self.shape_rows @ E
        A_ub = sp.vstack([sp.hstack([-AE, sp.csr_matrix(np.ones((A.shape[0], 1)))]),
                          sp.hstack([-NE, sp.csr_matrix((NE.shape[0], 1))])]).tocsr()
        b_ub = np.concatenate([-b, -self.shape_lower])
        zbounds = list(zbounds)
        for k, v in (fixed or {}).items():
            zbounds[k] = (v, v)
        res = linprog(np.concatenate([np.zeros(nz), [-1.0]]), A_ub=A_ub, b_ub=b_ub,
                      bounds=zbounds + [(0, None)], method='highs')
        if res.status != 0:
            return None, -1.0, E
        return res.x[:nz], res.x[nz], E

    def round_numbers(self, A, b, support):
        """Round the free numbers one by one, keeping the margin as large as possible."""
        z, t, E = self.max_margin(A, b, support)
        print(f'largest margin before rounding: {t:.4f} ({len(z)} free numbers)', flush=True)
        _, _, idx = self.reduced(support)
        fixed = {}
        for k in range(len(z)):
            col = k if k < M else self.column[idx[k - M]]
            d = 3 if col >= M - 2 else 2
            step = 10.0 ** (-d)
            for value in (round(z[k], d), round(z[k], d) + step, round(z[k], d) - step, round(z[k], d + 1), round(z[k], d + 2)):
                trial = dict(fixed)
                trial[k] = value
                z2, t2, _ = self.max_margin(A, b, support, fixed=trial)
                if z2 is not None and t2 >= MIN_MARGIN:
                    fixed, z = trial, z2
                    break
            else:
                print('  could not round number', k)
                fixed[k] = z[k]
        _, t, _ = self.max_margin(A, b, support, fixed=fixed)
        print(f'margin after rounding: {t:.4f}', flush=True)
        return E @ np.array([fixed[k] for k in range(len(z))])


# ----------------------------------------------------------------------------------------
def print_table(theta):
    x = theta.reshape(CLASSES, M)
    common = []
    for q in range(M):
        values, counts = np.unique(np.round(x[:, q], 6), return_counts=True)
        common.append(values[np.argmax(counts)])
    print('\ncommon cost for class sizes 3..%d: ' % M + ', '.join(f'{v:.2f}' for v in common[:M - 2]))
    print(f'common tail (size > {M}): m * ({common[M - 1]:.3f} + {common[M - 2]:.3f} * ln m)')
    n_exceptions = 0
    print('exceptions  { feedback index, class size, cost }:')
    for i in range(CLASSES):
        for q in range(M - 2):
            if abs(x[i, q] - common[q]) > 1e-9:
                print(f'    {{ {i:2d}, {q + 3:2d}, {x[i, q]:5.2f} }},   // {CLASS_NAMES[i]}')
                n_exceptions += 1
    print('tail exceptions  { feedback index, b, a }:')
    for i in range(CLASSES):
        da, db = abs(x[i, M - 2] - common[M - 2]) > 1e-9, abs(x[i, M - 1] - common[M - 1]) > 1e-9
        if da or db:
            print(f'    {{ {i:2d}, {x[i, M - 1]:.3f}, {x[i, M - 2]:.3f} }},   // {CLASS_NAMES[i]}')
            n_exceptions += int(da) + int(db)
    print(f'fitted numbers: {M} common + {n_exceptions} exceptions = {M + n_exceptions}')


def main():
    game = Game()
    lp = TableLP()
    theta = np.zeros(DIM)
    for i in range(CLASSES):
        for m in range(3, M + 1):
            theta[pos(i, m)] = START_COST[m - 3]
        theta[pos_a(i)] = START_TAIL_A
        theta[pos_b(i)] = START_TAIL_B
    total, longest = play(game, theta)
    print(f'starting table: {total} guesses, longest game {longest}', flush=True)

    weights = np.ones(DIM)
    best = None
    for it in range(ITERATIONS):
        A, b = preference_rows(game, reference_tree(game, theta))
        x, deviation = lp.fewest_exceptions(A, b, weights)
        if x is None:
            print(f'iteration {it}: LP infeasible')
            break
        n_exceptions = int((deviation > 1e-6).sum())
        total, longest = play(game, x)
        print(f'iteration {it}: {len(b)} constraints, {n_exceptions} exceptions -> {total} guesses, longest game {longest}', flush=True)
        if total == OPTIMUM and longest <= MAX_TURNS and (best is None or n_exceptions < best[0]):
            best = (n_exceptions, deviation > 1e-6, A, b)
        theta = x
        weights = 1.0 / (deviation + 1e-2)
    if best is None:
        sys.exit('no table reached the optimum')

    _, support, A, b = best
    theta = lp.round_numbers(A, b, support)
    total, longest = play(game, theta)
    print_table(theta)
    print(f'\nrounded table: {total} guesses ({total / S:.5f} average), longest game {longest}, '
          f'first guess chosen at the root: {root_choice(game, theta)}')
    np.savetxt(os.path.join(HERE, 'table.txt'), theta.reshape(CLASSES, M), fmt='%.3f')


if __name__ == '__main__':
    main()
