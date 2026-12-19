# Fitting the estimated-cost table

This folder reproduces the table used by `../treeGenCostTable.cpp`.

| File | Purpose |
|------|---------|
| `nodeserver.cpp` | Exact solver (exhaustive branch and bound, at most 6 guesses per code). For any position it gives the optimal total cost and, for every distinct guess, how many guesses that guess loses against the optimum. |
| `fit_table.py` | Finds a cost table under which the one-step rule plays an optimal strategy, with as few numbers as it can, and rounds it. |

```bash
g++ -O3 -march=native -std=c++17 nodeserver.cpp -o nodeserver
./nodeserver --optimum      # check of the solver: prints 5625 (about 15 s)
python3 fit_table.py        # about 40 s; needs numpy and scipy
```

`fit_table.py` ends with the 47 numbers that are hard-coded in `treeGenCostTable.cpp` and the line

    rounded table: 5625 guesses (4.34028 average), longest game 6, first guess chosen at the root: 1123

## Method

1. The solver supplies the exact optimal cost of a position and the regret of each guess.
2. A reference optimal strategy is chosen as close as possible to what the current table plays on its own: at each position, among the optimal guesses, the one the table scores best.
3. A linear program looks for table values such that at every position of that strategy, and at the root, the reference guess scores lower than every other guess by a margin. All feedback classes share one common cost per class size; a class may deviate from it at a price, and the program minimises the (reweighted) sum of deviations, which keeps the number of per-feedback exceptions small.
4. Steps 2 and 3 are repeated from the new table; the table with the fewest exceptions that really plays 5625 is kept.
5. The numbers are rounded one at a time (two decimals for table entries, three for the tail), re-maximising the margin over the remaining ones after each step. The final margin is 0.03.

The one-step rule is linear in the table (the score of a guess is a sum of table entries), which is what makes step 3 a linear program.

## What to keep in mind

- The optimal strategy is the teacher here. The rule that comes out is one-step when it plays, but it could not have been found without solving the game exactly first. That is feasible for 4 pegs and 6 colours and not for much larger games.
- The table is not unique. Other table sizes and margins give other optimal tables (40 to 51 numbers in the variants tried), which behave differently once the game leaves the positions they were fitted on. This one was picked among them because it did best summed over the forced first guesses 1122, 1234 and 1112 (see the main README).
- `./nodeserver --optimum CODE [MAXGUESSES]` gives the optimum for another first guess or another limit on the game length, e.g. `--optimum 1122` gives 5702 and `--optimum 1123 5` gives 5626.
- The 14-number `--simple` formula was not produced by this folder: it was found by direct local search on the total number of guesses (the same kind of search as the genetic algorithm used for the entropy weights) and then rounded to two decimals.
