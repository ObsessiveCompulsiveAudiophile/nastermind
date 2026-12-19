# Mastermind: Weighted-Entropy Heuristic Implementations

This repository contains three standalone programs that implement a **weighted-entropy heuristic** for the classic *Mastermind* game, achieving an average of **4.3488** guesses for the full game set.

| Program | Purpose | Hardware |
|---------|---------|----------|
| `kernel.cu` | CUDA-accelerated optimiser that computes stage-based weights | NVIDIA GPU |
| `treeGenFixedWeights.cpp` | CPU-based generator using **fixed** weights | any x86-64 CPU |
| `treeGenStageWeights.cpp` | CPU-based generator using **stage-based** weights | any x86-64 CPU |

> See the author’s paper for a full description of the algorithm and benchmarks.

---

## 🚀 Quick start (most users)

Pre-compiled binaries are attached to every [GitHub release](https://github.com/obsessivecompulsiveaudiophile/mastermind/releases/latest):

| Archive | Contents |
|---------|----------|
| `mastermind-windows.zip` | Windows 10/11 64-bit executables (CUDA 12.4, built for compute ≥ 5.2) |
| `mastermind-linux.tar.gz` | Linux x86-64 executables (CUDA 11.8, glibc ≥ 2.35) |

1. Download & extract.
2. Run `mastermind_cuda_windows.exe` (Win) or `mastermind_cuda_linux` (Linux).

---

## 🛠️ Building from source

### Prerequisites

| OS | Required tool-chain | GPU driver |
|--|--|--|
| **Windows** | [CUDA Toolkit **12.4**](https://developer.nvidia.com/cuda-downloads) + Visual Studio 2022 (MSVC 14.4x) | NVIDIA driver ≥ 531 |
| **Linux** | [CUDA Toolkit **11.8**](https://developer.nvidia.com/cuda-11-8-0-download-archive) + GCC 11+ | NVIDIA driver ≥ 470 |

### Clone

```bash
git clone https://github.com/obsessivecompulsiveaudiophile/mastermind.git
cd mastermind

Windows (Visual Studio Developer Prompt)

cmd
:: CUDA program
nvcc -arch=sm_52 -O3 -o mastermind_cuda_windows.exe kernel.cu
Replace -arch=sm_52 with -arch=sm_86 (or your GPU’s compute capability) for maximum performance on newer cards.

:: CPU programs
cl /EHsc /O2 treeGenFixedWeights.cpp   /Fe:treeGenFixedWeights_windows.exe
cl /EHsc /O2 treeGenStageWeights.cpp   /Fe:treeGenStageWeights_windows.exe

Linux

bash
# CUDA program
nvcc -arch=sm_52 -O3 -o mastermind_cuda_linux kernel.cu

# CPU programs
g++ -O3 -std=c++17 treeGenFixedWeights.cpp   -o treeGenFixedWeights_linux
g++ -O3 -std=c++17 treeGenStageWeights.cpp   -o treeGenStageWeights_linux
```

---

## One-step estimated-cost heuristic (`treeGenCostTable.cpp`)

`treeGenCostTable.cpp` is a different **one-step** heuristic. It sees exactly what the weighted entropy sees (the 14 class sizes a guess produces on the remaining codes; no look-ahead, no search, not even the turn number) but scores it differently:

    score(guess) = sum over the 13 non-winning feedback classes i of COST[i][n_i]      -> play the LOWEST score

`COST[i][m]` is an estimate of the total number of guesses still needed to finish a class of `m` codes that answered feedback `i`: 1 for one code, 3 for two, a small table for 3 to 10 codes, and `m * (b + a * ln m)` above that. Ties go to a still-possible code, then to the lowest index, as in the entropy programs. The first guess is not forced: the rule picks 1123 by itself.

| One-step heuristic | Fitted numbers | Total guesses | Average | Longest game |
|--------------------|---------------:|--------------:|--------:|-------------:|
| Weighted entropy, fixed weights (`treeGenFixedWeights.cpp`) | 14 | 5646 | 4.3565 | 5 |
| Weighted entropy, stage weights (`treeGenStageWeights.cpp`) | 70 | 5636 | 4.3488 | 6 |
| Estimated cost, `--simple` formula | 14 | 5638 | 4.3503 | 6 |
| Estimated cost, table (default) | 47 | **5625** | **4.3403** | 6 |

5625 is the proven optimum for this game (Koyama & Lai, 1993), so the default table plays an optimal strategy. (That optimum needs a sixth guess for a few codes: limited to 5 guesses per game, exact search gives 5626 = 4.3410 after 1123.)

```bash
g++ -O3 -std=c++17 treeGenCostTable.cpp -o treeGenCostTable_linux
./treeGenCostTable_linux                 # all 1296 games with the table
./treeGenCostTable_linux --simple        # the 14-number formula
./treeGenCostTable_linux --quiet --first 1122   # summary only, another first guess
```

### Where the numbers come from, and what that implies

The table is **fitted to this game, with the optimal strategy as teacher**. An exact solver gives the optimal cost of every position; a linear program then looks for table values under which the one-step rule picks an optimal guess at every position it reaches, using as few per-feedback exceptions as it can; finally the values are rounded while keeping a gap of at least 0.03 between the chosen guess and the next-best score. The code is in [`fit/`](fit/) and reproduces the table in about a minute.

So the table is an optimal strategy compressed into a scoring rule. The entropy weights were also tuned on these 1296 games, but by a genetic algorithm that only sees the final score; this table goes one step further and uses the exact solution itself. It shows that a one-step scoring rule *can* play this game optimally. It is not a way to find a good strategy where the optimum is unknown, and it is not a rule derived from first principles. The 14-number `--simple` formula is the fairer like-for-like comparison: it was tuned the way the entropy weights were, by direct search on the total.

Forcing other first guesses, which none of the four heuristics was tuned on, shows the difference between "tuned for the benchmark" and "better in general":

| First guess | Optimum | Entropy, 70 stage weights | Entropy, 14 fixed weights | Cost table | Cost `--simple` |
|-------------|--------:|--------------------------:|--------------------------:|-----------:|----------------:|
| 1123 (benchmark) | 5625 | 5636 | 5646 | **5625** | 5638 |
| 1122 | 5702 | 5746 | 5756 | 5732 | 5743 |
| 1234 | 5673 | 5729 | 5722 | 5716 | 5722 |
| 1112 | 5791 | 5836 | 5824 | 5819 | 5826 |
| 1111 | not computed | 6372 | 6352 | 6395 | 6356 |

Away from 1123 the four are within about 40 guesses of each other over the four other openings together: the table is slightly ahead after 1122, 1234 and 1112 and behind after 1111. There the entropy weights never need more than 6 guesses, while the table needs 7 for some codes after 1111 and the `--simple` formula after 1234 and 1111.

(Optimum: exact search limited to 6 guesses, `fit/nodeserver --optimum CODE`. Entropy columns: the two entropy programs with the first guess forced and the game-length cap raised.)

### Side note: the stage weights can be pushed to 5634

Replacing only the turn-2 weights in `treeGenStageWeights.cpp` (rounded 4.3488 set) by

    { 0.5882, 0.2872, 0.3437, 0.9024, 0.0067, 1.0, 0.7715, 0.5331, 0.7417, 0.664, 0.2713, 0.4356, 0.3047, 1.0 }

gives 5634 guesses (4.3472 average, at most 6). It relies on a very small weight for feedback "0 black 4 white" (0.0067); with that weight at 0.05 the total is 5638, at 0.1 it is 5644.

### `treeGenLookahead.cpp` (a depth search, kept for reference)

This one is **not** a one-step heuristic. It takes the untuned estimate `m * (1 + 0.5 * ln m)` and adds a beam look-ahead: 5629 at depth 2 (beam 40), 5626 at depth 3 (beam 50), 5625 at depth 3 (beam 90). Used one-step, that untuned estimate scores 5678.
