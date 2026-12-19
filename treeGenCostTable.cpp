// Mastermind (4 pegs, 6 colours): ONE-STEP "estimated cost" heuristic.
//
// Like the weighted-entropy programs in this repository, a guess is scored only from
// the partition it induces on the codes that are still possible: the 14 class sizes
// n_i, one per feedback.  There is no look-ahead, no search and no stage (turn) input.
//
// Instead of an entropy, the score is an estimate of how many more guesses the
// remaining codes will need in total:
//
//     score(guess) = sum over the 13 non-winning feedback classes i of  COST[i][n_i]
//
// and the guess with the LOWEST score is played (ties: a still-possible code first,
// then the lowest index - the same tie-break as the entropy programs).
//
// COST[i][m] is the estimated total number of guesses needed to finish a class of m
// codes that answered feedback i:
//     m = 0 -> 0,   m = 1 -> 1,   m = 2 -> 3            (exact values)
//     m = 3..10 -> a common value per size, with 32 per-feedback exceptions
//     m > 10    -> m * (0.879 + 0.730 * ln m), with 5 per-feedback exceptions
// That is 47 fitted numbers in total (8 + 2 + 32 + 5).
//
// The first guess is not forced: the rule picks 1123 by itself.
//
// Result over all 1296 secrets:
//     default table   5625 guesses = 4.34028 average, at most 6   (the proven optimum)
//     --simple        5638 guesses = 4.35031 average, at most 6   (14 numbers only:
//                     COST[i][m] = m * (b_i + 0.62 * ln m) for m >= 3)
// For comparison, weighted entropy: 5636 (70 stage weights), 5646 (14 fixed weights).
//
// Build:  g++ -O3 -std=c++17 treeGenCostTable.cpp -o treeGenCostTable
// Usage:  ./treeGenCostTable [--simple] [--quiet] [--first CODE]
//         --simple       use the 14-number formula instead of the table
//         --quiet        print the summary only
//         --first CODE   force another first guess (e.g. --first 1122)

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// --- CORE GAME CONSTANTS ---
const int S = 1296;
const int NUM_FEEDBACKS = 14;          // { 0,1,2,3,4, 10,11,12,13, 20,21,22, 30, 40 }
const int WIN = 13;                    // feedback index of 4 blacks
const int MAX_GAME_LENGTH = 10;        // safety cap only; the tables below never need more than 6

// --- THE ESTIMATED-COST TABLE (default) ---
const int TABLE_MAX = 10;              // sizes 3..10 are tabulated, larger ones use the tail formula
const double COMMON_COST[TABLE_MAX - 2] = {
    //  m=3    m=4    m=5    m=6    m=7    m=8    m=9   m=10
    5.37,  7.76, 10.50, 13.31, 16.70, 18.80, 20.41, 25.63 };
const double COMMON_TAIL_B = 0.879, COMMON_TAIL_A = 0.730;   // m > 10:  m * (B + A * ln m)

struct CostException { int feedback, size; double cost; };   // feedback as index 0..12
const CostException EXCEPTIONS[] = {
    // 0 black 0 white      0 black 1 white      0 black 2 white      0 black 3 white
    { 0, 3,  6.00 },       { 1, 3,  5.71 },     { 2, 5,  9.80 },     { 3, 4,  7.59 },
    { 0, 5,  9.00 },       { 1, 4,  7.48 },     { 2, 7, 15.33 },     { 3, 5, 11.47 },
                           { 1, 5, 10.04 },     { 2, 9, 22.33 },     { 3, 8, 19.41 },
                           { 1, 8, 17.71 },     { 2, 10, 24.75 },
                           { 1, 9, 20.03 },
    // 1 black 0 white      1 black 1 white      1 black 2 white      1 black 3 white
    { 5, 3,  5.10 },       { 6, 4,  7.39 },     { 7, 3,  5.11 },     { 8, 3,  6.00 },
    { 5, 5, 10.62 },       { 6, 5, 10.34 },     { 7, 4,  7.08 },
    { 5, 8, 17.70 },       { 6, 6, 12.60 },     { 7, 7, 17.80 },
    // 2 black 0 white      2 black 1 white      2 black 2 white      3 black 0 white
    { 9, 3,  5.06 },       { 10, 3,  5.04 },    { 11, 3,  5.98 },    { 12, 3,  5.40 },
    { 9, 5, 11.37 },       { 10, 4,  9.49 },
    { 9, 6, 13.47 },       { 10, 8, 19.38 },
    // (0 black 4 white has no exceptions)
};

struct TailException { int feedback; double b, a; };         // m > 10:  m * (b + a * ln m)
const TailException TAIL_EXCEPTIONS[] = {
    { 1, 2.416, 0.335 },   // 0 black 1 white
    { 3, 0.879, 0.865 },   // 0 black 3 white
    { 6, 0.956, 0.730 },   // 1 black 1 white
    { 7, 0.879, 0.764 },   // 1 black 2 white
};

// --- THE 14-NUMBER VARIANT (--simple):  COST[i][m] = m * (SIMPLE_B[i] + SIMPLE_A * ln m),  m >= 3 ---
const double SIMPLE_A = 0.62;
const double SIMPLE_B[NUM_FEEDBACKS - 1] = {
    1.28, 1.00, 0.89, 1.08, 14.68,   // 0 black, 0..4 white
    0.83, 0.88, 1.05, 1.11,          // 1 black, 0..3 white
    0.93, 1.11, 1.24,                // 2 black, 0..2 white
    1.11 };                          // 3 black, 0 white

// --- DATA ---
static std::array<int, S> valids;                           // the 1296 codes, 1111..6666
static std::vector<unsigned char> feedback_table;           // feedback_table[guess * S + secret]
static double COST[NUM_FEEDBACKS][S + 1];                   // COST[WIN][*] stays 0

struct GameState {
    std::vector<bool> possible_codes;
    int num_possible;
    GameState() : possible_codes(S, true), num_possible(S) {}
};

// --- FORWARD DECLARATIONS ---
std::array<int, S> generateValids();
int calculateFeedbackIndex(int guess_code, int secret_code);
void buildCostTable(bool simple);
double estimatedCost(const int* counts);
int findBestGuess(const GameState& state);
int playGame(int secret_idx, int first_guess_idx, bool quiet);

static inline int feedbackOf(int guess_idx, int secret_idx) { return feedback_table[guess_idx * S + secret_idx]; }

// --- MAIN EXECUTION ---
int main(int argc, char** argv) {
    bool simple = false, quiet = false;
    int first_guess_code = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--simple")) simple = true;
        else if (!std::strcmp(argv[i], "--quiet")) quiet = true;
        else if (!std::strcmp(argv[i], "--first") && i + 1 < argc) first_guess_code = std::atoi(argv[++i]);
        else { std::cerr << "Usage: " << argv[0] << " [--simple] [--quiet] [--first CODE]" << std::endl; return 1; }
    }

    valids = generateValids();
    feedback_table.resize(static_cast<size_t>(S) * S);
    for (int g = 0; g < S; ++g)
        for (int s = 0; s < S; ++s)
            feedback_table[g * S + s] = static_cast<unsigned char>(calculateFeedbackIndex(valids[g], valids[s]));
    buildCostTable(simple);

    // The first guess is chosen by the same rule (it is the same for every game, so compute it once).
    int first_guess_idx = findBestGuess(GameState());
    if (first_guess_code != 0) {
        first_guess_idx = -1;
        for (int i = 0; i < S; ++i) if (valids[i] == first_guess_code) first_guess_idx = i;
        if (first_guess_idx < 0) { std::cerr << "Invalid first guess " << first_guess_code << std::endl; return 1; }
    }

    std::cout << "--- Mastermind Solver: one-step estimated-cost heuristic ("
              << (simple ? "14-number formula" : "cost table") << ") ---" << std::endl;
    std::cout << "Playing all " << S << " games, first guess " << valids[first_guess_idx]
              << (first_guess_code != 0 ? " (forced)" : " (chosen by the rule)") << "..." << std::endl;
    if (!quiet) {
        std::cout << std::string(80, '-') << std::endl;
        std::cout << std::setw(8) << "Secret" << " | " << "Guess Sequence -> Turns" << std::endl;
        std::cout << std::string(80, '-') << std::endl;
    }

    long long total_turns = 0;
    int max_turns = 0, failed = 0;
    std::vector<int> length_histogram(MAX_GAME_LENGTH + 1, 0);
    for (int i = 0; i < S; ++i) {
        int turns = playGame(i, first_guess_idx, quiet);
        if (turns < 0) { failed++; continue; }
        total_turns += turns;
        length_histogram[turns]++;
        if (turns > max_turns) max_turns = turns;
    }

    std::cout << std::string(80, '-') << std::endl;
    std::cout << "All games completed." << std::endl;
    if (failed) std::cout << "FAILED games (not solved within " << MAX_GAME_LENGTH << " guesses): " << failed << std::endl;
    std::cout << "Games by length:";
    for (int t = 1; t <= max_turns; ++t) std::cout << "  " << t << ": " << length_histogram[t];
    std::cout << std::endl;
    std::cout << "Longest game: " << max_turns << " turns." << std::endl;
    std::cout << "Total turns for " << S << " games: " << total_turns << std::endl;
    std::cout << "Final Average Game Length: " << std::fixed << std::setprecision(8)
              << static_cast<double>(total_turns) / S << " turns." << std::endl;
    return failed ? 2 : 0;
}

// --- CORE LOGIC FUNCTIONS ---

void buildCostTable(bool simple) {
    double tail_a[NUM_FEEDBACKS - 1], tail_b[NUM_FEEDBACKS - 1];
    for (int i = 0; i < WIN; ++i) { tail_a[i] = COMMON_TAIL_A; tail_b[i] = COMMON_TAIL_B; }
    for (const TailException& e : TAIL_EXCEPTIONS) { tail_a[e.feedback] = e.a; tail_b[e.feedback] = e.b; }

    for (int i = 0; i < NUM_FEEDBACKS; ++i)
        for (int m = 0; m <= S; ++m) COST[i][m] = 0.0;
    for (int i = 0; i < WIN; ++i) {
        COST[i][1] = 1.0;   // one code left: guess it
        COST[i][2] = 3.0;   // two codes left: 1 + 2 guesses
        for (int m = 3; m <= S; ++m) {
            double ln_m = std::log(static_cast<double>(m));
            if (simple) COST[i][m] = m * (SIMPLE_B[i] + SIMPLE_A * ln_m);
            else if (m <= TABLE_MAX) COST[i][m] = COMMON_COST[m - 3];
            else COST[i][m] = m * (tail_b[i] + tail_a[i] * ln_m);
        }
    }
    if (!simple)
        for (const CostException& e : EXCEPTIONS) COST[e.feedback][e.size] = e.cost;
}

// The whole heuristic: the score of a guess depends on its 14 class sizes and nothing else.
double estimatedCost(const int* counts) {
    double cost = 0.0;
    for (int i = 0; i < WIN; ++i) cost += COST[i][counts[i]];
    return cost;
}

int findBestGuess(const GameState& state) {
    if (state.num_possible == 1) {
        for (int i = 0; i < S; ++i) if (state.possible_codes[i]) return i;
    }

    std::vector<int> candidates;
    for (int i = 0; i < S; ++i) if (state.possible_codes[i]) candidates.push_back(i);

    const double NOT_A_GUESS = 1e18;
    std::vector<double> scores(S, NOT_A_GUESS);
    double min_score = NOT_A_GUESS;
    for (int guess_idx = 0; guess_idx < S; ++guess_idx) {
        int partition_counts[NUM_FEEDBACKS] = { 0 };
        for (int secret_idx : candidates) partition_counts[feedbackOf(guess_idx, secret_idx)]++;

        // A guess that leaves every candidate in the same class tells us nothing: never play it.
        bool useless = false;
        for (int i = 0; i < WIN; ++i) if (partition_counts[i] == state.num_possible) useless = true;
        if (useless) continue;

        scores[guess_idx] = estimatedCost(partition_counts);
        if (scores[guess_idx] < min_score) min_score = scores[guess_idx];
    }

    for (int i = 0; i < S; ++i) if (scores[i] < min_score + 1e-9 && state.possible_codes[i]) return i;
    for (int i = 0; i < S; ++i) if (scores[i] < min_score + 1e-9) return i;
    return -1;
}

int playGame(int secret_idx, int first_guess_idx, bool quiet) {
    GameState state;
    int turn = 1;
    int current_guess_idx = first_guess_idx;

    if (!quiet) std::cout << std::setw(8) << valids[secret_idx] << " | ";

    while (turn <= MAX_GAME_LENGTH) {
        if (!quiet) std::cout << valids[current_guess_idx] << " ";

        if (current_guess_idx == secret_idx) {
            if (!quiet) std::cout << "-> " << turn << std::endl;
            return turn;
        }

        int feedback = feedbackOf(current_guess_idx, secret_idx);
        int possible_count = 0;
        for (int i = 0; i < S; ++i) {
            if (state.possible_codes[i]) {
                if (feedbackOf(current_guess_idx, i) != feedback) state.possible_codes[i] = false;
                else possible_count++;
            }
        }
        state.num_possible = possible_count;

        turn++;
        if (turn > MAX_GAME_LENGTH) break;
        current_guess_idx = findBestGuess(state);
    }

    if (!quiet) std::cout << "-> FAIL" << std::endl;
    return -1;
}

std::array<int, S> generateValids() {
    std::array<int, S> valids_array{};
    int index = 0;
    for (int d1 = 1; d1 <= 6; ++d1)
        for (int d2 = 1; d2 <= 6; ++d2)
            for (int d3 = 1; d3 <= 6; ++d3)
                for (int d4 = 1; d4 <= 6; ++d4)
                    valids_array[index++] = d1 * 1000 + d2 * 100 + d3 * 10 + d4;
    return valids_array;
}

// Same feedback indexing as the other programs: index = p * (11 - p) / 2 + m for p blacks, m whites.
int calculateFeedbackIndex(int guess_code, int secret_code) {
    if (guess_code == secret_code) return WIN;
    int p = 0, m = 0;
    std::array<int, 4> guess_digits, secret_digits;

    for (int i = 3; i >= 0; --i) {
        guess_digits[i] = guess_code % 10;
        secret_digits[i] = secret_code % 10;
        guess_code /= 10;
        secret_code /= 10;
    }

    // First pass: right colour, right place (blacks)
    for (int i = 0; i < 4; ++i) {
        if (guess_digits[i] == secret_digits[i]) {
            p++;
            guess_digits[i] = 0;    // mark as used
            secret_digits[i] = -1;  // mark as used
        }
    }

    // Second pass: right colour, wrong place (whites)
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (guess_digits[i] != 0 && guess_digits[i] == secret_digits[j]) {
                m++;
                secret_digits[j] = -1;
                break;
            }
        }
    }
    return p * (11 - p) / 2 + m;
}
