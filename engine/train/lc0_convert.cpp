// Converts Lc0 training positions from standard input and appends them to a record file:
//
//   tar -xOf training-run1-test80-....tar --wildcards '*.gz' | zcat | lc0_convert OUT.bin [SCALE]
#include <cstdio>
#include <cstdlib>
#include <random>

#include "lc0.h"

using namespace remora;
using namespace remora::train;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: lc0_convert OUT.bin [SCALE] < positions\n");
        return 2;
    }
    const float scale = argc == 3 ? std::strtof(argv[2], nullptr) : 1;
    std::FILE* out = std::fopen(argv[1], "ab");
    if (!out || !(scale > 0)) {
        std::fprintf(stderr, "cannot write %s, or bad scale\n", argv[1]);
        return 1;
    }
    constexpr int OPENING = 8;  // the first positions repeat from game to game
    std::random_device seed;
    std::mt19937 rng(seed());
    Lc0Position position;
    uint32_t game = 0;
    float plies_left = -1;
    long read = 0, written = 0, games = 0;
    for (int ply = 0; std::fread(&position, sizeof(position), 1, stdin) == 1; ++read, ++ply) {
        if (!read || position.plies_left > plies_left) {
            game = rng();
            ply = 0;
            ++games;
        }
        plies_left = position.plies_left;
        if (ply < OPENING) continue;
        const auto record = from_lc0(position, game, scale);
        if (record && std::fwrite(&*record, sizeof(Record), 1, out) == 1) ++written;
    }
    const bool ok = std::fclose(out) == 0;
    std::printf("%ld games, %ld positions read, %ld written\n", games, read, written);
    return ok && written ? 0 : 1;
}
