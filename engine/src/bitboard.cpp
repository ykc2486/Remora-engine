#include "bitboard.h"

#include <initializer_list>
#include <utility>
#include <vector>

namespace remora {

namespace tables {
Slider bishop[64];
Slider rook[64];
Bitboard knight[64];
Bitboard king[64];
Bitboard pawn[2][64];
Bitboard between[64][64];
Bitboard line[64][64];
}  // namespace tables

namespace {

using Steps = std::initializer_list<std::pair<int, int>>;
constexpr Steps BISHOP_STEPS = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
constexpr Steps ROOK_STEPS = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
constexpr Steps KNIGHT_STEPS = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
constexpr Steps KING_STEPS = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

Bitboard bishop_storage[5248];
Bitboard rook_storage[102400];

Bitboard walk(Square s, Bitboard occ, Steps steps, bool slide) {
    Bitboard result = 0;
    for (auto [df, dr] : steps) {
        int f = file_of(s) + df, r = rank_of(s) + dr;
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            const Bitboard b = bb(make_square(f, r));
            result |= b;
            if (!slide || (occ & b)) break;
            f += df;
            r += dr;
        }
    }
    return result;
}

#ifndef REMORA_PEXT
uint64_t next_random() {
    static uint64_t x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
}
#endif

void init_slider(Slider* sliders, Bitboard* storage, Steps steps) {
    for (Square s = 0; s < 64; ++s) {
        Slider& sl = sliders[s];
        const Bitboard edges = ((RANK_1 | rank_bb(7)) & ~rank_bb(rank_of(s))) |
                               ((FILE_A | FILE_H) & ~(FILE_A << file_of(s)));
        sl.mask = walk(s, 0, steps, true) & ~edges;
        sl.attacks = storage;
        const size_t size = size_t(1) << popcount(sl.mask);
        storage += size;

        std::vector<Bitboard> occupancy, reference;
        Bitboard subset = 0;
        do {
            occupancy.push_back(subset);
            reference.push_back(walk(s, subset, steps, true));
            subset = (subset - sl.mask) & sl.mask;
        } while (subset);

#ifdef REMORA_PEXT
        for (size_t i = 0; i < size; ++i) sl.attacks[sl.index(occupancy[i])] = reference[i];
#else
        sl.shift = 64 - popcount(sl.mask);
        std::vector<uint32_t> stamp(size, 0);
        for (uint32_t attempt = 1;; ++attempt) {
            sl.magic = next_random() & next_random() & next_random();
            if (popcount((sl.mask * sl.magic) >> 56) < 6) continue;
            size_t i = 0;
            for (; i < size; ++i) {
                const size_t idx = sl.index(occupancy[i]);
                if (stamp[idx] != attempt) {
                    stamp[idx] = attempt;
                    sl.attacks[idx] = reference[i];
                } else if (sl.attacks[idx] != reference[i]) {
                    break;
                }
            }
            if (i == size) break;
        }
#endif
    }
}

const bool initialized = [] {
    init_slider(tables::bishop, bishop_storage, BISHOP_STEPS);
    init_slider(tables::rook, rook_storage, ROOK_STEPS);
    for (Square s = 0; s < 64; ++s) {
        tables::knight[s] = walk(s, 0, KNIGHT_STEPS, false);
        tables::king[s] = walk(s, 0, KING_STEPS, false);
        tables::pawn[WHITE][s] = walk(s, 0, {{-1, 1}, {1, 1}}, false);
        tables::pawn[BLACK][s] = walk(s, 0, {{-1, -1}, {1, -1}}, false);
    }
    for (Square a = 0; a < 64; ++a) {
        for (Square b = 0; b < 64; ++b) {
            if (a == b) continue;
            for (PieceType pt : {BISHOP, ROOK}) {
                if (!(attacks(pt, a, 0) & bb(b))) continue;
                tables::line[a][b] = (attacks(pt, a, 0) & attacks(pt, b, 0)) | bb(a) | bb(b);
                tables::between[a][b] = attacks(pt, a, bb(b)) & attacks(pt, b, bb(a));
            }
        }
    }
    return true;
}();

}  // namespace
}  // namespace remora
