// The training data format: a file is nothing but these 32-byte little-endian records, so files can
// be appended to and concatenated.
#pragma once

#include <cstdint>
#include <optional>

#include "../src/position.h"

namespace remora::train {

struct Record {
    // Beyond the twelve pieces, a code can say what a rook or pawn may still do.
    enum Code : uint8_t { CASTLING_ROOK = 12, EP_PAWN = 13 };

    uint64_t occupied;
    uint8_t pieces[16];  // 4-bit codes of the occupied squares from a1 up, low half first
    int16_t score;       // centipawns, side to move
    uint8_t flags;       // bit 0: Black to move; bits 1-2: result for the side to move
    uint8_t rule50;
    uint32_t game;  // random number shared by all positions of a game

    Color side_to_move() const { return Color(flags & 1); }
    int result() const { return flags >> 1; }  // 0 loss, 1 draw, 2 win
    void set_result(int result) { flags = uint8_t((flags & 1) | (result << 1)); }

    // `i` counts the occupied squares from a1 up; `s` is the square itself.
    Piece piece(int i, Square s) const {
        const int code = (pieces[i / 2] >> (4 * (i & 1))) & 15;
        if (code == CASTLING_ROOK) return make_piece(s < 8 ? WHITE : BLACK, ROOK);
        if (code == EP_PAWN) return make_piece(s < 32 ? WHITE : BLACK, PAWN);
        return Piece(code);
    }
};
static_assert(sizeof(Record) == 32);

// The result is left as a loss until set_result().
Record pack(const Position& pos, int score, uint32_t game);

// Everything but the move number, or nothing if the record is damaged.
std::optional<Position> unpack(const Record& record);

// Cheap test that a record is safe to train on.
bool is_sound(const Record& record);

}  // namespace remora::train
