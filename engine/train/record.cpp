#include "record.h"

#include <algorithm>
#include <string>

namespace remora::train {

Record pack(const Position& pos, int score, uint32_t game) {
    Record r{};
    r.occupied = pos.occupied();
    Bitboard castling_rooks = 0;
    if (pos.castling_rights() & WHITE_OO) castling_rooks |= bb(7);
    if (pos.castling_rights() & WHITE_OOO) castling_rooks |= bb(0);
    if (pos.castling_rights() & BLACK_OO) castling_rooks |= bb(63);
    if (pos.castling_rights() & BLACK_OOO) castling_rooks |= bb(56);
    const Square ep_pawn = pos.ep_square() == NO_SQUARE ? NO_SQUARE : pos.ep_square() ^ 8;

    Bitboard squares = r.occupied;
    for (int i = 0; squares; ++i) {
        const Square s = pop_lsb(squares);
        int code = pos.piece_on(s);
        if (castling_rooks & bb(s)) code = Record::CASTLING_ROOK;
        if (s == ep_pawn) code = Record::EP_PAWN;
        r.pieces[i / 2] |= uint8_t(code << (4 * (i & 1)));
    }
    r.score = int16_t(score);
    r.flags = pos.side_to_move();
    r.rule50 = uint8_t(std::min(pos.rule50(), 255));
    r.game = game;
    return r;
}

std::optional<Position> unpack(const Record& record) {
    if (!is_sound(record)) return std::nullopt;
    char board[64] = {};
    std::string castling, ep = "-";
    Bitboard squares = record.occupied;
    for (int i = 0; squares; ++i) {
        const Square s = pop_lsb(squares);
        board[s] = "PNBRQKpnbrqk"[record.piece(i, s)];
        const int code = (record.pieces[i / 2] >> (4 * (i & 1))) & 15;
        if (code == Record::CASTLING_ROOK) castling += s == 0 ? 'Q' : s == 7 ? 'K' : s == 56 ? 'q' : 'k';
        if (code == Record::EP_PAWN) ep = {char('a' + file_of(s)), s < 32 ? '3' : '6'};
    }
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        for (int file = 0; file < 8; ++file) {
            const char c = board[make_square(file, rank)];
            fen += c ? c : '1';
        }
        if (rank) fen += '/';
    }
    fen += record.side_to_move() == WHITE ? " w " : " b ";
    fen += (castling.empty() ? "-" : castling) + ' ' + ep + ' ' + std::to_string(record.rule50) + " 1";
    return Position::from_fen(fen);
}

bool is_sound(const Record& record) {
    if (popcount(record.occupied) > 32 || record.flags > 5) return false;
    int kings[2] = {};
    Bitboard squares = record.occupied;
    for (int i = 0; squares; ++i) {
        const Square s = pop_lsb(squares);
        if (((record.pieces[i / 2] >> (4 * (i & 1))) & 15) > Record::EP_PAWN) return false;
        const Piece p = record.piece(i, s);
        if (type_of(p) == KING) ++kings[color_of(p)];
    }
    return kings[WHITE] == 1 && kings[BLACK] == 1;
}

}  // namespace remora::train
