#include "position.h"

#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace remora {

namespace {

constexpr std::string_view PIECE_CHARS = "PNBRQKpnbrqk";

struct Zobrist {
    Key piece[12][64];
    Key castling[16];
    Key ep_file[8];
    Key side;
};

constexpr Zobrist make_zobrist() {
    Zobrist z{};
    uint64_t state = 0x52454D4F5241ULL;
    auto next = [&state] {  // splitmix64
        uint64_t x = (state += 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    for (auto& squares : z.piece)
        for (Key& k : squares) k = next();
    for (Key& k : z.castling) k = next();
    for (Key& k : z.ep_file) k = next();
    z.side = next();
    return z;
}
constexpr Zobrist ZOBRIST = make_zobrist();

// Rights that survive a move from or to each square.
constexpr std::array<uint8_t, 64> CASTLING_KEEP = [] {
    std::array<uint8_t, 64> keep{};
    keep.fill(15);
    keep[0] = 15 & ~WHITE_OOO;
    keep[4] = 15 & ~(WHITE_OO | WHITE_OOO);
    keep[7] = 15 & ~WHITE_OO;
    keep[56] = 15 & ~BLACK_OOO;
    keep[60] = 15 & ~(BLACK_OO | BLACK_OOO);
    keep[63] = 15 & ~BLACK_OO;
    return keep;
}();

constexpr int SEE_VALUE[7] = {100, 320, 330, 500, 950, 0, 0};

std::string square_name(Square s) {
    return {char('a' + file_of(s)), char('1' + rank_of(s))};
}

}  // namespace

std::string Move::uci() const {
    if (!data_) return "0000";
    std::string s = square_name(from()) + square_name(to());
    if (kind() == PROMOTION) s += "nbrq"[promotion() - KNIGHT];
    return s;
}

void Position::put(Piece p, Square s) {
    board_[s] = p;
    by_type_[type_of(p)] |= bb(s);
    by_color_[color_of(p)] |= bb(s);
    const Key k = ZOBRIST.piece[p][s];
    key_ ^= k;
    (type_of(p) == PAWN ? pawn_key_ : nonpawn_key_[color_of(p)]) ^= k;
}

void Position::remove(Square s) {
    const Piece p = board_[s];
    board_[s] = NO_PIECE;
    by_type_[type_of(p)] ^= bb(s);
    by_color_[color_of(p)] ^= bb(s);
    const Key k = ZOBRIST.piece[p][s];
    key_ ^= k;
    (type_of(p) == PAWN ? pawn_key_ : nonpawn_key_[color_of(p)]) ^= k;
}

Position Position::startpos() {
    return *from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

std::optional<Position> Position::from_fen(std::string_view fen) {
    std::istringstream in{std::string(fen)};
    std::string placement, side, castling = "-", ep = "-", rule50 = "0", fullmove = "1";
    if (!(in >> placement >> side)) return std::nullopt;
    in >> castling >> ep >> rule50 >> fullmove;

    Position pos;
    std::memset(pos.board_, NO_PIECE, sizeof(pos.board_));
    int file = 0, rank = 7;
    for (char c : placement) {
        if (c == '/') {
            if (file != 8 || --rank < 0) return std::nullopt;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += c - '0';
        } else {
            const size_t p = PIECE_CHARS.find(c);
            if (p == std::string_view::npos || file > 7) return std::nullopt;
            pos.put(Piece(p), make_square(file++, rank));
        }
        if (file > 8) return std::nullopt;
    }
    if (rank != 0 || file != 8) return std::nullopt;
    if (side != "w" && side != "b") return std::nullopt;
    pos.side_ = side == "w" ? WHITE : BLACK;
    if (pos.side_ == BLACK) pos.key_ ^= ZOBRIST.side;

    for (Color c : {WHITE, BLACK}) {
        if (popcount(pos.pieces(c, KING)) != 1 || popcount(pos.pieces(c)) > 16) return std::nullopt;
    }
    if (pos.pieces(PAWN) & (rank_bb(0) | rank_bb(7))) return std::nullopt;
    if (pos.attacked_by(pos.side_, pos.king_square(~pos.side_), pos.occupied())) return std::nullopt;

    // Drop rights that the piece placement contradicts.
    const auto add_right = [&pos](CastlingRight right, Color c, Square rook) {
        if (pos.piece_on(c == WHITE ? 4 : 60) == make_piece(c, KING) &&
            pos.piece_on(rook) == make_piece(c, ROOK))
            pos.castling_ |= right;
    };
    for (char c : castling) {
        if (c == 'K') add_right(WHITE_OO, WHITE, 7);
        else if (c == 'Q') add_right(WHITE_OOO, WHITE, 0);
        else if (c == 'k') add_right(BLACK_OO, BLACK, 63);
        else if (c == 'q') add_right(BLACK_OOO, BLACK, 56);
        else if (c != '-') return std::nullopt;
    }
    pos.key_ ^= ZOBRIST.castling[pos.castling_];

    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] == (pos.side_ == WHITE ? '6' : '3')) {
        const Square s = make_square(ep[0] - 'a', ep[1] - '1');
        if (pos.piece_on(s) == NO_PIECE && pos.piece_on(s ^ 8) == make_piece(~pos.side_, PAWN)) {
            Bitboard capturers = pawn_attacks(~pos.side_, s) & pos.pieces(pos.side_, PAWN);
            while (capturers) {
                if (pos.ep_capture_is_legal(pos.side_, pop_lsb(capturers), s)) {
                    pos.ep_ = int8_t(s);
                    pos.key_ ^= ZOBRIST.ep_file[file_of(s)];
                    break;
                }
            }
        }
    } else if (ep != "-") {
        return std::nullopt;
    }

    const auto parse_int = [](const std::string& text, int low, int high, int16_t& value) {
        int parsed = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
        if (error != std::errc() || end != text.data() + text.size()) return false;
        value = int16_t(parsed < low ? low : parsed > high ? high : parsed);
        return true;
    };
    if (!parse_int(rule50, 0, 1000, pos.rule50_) || !parse_int(fullmove, 1, 9999, pos.fullmove_))
        return std::nullopt;

    pos.update_check_info();
    if (popcount(pos.checkers_) > 2) return std::nullopt;
    return pos;
}

std::string Position::fen() const {
    std::string out;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const Piece p = board_[make_square(file, rank)];
            if (p == NO_PIECE) {
                ++empty;
                continue;
            }
            if (empty) out += char('0' + empty);
            empty = 0;
            out += PIECE_CHARS[p];
        }
        if (empty) out += char('0' + empty);
        if (rank) out += '/';
    }
    out += side_ == WHITE ? " w " : " b ";
    for (int i = 0; i < 4; ++i)
        if (castling_ & (1 << i)) out += "KQkq"[i];
    if (!castling_) out += '-';
    out += ' ' + (ep_ == NO_SQUARE ? std::string("-") : square_name(ep_));
    return out + ' ' + std::to_string(rule50_) + ' ' + std::to_string(fullmove_);
}

Bitboard Position::attackers_to(Square s, Bitboard occ) const {
    return (pawn_attacks(WHITE, s) & pieces(BLACK, PAWN)) |
           (pawn_attacks(BLACK, s) & pieces(WHITE, PAWN)) |
           (knight_attacks(s) & by_type_[KNIGHT]) |
           (bishop_attacks(s, occ) & pieces(BISHOP, QUEEN)) |
           (rook_attacks(s, occ) & pieces(ROOK, QUEEN)) | (king_attacks(s) & by_type_[KING]);
}

bool Position::attacked_by(Color c, Square s, Bitboard occ) const {
    return (pawn_attacks(~c, s) & pieces(c, PAWN)) || (knight_attacks(s) & pieces(c, KNIGHT)) ||
           (king_attacks(s) & pieces(c, KING)) ||
           (bishop_attacks(s, occ) & by_color_[c] & pieces(BISHOP, QUEEN)) ||
           (rook_attacks(s, occ) & by_color_[c] & pieces(ROOK, QUEEN));
}

void Position::update_check_info() {
    const Color them = ~side_;
    const Square king = king_square(side_);
    const Bitboard occ = occupied();
    checkers_ = attackers_to(king, occ) & by_color_[them];
    pinned_ = 0;
    Bitboard snipers = by_color_[them] & ((bishop_attacks(king, 0) & pieces(BISHOP, QUEEN)) |
                                          (rook_attacks(king, 0) & pieces(ROOK, QUEEN)));
    while (snipers) {
        const Bitboard blockers = between(king, pop_lsb(snipers)) & occ;
        if (blockers && !more_than_one(blockers)) pinned_ |= blockers & by_color_[side_];
    }
}

bool Position::ep_capture_is_legal(Color us, Square from, Square ep) const {
    const Bitboard victim = bb(ep ^ 8);
    const Bitboard occ = (occupied() ^ bb(from) ^ victim) | bb(ep);
    return !(attackers_to(king_square(us), occ) & by_color_[~us] & ~victim);
}

bool Position::castling_is_legal(Square from, Square to) const {
    const Square home = side_ == WHITE ? 4 : 60;
    if (from != home || checkers_) return false;
    const bool short_side = to == home + 2;
    if (!short_side && to != home - 2) return false;
    const int right = (short_side ? WHITE_OO : WHITE_OOO) << (side_ == WHITE ? 0 : 2);
    if (!(castling_ & right)) return false;
    const Bitboard occ = occupied();
    if (between(home, short_side ? home + 3 : home - 4) & occ) return false;
    return !attacked_by(~side_, (from + to) / 2, occ) && !attacked_by(~side_, to, occ);
}

bool Position::is_legal(Move m) const {
    const Square from = m.from(), to = m.to();
    const Piece piece = board_[from];
    if (from == to || piece == NO_PIECE || color_of(piece) != side_) return false;
    const PieceType pt = type_of(piece);
    const bool promo_bits_clear = ((m.raw() >> 12) & 3) == 0;

    if (m.kind() == Move::CASTLING)
        return pt == KING && promo_bits_clear && castling_is_legal(from, to);
    if (m.kind() == Move::EN_PASSANT)
        return pt == PAWN && promo_bits_clear && ep_ != NO_SQUARE && to == ep_ &&
               (pawn_attacks(side_, from) & bb(to)) && ep_capture_is_legal(side_, from, to);

    const Bitboard occ = occupied();
    if (by_color_[side_] & bb(to)) return false;
    if (m.kind() == Move::NORMAL && !promo_bits_clear) return false;
    if ((m.kind() == Move::PROMOTION) != (pt == PAWN && relative_rank(side_, to) == 7)) return false;

    if (pt == PAWN) {
        const int up = side_ == WHITE ? 8 : -8;
        const bool capture = (pawn_attacks(side_, from) & bb(to) & by_color_[~side_]) != 0;
        const bool push = to == from + up && !(occ & bb(to));
        const bool double_push = to == from + 2 * up && relative_rank(side_, from) == 1 &&
                                 !(occ & (bb(to) | bb(from + up)));
        if (!capture && !push && !double_push) return false;
    } else if (!(attacks(pt, from, occ) & bb(to))) {
        return false;
    }

    if (pt == KING) return !attacked_by(~side_, to, occ ^ bb(from));
    const Square king = king_square(side_);
    if (checkers_) {
        if (more_than_one(checkers_)) return false;
        if (!((between(king, lsb(checkers_)) | checkers_) & bb(to))) return false;
    }
    return !(pinned_ & bb(from)) || (line(king, from) & bb(to));
}

bool Position::gives_check(Move m) const {
    const Square from = m.from(), to = m.to(), king = king_square(~side_);
    Bitboard occ = (occupied() ^ bb(from)) | bb(to);
    Bitboard diagonal = by_color_[side_] & pieces(BISHOP, QUEEN) & ~bb(from);
    Bitboard straight = by_color_[side_] & pieces(ROOK, QUEEN) & ~bb(from);

    if (m.kind() == Move::EN_PASSANT) occ ^= bb(to ^ 8);
    if (m.kind() == Move::CASTLING) {
        const Square rook_from = to > from ? to + 1 : to - 2, rook_to = (from + to) / 2;
        occ = (occ ^ bb(rook_from)) | bb(rook_to);
        straight = (straight ^ bb(rook_from)) | bb(rook_to);
    }

    const PieceType pt = m.kind() == Move::PROMOTION ? m.promotion() : type_of(board_[from]);
    if (pt == PAWN ? (pawn_attacks(side_, to) & bb(king)) != 0
                   : pt != KING && (attacks(pt, to, occ) & bb(king)) != 0)
        return true;
    return (bishop_attacks(king, occ) & diagonal) || (rook_attacks(king, occ) & straight);
}

bool Position::see_ge(Move m, int threshold) const {
    if (m.kind() == Move::CASTLING) return threshold <= 0;
    const Square from = m.from(), to = m.to();
    int balance = SEE_VALUE[captured_type(m)] - threshold;
    PieceType on_target = type_of(board_[from]);
    if (m.kind() == Move::PROMOTION) {
        on_target = m.promotion();
        balance += SEE_VALUE[on_target] - SEE_VALUE[PAWN];
    }
    if (balance < 0) return false;
    balance -= SEE_VALUE[on_target];
    if (balance >= 0) return true;  // fine even if the piece is lost for nothing

    Bitboard occ = (occupied() ^ bb(from)) | bb(to);
    if (m.kind() == Move::EN_PASSANT) occ ^= bb(to ^ 8);
    const Bitboard diagonal = pieces(BISHOP, QUEEN), straight = pieces(ROOK, QUEEN);
    Bitboard attackers = attackers_to(to, occ) & occ;
    Color side = ~side_;
    while (true) {
        const Bitboard ours = attackers & by_color_[side];
        if (!ours) break;
        int pt = PAWN;
        while (!(ours & by_type_[pt])) ++pt;
        occ ^= bb(lsb(ours & by_type_[pt]));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) attackers |= bishop_attacks(to, occ) & diagonal;
        if (pt == ROOK || pt == QUEEN) attackers |= rook_attacks(to, occ) & straight;
        attackers &= occ;
        side = ~side;
        balance = -balance - 1 - SEE_VALUE[pt];
        if (balance >= 0) {
            // A king may not capture a defended piece.
            if (pt == KING && (attackers & by_color_[side])) side = ~side;
            break;
        }
    }
    return side != side_;  // the side left to move has lost the exchange
}

bool Position::insufficient_material() const {
    if (by_type_[PAWN] | by_type_[ROOK] | by_type_[QUEEN]) return false;
    if (popcount(by_type_[KNIGHT] | by_type_[BISHOP]) <= 1) return true;
    return !by_type_[KNIGHT] &&
           (!(by_type_[BISHOP] & DARK_SQUARES) || !(by_type_[BISHOP] & ~DARK_SQUARES));
}

Key Position::move_key(Piece p, Square a, Square b) {
    return ZOBRIST.piece[p][a] ^ ZOBRIST.piece[p][b] ^ ZOBRIST.side;
}

void Position::make_move(Move m) {
    const Color us = side_, them = ~us;
    const Square from = m.from(), to = m.to();
    const Piece piece = board_[from];
    const bool pawn_move = type_of(piece) == PAWN;

    if (ep_ != NO_SQUARE) {
        key_ ^= ZOBRIST.ep_file[file_of(ep_)];
        ep_ = NO_SQUARE;
    }
    ++rule50_;
    if (us == BLACK) ++fullmove_;

    if (m.kind() == Move::CASTLING) {
        const Square rook_from = to > from ? to + 1 : to - 2;
        remove(rook_from);
        put(make_piece(us, ROOK), (from + to) / 2);
    } else {
        const Square victim = m.kind() == Move::EN_PASSANT ? to ^ 8 : to;
        if (board_[victim] != NO_PIECE) {
            remove(victim);
            rule50_ = 0;
        }
        if (pawn_move) rule50_ = 0;
    }
    remove(from);
    put(m.kind() == Move::PROMOTION ? make_piece(us, m.promotion()) : piece, to);

    key_ ^= ZOBRIST.castling[castling_];
    castling_ &= CASTLING_KEEP[from] & CASTLING_KEEP[to];
    key_ ^= ZOBRIST.castling[castling_];
    side_ = them;
    key_ ^= ZOBRIST.side;

    if (pawn_move && std::abs(to - from) == 16) {
        const Square ep = (from + to) / 2;
        Bitboard capturers = pawn_attacks(us, ep) & pieces(them, PAWN);
        while (capturers) {
            if (ep_capture_is_legal(them, pop_lsb(capturers), ep)) {
                ep_ = int8_t(ep);
                key_ ^= ZOBRIST.ep_file[file_of(ep)];
                break;
            }
        }
    }
    update_check_info();
}

void Position::make_null_move() {
    if (ep_ != NO_SQUARE) {
        key_ ^= ZOBRIST.ep_file[file_of(ep_)];
        ep_ = NO_SQUARE;
    }
    ++rule50_;
    if (side_ == BLACK) ++fullmove_;
    side_ = ~side_;
    key_ ^= ZOBRIST.side;
    update_check_info();
}

}  // namespace remora
