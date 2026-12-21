#include "bitboard.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace draw_chess {

namespace {

constexpr int PIECE_VALUES[6] = {1, 3, 3, 5, 9, 0};

bool g_tables_initialized = false;
Bitboard g_knight_attacks[64];
Bitboard g_king_attacks[64];
Bitboard g_pawn_attacks[2][64];

// Zobrist keys (deterministic splitmix64)
uint64_t g_zob_piece[2][6][64];
uint64_t g_zob_castle[16];
uint64_t g_zob_ep[8];
uint64_t g_zob_side;

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline Bitboard ray_attacks(int sq, Bitboard occ, int dr, int df) {
    Bitboard attacks = 0;
    int r = (sq >> 3) + dr;
    int f = (sq & 7) + df;
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
        int s = (r << 3) | f;
        Bitboard bit = 1ULL << s;
        attacks |= bit;
        if (occ & bit) break;
        r += dr;
        f += df;
    }
    return attacks;
}

}  // namespace

void init_attack_tables() {
    if (g_tables_initialized) return;
    g_tables_initialized = true;

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3;
        int f = sq & 7;

        Bitboard n = 0;
        const int nd[8][2] = {{-2, -1}, {-2, 1}, {-1, -2}, {-1, 2}, {1, -2}, {1, 2}, {2, -1}, {2, 1}};
        for (auto& d : nd) {
            int nr = r + d[0], nf = f + d[1];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) n |= 1ULL << ((nr << 3) | nf);
        }
        g_knight_attacks[sq] = n;

        Bitboard k = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int kr = r + dr, kf = f + df;
                if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) k |= 1ULL << ((kr << 3) | kf);
            }
        }
        g_king_attacks[sq] = k;

        Bitboard wp = 0;
        if (r + 1 < 8) {
            if (f > 0) wp |= 1ULL << (((r + 1) << 3) | (f - 1));
            if (f < 7) wp |= 1ULL << (((r + 1) << 3) | (f + 1));
        }
        g_pawn_attacks[WHITE][sq] = wp;

        Bitboard bp = 0;
        if (r - 1 >= 0) {
            if (f > 0) bp |= 1ULL << (((r - 1) << 3) | (f - 1));
            if (f < 7) bp |= 1ULL << (((r - 1) << 3) | (f + 1));
        }
        g_pawn_attacks[BLACK][sq] = bp;
    }

    uint64_t seed = 0x20261220ULL;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < 6; ++p)
            for (int s = 0; s < 64; ++s)
                g_zob_piece[c][p][s] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) g_zob_castle[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) g_zob_ep[i] = splitmix64(seed);
    g_zob_side = splitmix64(seed);
}

Bitboard bishop_attacks(int sq, Bitboard occ) {
    return ray_attacks(sq, occ, 1, 1) | ray_attacks(sq, occ, 1, -1) |
           ray_attacks(sq, occ, -1, 1) | ray_attacks(sq, occ, -1, -1);
}

Bitboard rook_attacks(int sq, Bitboard occ) {
    return ray_attacks(sq, occ, 1, 0) | ray_attacks(sq, occ, -1, 0) |
           ray_attacks(sq, occ, 0, 1) | ray_attacks(sq, occ, 0, -1);
}

Bitboard knight_attacks(int sq) { return g_knight_attacks[sq]; }
Bitboard king_attacks(int sq) { return g_king_attacks[sq]; }
Bitboard pawn_attacks(int color, int sq) { return g_pawn_attacks[color][sq]; }

std::string Move::to_uci() const {
    if (is_null()) return "0000";
    std::string s;
    s.reserve(5);
    int f = from();
    int t = to();
    s.push_back(static_cast<char>('a' + (f & 7)));
    s.push_back(static_cast<char>('1' + (f >> 3)));
    s.push_back(static_cast<char>('a' + (t & 7)));
    s.push_back(static_cast<char>('1' + (t >> 3)));
    if (is_promo()) {
        constexpr char pchars[6] = {'p', 'n', 'b', 'r', 'q', 'k'};
        s.push_back(pchars[promo()]);
    }
    return s;
}

Board::Board() {
    init_attack_tables();
    set_startpos();
}

void Board::clear_board() {
    for (int c = 0; c < 2; ++c) {
        bb_[c].fill(0);
        occ_[c] = 0;
    }
    occ_all_ = 0;
    piece_on_.fill(NO_PIECE);
    color_on_.fill(NO_COLOR);
    side_to_move_ = WHITE;
    castling_rights_ = 0;
    ep_square_ = -1;
    halfmove_clock_ = 0;
    fullmove_number_ = 1;
    hash_ = 0;
    rep_hash_ = 0;
    history_.clear();
}

void Board::put_piece(int color, int pt, int sq) {
    Bitboard b = 1ULL << sq;
    bb_[color][pt] |= b;
    occ_[color] |= b;
    occ_all_ |= b;
    piece_on_[sq] = pt;
    color_on_[sq] = color;
}

void Board::remove_piece(int color, int pt, int sq) {
    Bitboard b = 1ULL << sq;
    bb_[color][pt] &= ~b;
    occ_[color] &= ~b;
    occ_all_ &= ~b;
    piece_on_[sq] = NO_PIECE;
    color_on_[sq] = NO_COLOR;
}

void Board::rebuild_occ() {
    occ_[WHITE] = 0;
    occ_[BLACK] = 0;
    piece_on_.fill(NO_PIECE);
    color_on_.fill(NO_COLOR);
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            Bitboard b = bb_[c][p];
            occ_[c] |= b;
            while (b) {
                int s = pop_lsb(b);
                piece_on_[s] = p;
                color_on_[s] = c;
            }
        }
    }
    occ_all_ = occ_[WHITE] | occ_[BLACK];
}

bool Board::has_legal_ep_capture(int color, int ep_sq) const {
    if (ep_sq < 0) return false;
    int opp = color ^ 1;
    Bitboard attackers = g_pawn_attacks[opp][ep_sq] & bb_[color][PAWN];
    if (!attackers) return false;
    int cap_sq = (color == WHITE) ? (ep_sq - 8) : (ep_sq + 8);
    int ksq = king_square(color);
    if (ksq < 0) return false;

    while (attackers) {
        int from = pop_lsb(attackers);
        Bitboard occ = (occ_all_ ^ (1ULL << from) ^ (1ULL << cap_sq)) | (1ULL << ep_sq);
        Bitboard opp_rq = bb_[opp][ROOK] | bb_[opp][QUEEN];
        Bitboard opp_bq = bb_[opp][BISHOP] | bb_[opp][QUEEN];
        if ((rook_attacks(ksq, occ) & opp_rq) == 0 &&
            (bishop_attacks(ksq, occ) & opp_bq) == 0) {
            return true;
        }
    }
    return false;
}

bool Board::is_en_passant_legal() const {
    return has_legal_ep_capture(side_to_move_, ep_square_);
}

void Board::recompute_hashes() {
    uint64_t h = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            Bitboard b = bb_[c][p];
            while (b) {
                int s = pop_lsb(b);
                h ^= g_zob_piece[c][p][s];
            }
        }
    }
    if (side_to_move_ == BLACK) h ^= g_zob_side;
    h ^= g_zob_castle[castling_rights_ & 0xF];
    rep_hash_ = h;
    if (has_legal_ep_capture(side_to_move_, ep_square_)) {
        rep_hash_ ^= g_zob_ep[ep_square_ & 7];
    }
    hash_ = h;
    if (ep_square_ >= 0) {
        hash_ ^= g_zob_ep[ep_square_ & 7];
    }
}

uint64_t Board::tt_key() const {
    return rep_hash_;
}

StateSnapshot Board::make_snapshot(int captured, Move last_move) const {
    StateSnapshot st;
    st.bb = bb_;
    st.side_to_move = side_to_move_;
    st.castling_rights = castling_rights_;
    st.ep_square = ep_square_;
    st.halfmove_clock = halfmove_clock_;
    st.fullmove_number = fullmove_number_;
    st.captured_piece = captured;
    st.hash = hash_;
    st.rep_hash = rep_hash_;
    st.last_move = last_move;
    return st;
}

void Board::set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

bool Board::set_fen(const std::string& fen) {
    clear_board();
    std::istringstream iss(fen);
    std::string placement, active, castling, ep;
    if (!(iss >> placement >> active >> castling >> ep)) return false;
    int hm = 0, fm = 1;
    iss >> hm >> fm;

    int r = 7, f = 0;
    for (char ch : placement) {
        if (ch == '/') {
            --r;
            f = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch))) {
            f += ch - '0';
        } else {
            if (r < 0 || r > 7 || f < 0 || f > 7) return false;
            int color = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
            char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            int pt = NO_PIECE;
            switch (lc) {
                case 'p': pt = PAWN; break;
                case 'n': pt = KNIGHT; break;
                case 'b': pt = BISHOP; break;
                case 'r': pt = ROOK; break;
                case 'q': pt = QUEEN; break;
                case 'k': pt = KING; break;
                default: return false;
            }
            put_piece(color, pt, (r << 3) | f);
            ++f;
        }
    }

    side_to_move_ = (active == "b") ? BLACK : WHITE;
    castling_rights_ = 0;
    for (char ch : castling) {
        if (ch == 'K') castling_rights_ |= CR_WK;
        else if (ch == 'Q') castling_rights_ |= CR_WQ;
        else if (ch == 'k') castling_rights_ |= CR_BK;
        else if (ch == 'q') castling_rights_ |= CR_BQ;
    }

    ep_square_ = -1;
    if (ep != "-" && ep.size() == 2) {
        int ef = ep[0] - 'a';
        int er = ep[1] - '1';
        if (ef >= 0 && ef < 8 && er >= 0 && er < 8) {
            ep_square_ = (er << 3) | ef;
        }
    }

    halfmove_clock_ = hm;
    fullmove_number_ = std::max(1, fm);
    recompute_hashes();
    history_.reserve(256);
    history_.push_back(make_snapshot(NO_PIECE, NULL_MOVE));
    return true;
}

std::string Board::to_fen() const {
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int sq = (r << 3) | f;
            int pt = piece_on_[sq];
            if (pt == NO_PIECE) {
                ++empty;
            } else {
                if (empty) {
                    fen.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                constexpr char wchars[6] = {'P', 'N', 'B', 'R', 'Q', 'K'};
                char ch = wchars[pt];
                if (color_on_[sq] == BLACK) ch = static_cast<char>(ch + 32);
                fen.push_back(ch);
            }
        }
        if (empty) fen.push_back(static_cast<char>('0' + empty));
        if (r > 0) fen.push_back('/');
    }
    fen += (side_to_move_ == WHITE) ? " w " : " b ";
    std::string cr;
    if (castling_rights_ & CR_WK) cr.push_back('K');
    if (castling_rights_ & CR_WQ) cr.push_back('Q');
    if (castling_rights_ & CR_BK) cr.push_back('k');
    if (castling_rights_ & CR_BQ) cr.push_back('q');
    fen += cr.empty() ? "-" : cr;
    fen.push_back(' ');
    if (ep_square_ >= 0) {
        fen.push_back(static_cast<char>('a' + (ep_square_ & 7)));
        fen.push_back(static_cast<char>('1' + (ep_square_ >> 3)));
    } else {
        fen.push_back('-');
    }
    fen += " " + std::to_string(halfmove_clock_) + " " + std::to_string(fullmove_number_);
    return fen;
}

bool Board::is_square_attacked(int sq, int by_color) const {
    if (g_pawn_attacks[by_color ^ 1][sq] & bb_[by_color][PAWN]) return true;
    if (g_knight_attacks[sq] & bb_[by_color][KNIGHT]) return true;
    if (g_king_attacks[sq] & bb_[by_color][KING]) return true;
    if (bishop_attacks(sq, occ_all_) & (bb_[by_color][BISHOP] | bb_[by_color][QUEEN])) return true;
    if (rook_attacks(sq, occ_all_) & (bb_[by_color][ROOK] | bb_[by_color][QUEEN])) return true;
    return false;
}

bool Board::is_check() const {
    int ksq = king_square(side_to_move_);
    if (ksq < 0) return false;
    return is_square_attacked(ksq, side_to_move_ ^ 1);
}

bool Board::is_capture(Move m) const {
    if (m.is_ep()) return true;
    return piece_on_[m.to()] != NO_PIECE;
}

void Board::make_move_unchecked(Move m, int& captured) {
    int us = side_to_move_;
    int them = us ^ 1;
    int from = m.from();
    int to = m.to();
    int pt = piece_on_[from];
    captured = NO_PIECE;

    ep_square_ = -1;
    ++halfmove_clock_;

    if (m.is_ep()) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        remove_piece(them, PAWN, cap_sq);
        captured = PAWN;
        halfmove_clock_ = 0;
    } else if (piece_on_[to] != NO_PIECE) {
        captured = piece_on_[to];
        remove_piece(them, captured, to);
        halfmove_clock_ = 0;
    }

    remove_piece(us, pt, from);

    if (m.is_promo()) {
        put_piece(us, m.promo(), to);
        halfmove_clock_ = 0;
    } else {
        put_piece(us, pt, to);
    }

    if (pt == PAWN) {
        halfmove_clock_ = 0;
        if (to - from == 16) ep_square_ = from + 8;
        else if (from - to == 16) ep_square_ = from - 8;
    }

    if (m.is_castle()) {
        if (to == 6) { remove_piece(WHITE, ROOK, 7); put_piece(WHITE, ROOK, 5); }
        else if (to == 2) { remove_piece(WHITE, ROOK, 0); put_piece(WHITE, ROOK, 3); }
        else if (to == 62) { remove_piece(BLACK, ROOK, 63); put_piece(BLACK, ROOK, 61); }
        else if (to == 58) { remove_piece(BLACK, ROOK, 56); put_piece(BLACK, ROOK, 59); }
    }

    // Update castling rights
    if (from == 4 || to == 4) castling_rights_ &= ~(CR_WK | CR_WQ);
    if (from == 60 || to == 60) castling_rights_ &= ~(CR_BK | CR_BQ);
    if (from == 7 || to == 7) castling_rights_ &= ~CR_WK;
    if (from == 0 || to == 0) castling_rights_ &= ~CR_WQ;
    if (from == 63 || to == 63) castling_rights_ &= ~CR_BK;
    if (from == 56 || to == 56) castling_rights_ &= ~CR_BQ;

    if (us == BLACK) ++fullmove_number_;
    side_to_move_ = them;
    recompute_hashes();
}

void Board::unmake_move_unchecked(const StateSnapshot& prev) {
    bb_ = prev.bb;
    side_to_move_ = prev.side_to_move;
    castling_rights_ = prev.castling_rights;
    ep_square_ = prev.ep_square;
    halfmove_clock_ = prev.halfmove_clock;
    fullmove_number_ = prev.fullmove_number;
    hash_ = prev.hash;
    rep_hash_ = prev.rep_hash;
    rebuild_occ();
}

void Board::push(Move m) {
    int captured = NO_PIECE;
    make_move_unchecked(m, captured);
    history_.push_back(make_snapshot(captured, m));
}

void Board::pop() {
    if (history_.size() <= 1) return;
    history_.pop_back();
    unmake_move_unchecked(history_.back());
}

bool Board::gives_check(Move m) const {
    Board& self = const_cast<Board&>(*this);
    StateSnapshot saved = history_.back();
    int captured = NO_PIECE;
    self.make_move_unchecked(m, captured);
    bool chk = self.is_check();
    self.unmake_move_unchecked(saved);
    return chk;
}

void Board::generate_pseudo_legal_moves(std::vector<Move>& out) const {
    out.clear();
    int us = side_to_move_;
    int them = us ^ 1;
    Bitboard friendly = occ_[us];
    Bitboard enemy = occ_[them];
    Bitboard empty = ~occ_all_;

    // Pawns
    Bitboard pawns = bb_[us][PAWN];
    if (us == WHITE) {
        Bitboard single = (pawns << 8) & empty;
        Bitboard promo_single = single & RANK_8;
        Bitboard quiet_single = single & ~RANK_8;
        while (quiet_single) {
            int to = pop_lsb(quiet_single);
            out.emplace_back(to - 8, to);
        }
        while (promo_single) {
            int to = pop_lsb(promo_single);
            int from = to - 8;
            out.emplace_back(from, to, QUEEN);
            out.emplace_back(from, to, ROOK);
            out.emplace_back(from, to, BISHOP);
            out.emplace_back(from, to, KNIGHT);
        }
        Bitboard dbl = (((pawns & RANK_2) << 8) & empty) << 8 & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out.emplace_back(to - 16, to);
        }
        Bitboard cap_l = ((pawns & ~FILE_A) << 7) & enemy;
        Bitboard cap_r = ((pawns & ~FILE_H) << 9) & enemy;
        while (cap_l) {
            int to = pop_lsb(cap_l);
            int from = to - 7;
            if (to >= 56) {
                out.emplace_back(from, to, QUEEN);
                out.emplace_back(from, to, ROOK);
                out.emplace_back(from, to, BISHOP);
                out.emplace_back(from, to, KNIGHT);
            } else {
                out.emplace_back(from, to);
            }
        }
        while (cap_r) {
            int to = pop_lsb(cap_r);
            int from = to - 9;
            if (to >= 56) {
                out.emplace_back(from, to, QUEEN);
                out.emplace_back(from, to, ROOK);
                out.emplace_back(from, to, BISHOP);
                out.emplace_back(from, to, KNIGHT);
            } else {
                out.emplace_back(from, to);
            }
        }
        if (ep_square_ >= 0) {
            Bitboard ep_att = g_pawn_attacks[BLACK][ep_square_] & pawns;
            while (ep_att) {
                int from = pop_lsb(ep_att);
                out.emplace_back(from, ep_square_, NO_PIECE, 1);
            }
        }
    } else {
        Bitboard single = (pawns >> 8) & empty;
        Bitboard promo_single = single & RANK_1;
        Bitboard quiet_single = single & ~RANK_1;
        while (quiet_single) {
            int to = pop_lsb(quiet_single);
            out.emplace_back(to + 8, to);
        }
        while (promo_single) {
            int to = pop_lsb(promo_single);
            int from = to + 8;
            out.emplace_back(from, to, QUEEN);
            out.emplace_back(from, to, ROOK);
            out.emplace_back(from, to, BISHOP);
            out.emplace_back(from, to, KNIGHT);
        }
        Bitboard dbl = (((pawns & RANK_7) >> 8) & empty) >> 8 & empty;
        while (dbl) {
            int to = pop_lsb(dbl);
            out.emplace_back(to + 16, to);
        }
        Bitboard cap_l = ((pawns & ~FILE_A) >> 9) & enemy;
        Bitboard cap_r = ((pawns & ~FILE_H) >> 7) & enemy;
        while (cap_l) {
            int to = pop_lsb(cap_l);
            int from = to + 9;
            if (to < 8) {
                out.emplace_back(from, to, QUEEN);
                out.emplace_back(from, to, ROOK);
                out.emplace_back(from, to, BISHOP);
                out.emplace_back(from, to, KNIGHT);
            } else {
                out.emplace_back(from, to);
            }
        }
        while (cap_r) {
            int to = pop_lsb(cap_r);
            int from = to + 7;
            if (to < 8) {
                out.emplace_back(from, to, QUEEN);
                out.emplace_back(from, to, ROOK);
                out.emplace_back(from, to, BISHOP);
                out.emplace_back(from, to, KNIGHT);
            } else {
                out.emplace_back(from, to);
            }
        }
        if (ep_square_ >= 0) {
            Bitboard ep_att = g_pawn_attacks[WHITE][ep_square_] & pawns;
            while (ep_att) {
                int from = pop_lsb(ep_att);
                out.emplace_back(from, ep_square_, NO_PIECE, 1);
            }
        }
    }

    // Knights
    Bitboard knights = bb_[us][KNIGHT];
    while (knights) {
        int from = pop_lsb(knights);
        Bitboard att = g_knight_attacks[from] & ~friendly;
        while (att) {
            int to = pop_lsb(att);
            out.emplace_back(from, to);
        }
    }

    // Bishops
    Bitboard bishops = bb_[us][BISHOP];
    while (bishops) {
        int from = pop_lsb(bishops);
        Bitboard att = bishop_attacks(from, occ_all_) & ~friendly;
        while (att) {
            int to = pop_lsb(att);
            out.emplace_back(from, to);
        }
    }

    // Rooks
    Bitboard rooks = bb_[us][ROOK];
    while (rooks) {
        int from = pop_lsb(rooks);
        Bitboard att = rook_attacks(from, occ_all_) & ~friendly;
        while (att) {
            int to = pop_lsb(att);
            out.emplace_back(from, to);
        }
    }

    // Queens
    Bitboard queens = bb_[us][QUEEN];
    while (queens) {
        int from = pop_lsb(queens);
        Bitboard att = (bishop_attacks(from, occ_all_) | rook_attacks(from, occ_all_)) & ~friendly;
        while (att) {
            int to = pop_lsb(att);
            out.emplace_back(from, to);
        }
    }

    // King
    int ksq = king_square(us);
    if (ksq >= 0) {
        Bitboard att = g_king_attacks[ksq] & ~friendly;
        while (att) {
            int to = pop_lsb(att);
            out.emplace_back(ksq, to);
        }
    }

    // Castling
    if (us == WHITE && ksq == 4) {
        if ((castling_rights_ & CR_WK) &&
            !(occ_all_ & ((1ULL << 5) | (1ULL << 6))) &&
            (bb_[WHITE][ROOK] & (1ULL << 7)) &&
            !is_square_attacked(4, BLACK) &&
            !is_square_attacked(5, BLACK) &&
            !is_square_attacked(6, BLACK)) {
            out.emplace_back(4, 6, NO_PIECE, 2);
        }
        if ((castling_rights_ & CR_WQ) &&
            !(occ_all_ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
            (bb_[WHITE][ROOK] & (1ULL << 0)) &&
            !is_square_attacked(4, BLACK) &&
            !is_square_attacked(3, BLACK) &&
            !is_square_attacked(2, BLACK)) {
            out.emplace_back(4, 2, NO_PIECE, 2);
        }
    } else if (us == BLACK && ksq == 60) {
        if ((castling_rights_ & CR_BK) &&
            !(occ_all_ & ((1ULL << 61) | (1ULL << 62))) &&
            (bb_[BLACK][ROOK] & (1ULL << 63)) &&
            !is_square_attacked(60, WHITE) &&
            !is_square_attacked(61, WHITE) &&
            !is_square_attacked(62, WHITE)) {
            out.emplace_back(60, 62, NO_PIECE, 2);
        }
        if ((castling_rights_ & CR_BQ) &&
            !(occ_all_ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
            (bb_[BLACK][ROOK] & (1ULL << 56)) &&
            !is_square_attacked(60, WHITE) &&
            !is_square_attacked(59, WHITE) &&
            !is_square_attacked(58, WHITE)) {
            out.emplace_back(60, 58, NO_PIECE, 2);
        }
    }
}

void Board::generate_legal_moves(std::vector<Move>& out) const {
    static thread_local std::vector<Move> pseudo;
    generate_pseudo_legal_moves(pseudo);
    out.clear();
    out.reserve(pseudo.size());

    int us = side_to_move_;
    int them = us ^ 1;
    Board& self = const_cast<Board&>(*this);
    StateSnapshot saved = history_.back();

    for (Move m : pseudo) {
        int captured = NO_PIECE;
        self.make_move_unchecked(m, captured);
        int ksq = self.king_square(us);
        bool legal = (ksq >= 0) && !self.is_square_attacked(ksq, them);
        self.unmake_move_unchecked(saved);
        if (legal) out.push_back(m);
    }
}

Move Board::parse_uci(const std::string& uci) const {
    if (uci.size() < 4) return NULL_MOVE;
    std::vector<Move> legal;
    generate_legal_moves(legal);
    for (Move m : legal) {
        if (m.to_uci() == uci) return m;
    }
    return NULL_MOVE;
}

bool Board::push_uci(const std::string& uci) {
    Move m = parse_uci(uci);
    if (m.is_null()) return false;
    push(m);
    return true;
}

bool Board::is_checkmate() const {
    if (!is_check()) return false;
    std::vector<Move> legal;
    generate_legal_moves(legal);
    return legal.empty();
}

bool Board::is_stalemate() const {
    if (is_check()) return false;
    std::vector<Move> legal;
    generate_legal_moves(legal);
    return legal.empty();
}

bool Board::is_fifty_moves() const {
    if (halfmove_clock_ < 100) return false;
    // If checkmate, mate takes precedence over 50-move rule in chess rules.
    return !is_checkmate();
}

bool Board::is_repetition_at(size_t hist_idx, int count) const {
    if (hist_idx >= history_.size()) return false;
    const StateSnapshot& cur = history_[hist_idx];
    uint64_t key = cur.rep_hash;
    int matches = 1;
    int hm = cur.halfmove_clock;
    int min_idx = static_cast<int>(hist_idx) - hm;
    if (min_idx < 0) min_idx = 0;

    for (int i = static_cast<int>(hist_idx) - 2; i >= min_idx; i -= 2) {
        if (history_[static_cast<size_t>(i)].rep_hash == key) {
            ++matches;
            if (matches >= count) return true;
        }
    }
    return false;
}

bool Board::is_repetition(int count) const {
    if (history_.empty()) return false;
    return is_repetition_at(history_.size() - 1, count);
}

bool Board::is_insufficient_material() const {
    if (bb_[WHITE][PAWN] || bb_[BLACK][PAWN] ||
        bb_[WHITE][ROOK] || bb_[BLACK][ROOK] ||
        bb_[WHITE][QUEEN] || bb_[BLACK][QUEEN]) {
        return false;
    }
    int wn = popcount(bb_[WHITE][KNIGHT]);
    int bn = popcount(bb_[BLACK][KNIGHT]);
    Bitboard all_b = bb_[WHITE][BISHOP] | bb_[BLACK][BISHOP];
    int wb = popcount(bb_[WHITE][BISHOP]);
    int bb = popcount(bb_[BLACK][BISHOP]);
    int minors = wn + bn + wb + bb;
    if (minors <= 1) return true;
    if (wn == 0 && bn == 0) {
        if ((all_b & DARK_SQUARES) == 0 || (all_b & LIGHT_SQUARES) == 0) {
            return true;
        }
    }
    return false;
}

double Board::material_diff_our(bool root_is_white) const {
    int us = root_is_white ? WHITE : BLACK;
    int them = us ^ 1;
    int our_mat = 0, opp_mat = 0;
    for (int p = 0; p < 5; ++p) {
        our_mat += PIECE_VALUES[p] * popcount(bb_[us][p]);
        opp_mat += PIECE_VALUES[p] * popcount(bb_[them][p]);
    }
    return static_cast<double>(our_mat - opp_mat);
}

int Board::mvv_lva_score(Move m) const {
    int victim_val = 0;
    if (m.is_ep()) {
        victim_val = 1;
    } else {
        int vt = piece_on_[m.to()];
        if (vt != NO_PIECE) victim_val = PIECE_VALUES[vt];
    }
    int at = piece_on_[m.from()];
    int attacker_val = (at != NO_PIECE) ? PIECE_VALUES[at] : 0;
    int promo_val = m.is_promo() ? PIECE_VALUES[m.promo()] : 0;
    return 10 * victim_val + promo_val - attacker_val;
}

uint64_t Board::perft(int depth) {
    if (depth == 0) return 1;
    std::vector<Move> legal;
    generate_legal_moves(legal);
    if (depth == 1) return legal.size();
    uint64_t nodes = 0;
    for (Move m : legal) {
        push(m);
        nodes += perft(depth - 1);
        pop();
    }
    return nodes;
}

}  // namespace draw_chess
