#include "game.h"

#include <algorithm>

#include "movegen.h"

namespace match {

using namespace remora;

namespace {

std::string square_name(Square s) { return {char('a' + file_of(s)), char('1' + rank_of(s))}; }

// Standard algebraic notation of the legal move `m`.
std::string san(const Position& pos, Move m) {
    MoveList list;
    generate(pos, ALL, list);
    const PieceType pt = type_of(pos.piece_on(m.from()));
    std::string out;
    if (m.kind() == Move::CASTLING) {
        out = file_of(m.to()) == 6 ? "O-O" : "O-O-O";
    } else {
        if (pt != PAWN) {
            out = "PNBRQK"[pt];
            bool ambiguous = false, same_file = false, same_rank = false;
            for (Move other : list) {
                if (other.to() != m.to() || other.from() == m.from() || type_of(pos.piece_on(other.from())) != pt)
                    continue;
                ambiguous = true;
                same_file |= file_of(other.from()) == file_of(m.from());
                same_rank |= rank_of(other.from()) == rank_of(m.from());
            }
            if (ambiguous && (!same_file || same_rank)) out += square_name(m.from())[0];
            if (ambiguous && same_file) out += square_name(m.from())[1];
        }
        if (pos.is_capture(m)) {
            if (pt == PAWN) out += square_name(m.from())[0];
            out += 'x';
        }
        out += square_name(m.to());
        if (m.kind() == Move::PROMOTION) out += std::string("=") + "PNBRQK"[m.promotion()];
    }
    Position next = pos;
    next.make_move(m);
    if (next.in_check()) {
        MoveList replies;
        generate(next, ALL, replies);
        out += replies.size ? '+' : '#';
    }
    return out;
}

}  // namespace

Game::Game(const Position& start) : start_(start), pos_(start), uci_("position fen " + start.fen() + "\n") {
    keys_.push_back(pos_.key());
}

bool Game::play(const std::string& text) {
    MoveList list;
    generate(pos_, ALL, list);
    for (Move m : list) {
        if (m.uci() != text) continue;
        uci_.pop_back();
        if (san_.empty()) uci_ += " moves";
        uci_ += ' ' + text + '\n';
        san_.push_back(san(pos_, m));
        pos_.make_move(m);
        if (pos_.rule50() == 0) keys_.clear();
        keys_.push_back(pos_.key());
        return true;
    }
    return false;
}

std::optional<Outcome> Game::outcome() const {
    MoveList list;
    generate(pos_, ALL, list);
    if (!list.size) {
        if (pos_.in_check()) return Outcome{win_for(~pos_.side_to_move()), "checkmate"};
        return Outcome{DRAWN, "stalemate"};
    }
    if (pos_.insufficient_material()) return Outcome{DRAWN, "insufficient material"};
    if (pos_.rule50() >= 100) return Outcome{DRAWN, "fifty-move rule"};
    if (std::count(keys_.begin(), keys_.end(), pos_.key()) >= 3) return Outcome{DRAWN, "threefold repetition"};
    return std::nullopt;
}

std::string Game::pgn(const std::string& white, const std::string& black, int round, const Outcome& end) const {
    const char* result = end.result == WHITE_WINS ? "1-0" : end.result == BLACK_WINS ? "0-1" : "1/2-1/2";
    const auto tag = [](const char* name, const std::string& value) {
        return std::string("[") + name + " \"" + value + "\"]\n";
    };
    std::string out = tag("Event", "match") + tag("Round", std::to_string(round)) + tag("White", white) +
                      tag("Black", black) + tag("Result", result) + tag("SetUp", "1") + tag("FEN", start_.fen()) +
                      tag("Termination", end.reason) + "\n";
    std::string line;
    const auto word = [&](const std::string& text) {
        if (line.size() + text.size() >= 80) {
            out += line + '\n';
            line.clear();
        }
        line += (line.empty() ? "" : " ") + text;
    };
    int number = start_.fullmove();
    Color side = start_.side_to_move();
    for (size_t i = 0; i < san_.size(); ++i) {
        if (side == WHITE) word(std::to_string(number) + ".");
        else if (i == 0) word(std::to_string(number) + "...");
        word(san_[i]);
        if (side == BLACK) ++number;
        side = ~side;
    }
    word(result);
    return out + line + "\n\n";
}

std::optional<Outcome> Adjudicator::add(std::optional<int> score, int fullmove) {
    white_ = score && *score >= 1000 ? white_ + 1 : 0;
    black_ = score && *score <= -1000 ? black_ + 1 : 0;
    level_ = score && std::abs(*score) <= 8 && fullmove > 40 ? level_ + 1 : 0;
    if (wins_ && white_ >= 8) return Outcome{WHITE_WINS, "adjudication: both engines see a white win"};
    if (wins_ && black_ >= 8) return Outcome{BLACK_WINS, "adjudication: both engines see a black win"};
    if (draws_ && level_ >= 20) return Outcome{DRAWN, "adjudication: both engines see a draw"};
    return std::nullopt;
}

}  // namespace match
