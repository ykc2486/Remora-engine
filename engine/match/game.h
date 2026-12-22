// One game: rules, adjudication and PGN.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "position.h"

namespace match {

enum Result { WHITE_WINS, DRAWN, BLACK_WINS };

struct Outcome {
    Result result;
    std::string reason;
};

inline Result win_for(remora::Color c) { return c == remora::WHITE ? WHITE_WINS : BLACK_WINS; }

class Game {
   public:
    explicit Game(const remora::Position& start);

    const remora::Position& position() const { return pos_; }
    // The UCI `position` command for the current position, ending in a newline.
    const std::string& uci_position() const { return uci_; }
    // Plays a move given in UCI notation; false if it is not legal here.
    bool play(const std::string& text);
    // Checkmate, stalemate, insufficient material, fifty moves or threefold repetition.
    std::optional<Outcome> outcome() const;
    std::string pgn(const std::string& white, const std::string& black, int round, const Outcome& end) const;

   private:
    remora::Position start_, pos_;
    std::string uci_;
    std::vector<remora::Key> keys_;  // positions since the last capture or pawn move
    std::vector<std::string> san_;
};

// Ends games that both engines consider decided. Feed it the score of every move in turn.
class Adjudicator {
   public:
    Adjudicator(bool wins, bool draws) : wins_(wins), draws_(draws) {}
    // `score` is from White's point of view; `fullmove` is the number of the move just searched.
    std::optional<Outcome> add(std::optional<int> score, int fullmove);

   private:
    bool wins_, draws_;
    int white_ = 0, black_ = 0, level_ = 0;  // consecutive plies
};

}  // namespace match
