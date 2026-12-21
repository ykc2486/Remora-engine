#include "encoder.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace draw_chess {

namespace {

bool g_enc_init = false;
std::array<std::string, POLICY_SIZE> g_move_strs;
// Fast lookup: [from_sq * 64 + to_sq] -> base index (0..1791), or -1
int16_t g_base_idx[64 * 64];
// Explicit promotion lookup: [from_file * 8 + to_file] * 3 + promo_slot (0=q,1=r,2=b)
int16_t g_promo_idx[8 * 8 * 3];

inline std::string sq_name(int sq) {
    std::string s(2, ' ');
    s[0] = static_cast<char>('a' + (sq & 7));
    s[1] = static_cast<char>('1' + (sq >> 3));
    return s;
}

inline void write_bb_plane(float* plane, Bitboard bb, bool flip_vertical) {
    while (bb) {
        int sq = pop_lsb(bb);
        if (flip_vertical) sq ^= 56;
        plane[sq] = 1.0f;
    }
}

inline void fill_plane(float* plane, float val) {
    std::fill(plane, plane + PLANE_AREA, val);
}

}  // namespace

void init_encoder_tables() {
    if (g_enc_init) return;
    g_enc_init = true;

    std::fill(std::begin(g_base_idx), std::end(g_base_idx), static_cast<int16_t>(-1));
    std::fill(std::begin(g_promo_idx), std::end(g_promo_idx), static_cast<int16_t>(-1));

    int idx = 0;
    // 1792 queen-ray + knight moves sorted by (from_sq, to_sq)
    for (int from_sq = 0; from_sq < 64; ++from_sq) {
        int fr = from_sq >> 3;
        int ff = from_sq & 7;
        std::string fn = sq_name(from_sq);
        for (int to_sq = 0; to_sq < 64; ++to_sq) {
            if (from_sq == to_sq) continue;
            int tr = to_sq >> 3;
            int tf = to_sq & 7;
            int dr = std::abs(tr - fr);
            int df = std::abs(tf - ff);
            if (dr == 0 || df == 0 || dr == df || (dr == 1 && df == 2) || (dr == 2 && df == 1)) {
                g_move_strs[idx] = fn + sq_name(to_sq);
                g_base_idx[from_sq * 64 + to_sq] = static_cast<int16_t>(idx);
                ++idx;
            }
        }
    }

    // 66 explicit promotion suffixes (7th -> 8th rank, files a..h, q/r/b)
    const char promo_chars[3] = {'q', 'r', 'b'};
    for (int from_file = 0; from_file < 8; ++from_file) {
        std::string fn = sq_name(6 * 8 + from_file);
        for (int to_file = from_file - 1; to_file <= from_file + 1; ++to_file) {
            if (to_file < 0 || to_file >= 8) continue;
            std::string tn = sq_name(7 * 8 + to_file);
            for (int p = 0; p < 3; ++p) {
                g_move_strs[idx] = fn + tn + promo_chars[p];
                g_promo_idx[(from_file * 8 + to_file) * 3 + p] = static_cast<int16_t>(idx);
                ++idx;
            }
        }
    }

    if (idx != POLICY_SIZE) {
        throw std::runtime_error("Policy table size mismatch");
    }
}

const std::array<std::string, POLICY_SIZE>& policy_move_strs() {
    init_encoder_tables();
    return g_move_strs;
}

void encode_classical_112(const Board& board, float* out) {
    init_encoder_tables();
    std::memset(out, 0, sizeof(float) * INPUT_TENSOR_SIZE);

    const int root_turn = board.turn();
    const int opp_turn = root_turn ^ 1;
    const bool flip = (root_turn == BLACK);
    const size_t hsz = board.history_size();

    for (int t = 0; t < HISTORY_STEPS; ++t) {
        if (static_cast<size_t>(t) >= hsz) break;
        const size_t hist_idx = hsz - 1 - static_cast<size_t>(t);
        const StateSnapshot& st = board.history_at(hist_idx);
        const int base = t * PLANES_PER_STEP;

        for (int p = 0; p < 6; ++p) {
            Bitboard our_bb = st.bb[root_turn][p];
            if (our_bb) write_bb_plane(out + (base + p) * PLANE_AREA, our_bb, flip);
            Bitboard opp_bb = st.bb[opp_turn][p];
            if (opp_bb) write_bb_plane(out + (base + 6 + p) * PLANE_AREA, opp_bb, flip);
        }

        if (board.is_repetition_at(hist_idx, 2)) {
            fill_plane(out + (base + 12) * PLANE_AREA, 1.0f);
        }
    }

    // Auxiliary planes 104..111
    const int aux = HISTORY_STEPS * PLANES_PER_STEP;  // 104
    if (board.has_qs_castling(root_turn)) fill_plane(out + (aux + 0) * PLANE_AREA, 1.0f);
    if (board.has_ks_castling(root_turn)) fill_plane(out + (aux + 1) * PLANE_AREA, 1.0f);
    if (board.has_qs_castling(opp_turn))  fill_plane(out + (aux + 2) * PLANE_AREA, 1.0f);
    if (board.has_ks_castling(opp_turn))  fill_plane(out + (aux + 3) * PLANE_AREA, 1.0f);

    if (root_turn == BLACK) {
        fill_plane(out + (aux + 4) * PLANE_AREA, 1.0f);
    }

    fill_plane(out + (aux + 5) * PLANE_AREA, static_cast<float>(board.halfmove_clock()));
    // Plane 110 stays 0.0f
    fill_plane(out + (aux + 7) * PLANE_AREA, 1.0f);
}

int move_to_policy_index(const Board& board, Move move) {
    init_encoder_tables();
    int from_sq = move.from();
    int to_sq = move.to();

    // Bring to side-to-move (White-bottom) perspective
    if (board.turn() == BLACK) {
        from_sq ^= 56;
        to_sq ^= 56;
    }

    if (move.is_promo() && move.promo() != KNIGHT) {
        int pslot = -1;
        if (move.promo() == QUEEN) pslot = 0;
        else if (move.promo() == ROOK) pslot = 1;
        else if (move.promo() == BISHOP) pslot = 2;
        if (pslot >= 0) {
            int ff = from_sq & 7;
            int tf = to_sq & 7;
            int idx = g_promo_idx[(ff * 8 + tf) * 3 + pslot];
            if (idx >= 0) return idx;
        }
    }

    return g_base_idx[from_sq * 64 + to_sq];
}

}  // namespace draw_chess
