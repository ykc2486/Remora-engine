// Transposition table: what earlier searches learned about a position.
#pragma once

#include <algorithm>
#include <vector>

#ifdef _MSC_VER
#include <xmmintrin.h>
#endif

#include "types.h"

namespace remora {

// Bits, so that EXACT is both an upper and a lower bound.
enum Bound : uint8_t { NO_BOUND, UPPER, LOWER, EXACT };

// The default value means "nothing known".
struct HashEntry {
    uint32_t check = 0;
    uint16_t move = 0;
    int16_t score = 0;  // mate scores count from this position, not from the root
    int16_t eval = NO_SCORE;
    int8_t depth = -128;
    uint8_t info = 0;  // bits 0-1 bound, 2 was on a principal variation, 3-7 generation

    Bound bound() const { return Bound(info & 3); }
    bool was_pv() const { return info & 4; }
};

class HashTable {
   public:
    void resize(size_t mb) {
        buckets_.assign(std::max<size_t>(1, mb * 1024 * 1024 / sizeof(Bucket)), Bucket{});
        buckets_.shrink_to_fit();
    }
    void clear() { std::fill(buckets_.begin(), buckets_.end(), Bucket{}); }
    void next_generation() { generation_ = uint8_t(generation_ + 8); }

    void prefetch(Key key) const {
#ifdef _MSC_VER
        _mm_prefetch(reinterpret_cast<const char*>(&bucket(key)), _MM_HINT_T0);
#else
        __builtin_prefetch(&bucket(key));
#endif
    }

    HashEntry probe(Key key) const {
        for (const HashEntry& e : bucket(key).entries)
            if (e.check == uint32_t(key)) return e;
        return {};
    }

    void store(Key key, Move move, int score, int eval, int depth, Bound bound, bool pv) {
        Bucket& b = buckets_[index(key)];
        const uint32_t check = uint32_t(key);
        HashEntry* slot = &b.entries[0];
        for (HashEntry& e : b.entries) {
            if (e.check == check) {
                slot = &e;
                break;
            }
            if (value(e) < value(*slot)) slot = &e;
        }
        if (slot->check == check) {
            if (!move) move = Move::from_raw(slot->move);
            // A much deeper result of this search is worth more than a fresh shallow one.
            if (bound != EXACT && age(*slot) == 0 && depth + 4 < slot->depth) {
                slot->move = move.raw();
                return;
            }
        }
        *slot = {check,           move.raw(), int16_t(score), int16_t(eval), int8_t(std::min(depth, 127)),
                 uint8_t(generation_ | (pv ? 4 : 0) | bound)};
    }

   private:
    struct alignas(64) Bucket {
        HashEntry entries[5];
    };
    static_assert(sizeof(HashEntry) == 12 && sizeof(Bucket) == 64);

    // The index uses the high half of the key and `check` the low half.
    size_t index(Key key) const { return size_t(((key >> 32) * buckets_.size()) >> 32); }
    const Bucket& bucket(Key key) const { return buckets_[index(key)]; }

    int age(const HashEntry& e) const { return uint8_t(generation_ - (e.info & 0xF8)); }  // 8 per search
    int value(const HashEntry& e) const { return e.depth - age(e); }

    std::vector<Bucket> buckets_;
    uint8_t generation_ = 0;
};

}  // namespace remora
