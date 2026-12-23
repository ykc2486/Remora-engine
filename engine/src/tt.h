// Lockless shared transposition table (XOR-keyed atomic slots for Lazy SMP).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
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
    uint16_t move = 0;
    int16_t score = 0;  // mate scores count from this position, not from the root
    int16_t eval = NO_SCORE;
    int8_t depth = -128;
    uint8_t info = 0;  // bits 0-1 bound, 2 was on a principal variation, 3-7 generation

    Bound bound() const { return Bound(info & 3); }
    bool was_pv() const { return (info & 4) != 0; }
};

class HashTable {
   public:
    void resize(size_t mb) {
        const size_t count = std::max<size_t>(1, mb * 1024 * 1024 / sizeof(Bucket));
        buckets_ = std::vector<Bucket>(count);
    }
    void clear() {
        for (Bucket& b : buckets_) {
            for (Slot& s : b.slots) {
                s.key_xor.store(0, std::memory_order_relaxed);
                s.data.store(0, std::memory_order_relaxed);
            }
        }
    }
    void next_generation() {
        generation_.store(uint8_t(generation_.load(std::memory_order_relaxed) + 8),
                          std::memory_order_relaxed);
    }

    void prefetch(Key key) const {
        if (buckets_.empty()) return;
#ifdef _MSC_VER
        _mm_prefetch(reinterpret_cast<const char*>(&bucket(key)), _MM_HINT_T0);
#else
        __builtin_prefetch(&bucket(key));
#endif
    }

    HashEntry probe(Key key) const {
        if (buckets_.empty()) return {};
        for (const Slot& s : bucket(key).slots) {
            const uint64_t d = s.data.load(std::memory_order_relaxed);
            const uint64_t k = s.key_xor.load(std::memory_order_relaxed);
            if ((k ^ d) == key && d != 0) return unpack(d);
        }
        return {};
    }

    void store(Key key, Move move, int score, int eval, int depth, Bound bound, bool pv) {
        if (buckets_.empty()) return;
        Bucket& b = buckets_[index(key)];
        const uint8_t gen = generation_.load(std::memory_order_relaxed);

        Slot* target = &b.slots[0];
        HashEntry target_entry{};
        bool matched = false;
        int worst_value = 100000;

        for (Slot& s : b.slots) {
            const uint64_t d = s.data.load(std::memory_order_relaxed);
            const uint64_t k = s.key_xor.load(std::memory_order_relaxed);
            if ((k ^ d) == key && d != 0) {
                target = &s;
                target_entry = unpack(d);
                matched = true;
                break;
            }
            const HashEntry e = d ? unpack(d) : HashEntry{};
            const int v = d ? value(e, gen) : -10000;
            if (v < worst_value) {
                worst_value = v;
                target = &s;
                target_entry = e;
            }
        }

        if (matched) {
            if (!move) move = Move::from_raw(target_entry.move);
            // A much deeper result of this search is worth more than a fresh shallow one.
            if (bound != EXACT && age(target_entry, gen) == 0 && depth + 4 < target_entry.depth) {
                target_entry.move = move.raw();
                const uint64_t packed = pack(target_entry);
                target->key_xor.store(key ^ packed, std::memory_order_relaxed);
                target->data.store(packed, std::memory_order_relaxed);
                return;
            }
        }

        const HashEntry fresh{
            move.raw(),
            int16_t(score),
            int16_t(eval),
            int8_t(std::min(depth, 127)),
            uint8_t(gen | (pv ? 4 : 0) | bound),
        };
        const uint64_t packed = pack(fresh);
        target->key_xor.store(key ^ packed, std::memory_order_relaxed);
        target->data.store(packed, std::memory_order_relaxed);
    }

   private:
    struct Slot {
        std::atomic<uint64_t> key_xor{0};
        std::atomic<uint64_t> data{0};

        Slot() = default;
        Slot(const Slot& o)
            : key_xor(o.key_xor.load(std::memory_order_relaxed)),
              data(o.data.load(std::memory_order_relaxed)) {}
        Slot& operator=(const Slot& o) {
            key_xor.store(o.key_xor.load(std::memory_order_relaxed), std::memory_order_relaxed);
            data.store(o.data.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };

    struct alignas(64) Bucket {
        Slot slots[4];
    };
    static_assert(sizeof(Slot) == 16 && sizeof(Bucket) == 64);

    static uint64_t pack(const HashEntry& e) {
        return uint64_t(e.move) | (uint64_t(uint16_t(e.score)) << 16) |
               (uint64_t(uint16_t(e.eval)) << 32) | (uint64_t(uint8_t(e.depth)) << 48) |
               (uint64_t(e.info) << 56);
    }

    static HashEntry unpack(uint64_t d) {
        return {
            uint16_t(d & 0xFFFFu),
            int16_t((d >> 16) & 0xFFFFu),
            int16_t((d >> 32) & 0xFFFFu),
            int8_t((d >> 48) & 0xFFu),
            uint8_t((d >> 56) & 0xFFu),
        };
    }

    size_t index(Key key) const { return size_t(((key >> 32) * buckets_.size()) >> 32); }
    const Bucket& bucket(Key key) const { return buckets_[index(key)]; }

    static int age(const HashEntry& e, uint8_t gen) { return uint8_t(gen - (e.info & 0xF8)); }
    static int value(const HashEntry& e, uint8_t gen) { return e.depth - age(e, gen); }

    std::vector<Bucket> buckets_;
    std::atomic<uint8_t> generation_{0};
};

}  // namespace remora
