#pragma once
// Lock-free zero-copy shared-memory dealer rings, NUMA pinning, IPC, and bit packing.

#include "gdn2pc/config.hpp"

namespace gdn2pc {
struct ShmRing {
    static constexpr std::size_t kSlots = 4;
    static constexpr std::size_t kSlotBytes = 36ULL << 20; // > KeyTile(32768) * 1025B
    alignas(64) std::atomic<std::uint64_t> prod_seq{0};
    alignas(64) std::atomic<std::uint64_t> cons_seq{0};
    alignas(64) std::atomic<bool> failed{false};
    alignas(64) std::size_t slot_len[kSlots]{};
    alignas(64) std::uint8_t data[kSlots][kSlotBytes];

    static ShmRing* create() {
        void* mem = mmap(nullptr, sizeof(ShmRing), PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        check(mem != MAP_FAILED, "mmap ShmRing failed");
        return new (mem) ShmRing();
    }
    static void destroy(ShmRing* r) {
        if (r) {
            r->~ShmRing();
            munmap(r, sizeof(ShmRing));
        }
    }
    std::uint8_t* produce_acquire(std::size_t bytes) {
        check(bytes <= kSlotBytes, "ShmRing tile exceeds kSlotBytes");
        const std::uint64_t seq = prod_seq.load(std::memory_order_relaxed);
        int spins = 0;
        while (seq - cons_seq.load(std::memory_order_acquire) >= kSlots) {
            if (failed.load(std::memory_order_acquire))
                throw std::runtime_error("ShmRing aborted by party");
            if (++spins < 2000)
                cpu_pause();
            else
                std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        slot_len[seq % kSlots] = bytes;
        return data[seq % kSlots];
    }
    void produce_commit() {
        const std::uint64_t seq = prod_seq.load(std::memory_order_relaxed);
        prod_seq.store(seq + 1, std::memory_order_release);
    }
    const std::uint8_t* consume_acquire(std::size_t expected_bytes) {
        const std::uint64_t seq = cons_seq.load(std::memory_order_relaxed);
        int spins = 0;
        while (prod_seq.load(std::memory_order_acquire) <= seq) {
            if (failed.load(std::memory_order_acquire))
                throw std::runtime_error("ShmRing aborted by dealer");
            if (++spins < 2000)
                cpu_pause();
            else
                std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        check(slot_len[seq % kSlots] == expected_bytes, "ShmRing byte length mismatch");
        return data[seq % kSlots];
    }
    void consume_release() {
        const std::uint64_t seq = cons_seq.load(std::memory_order_relaxed);
        cons_seq.store(seq + 1, std::memory_order_release);
    }
};

W get64(const std::uint8_t* data) {
    W x;
    std::memcpy(&x, data, sizeof(x));
    return x;
}
void put64(std::uint8_t* data, W x) {
    std::memcpy(data, &x, sizeof(x));
}

void pack_into(std::uint8_t* dst, const Words& values, int width) {
    const std::size_t n = values.size();
    const std::size_t bytes = (n * width + 7) / 8;
    if (width == 64) {
        std::memcpy(dst, values.data(), bytes);
        return;
    }
    if (width == 48) {
        parallel_for(n, 8192, [&](std::size_t i) {
            const W x = values[i];
            auto* out = dst + 6 * i;
            out[0] = static_cast<std::uint8_t>(x);
            out[1] = static_cast<std::uint8_t>(x >> 8);
            out[2] = static_cast<std::uint8_t>(x >> 16);
            out[3] = static_cast<std::uint8_t>(x >> 24);
            out[4] = static_cast<std::uint8_t>(x >> 32);
            out[5] = static_cast<std::uint8_t>(x >> 40);
        });
        return;
    }
    if (width == 1) {
        parallel_for(bytes, 4096, [&](std::size_t bi) {
            std::uint8_t b = 0;
            const std::size_t base = bi * 8;
            const std::size_t lim = std::min<std::size_t>(8, n - base);
            for (std::size_t k = 0; k < lim; ++k)
                b |= static_cast<std::uint8_t>((values[base + k] & 1) << k);
            dst[bi] = b;
        });
        return;
    }
    std::memset(dst, 0, bytes);
    std::size_t bit = 0;
    for (W x : values) {
        x &= low(width);
        for (int left = width; left > 0;) {
            const int offset = static_cast<int>(bit % 8);
            const int take = std::min(8 - offset, left);
            dst[bit / 8] |= static_cast<std::uint8_t>((x & low(take)) << offset);
            x >>= take;
            left -= take;
            bit += take;
        }
    }
}
Bytes pack(const Words& values, int width) {
    Bytes result((values.size() * width + 7) / 8);
    pack_into(result.data(), values, width);
    return result;
}
void accumulate(Words& result, const std::uint8_t* from, int width) {
    const std::size_t n = result.size();
    if (width == 64) {
        parallel_for(n, 16384, [&](std::size_t i) { result[i] += get64(from + 8 * i); });
        return;
    }
    if (width == 48) {
        constexpr W mask48 = (W{1} << 48) - 1;
        parallel_for(n, 8192, [&](std::size_t i) {
            const auto* p = from + 6 * i;
            const W x = W{p[0]} | (W{p[1]} << 8) | (W{p[2]} << 16) | (W{p[3]} << 24) |
                        (W{p[4]} << 32) | (W{p[5]} << 40);
            result[i] = (result[i] + x) & mask48;
        });
        return;
    }
    if (width == 1) {
        parallel_for(n, 16384, [&](std::size_t i) {
            result[i] = (result[i] + ((from[i >> 3] >> (i & 7)) & 1)) & 1;
        });
        return;
    }
    std::size_t bit = 0;
    for (W& value : result) {
        W x = 0;
        for (int consumed = 0; consumed < width;) {
            const int offset = static_cast<int>(bit % 8);
            const int take = std::min(8 - offset, width - consumed);
            x |= (W{from[bit / 8]} >> offset & low(take)) << consumed;
            consumed += take;
            bit += take;
        }
        value = (value + x) & low(width);
    }
}

} // namespace gdn2pc
