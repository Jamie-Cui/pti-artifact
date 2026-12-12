// Day 6. Multi-GPU + Zero-Copy SHM + GPU-Dealer + Optional Gap-ARS optimized 2PC engine.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <functional>
#include <list>
#include <map>
#include <new>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__VAES__) && defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AES__)
#include <wmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_AES)
#include <arm_neon.h>
#endif

#ifdef USE_CUDA
#include "day6_gpu_backend.h"
#endif

namespace {
using W = std::uint64_t;
using Words = std::vector<W>;
using Bytes = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr int F = 16, B = 128, D = 128;
constexpr W One = W{1} << F;
constexpr std::size_t KeyTile = 32768;
bool use_gpu = false;
bool use_gpu_dcf = false;
bool use_gpu_dealer = false;
bool use_gap_ars = false;
bool use_shm = true;
bool pin_shm = false;
bool pin_cpus = false;
int gpu_device = -1;
int dealer_threads = 0;
int e2e_layers = 24;
constexpr int E2E_HIDDEN = 1024;
constexpr int E2E_FFN = 3584;
constexpr int E2E_VOCAB = 248320;
constexpr int E2E_GDN_HEADS = 16;
constexpr int E2E_ATTN_Q_HEADS = 8;
constexpr int E2E_ATTN_KV_HEADS = 2;
constexpr int E2E_ATTN_DIM = 256;
constexpr int E2E_ROPE_DIM = 64;
#ifdef __linux__
std::size_t cache_limit_bytes = std::size_t{16} << 30;
#else
std::size_t cache_limit_bytes = std::size_t{2} << 30;
#endif

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
constexpr W low(int width) {
    return width == 64 ? ~W{0} : (W{1} << width) - 1;
}
W sign_extend(W x, int width) {
    const W sign = W{1} << (width - 1);
    return (x ^ sign) - sign;
}
W nearest(W x) {
    return sign_extend((x + One / 2) >> F, 64 - F);
}
W distance(W a, W b) {
    if ((a >> 63) != (b >> 63))
        return (a >> 63) ? b - a : a - b;
    return a >= b ? a - b : b - a;
}
int bit_width(std::size_t n) {
    int width = 0;
    while (n) {
        ++width;
        n >>= 1;
    }
    return width;
}
template <class Fn> void parallel_for(std::size_t n, std::size_t grain, Fn fn) {
#ifndef _OPENMP
    (void)grain;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= grain)
#endif
    for (std::size_t i = 0; i < n; ++i)
        fn(i);
}

void io(int fd, void* data, std::size_t n, bool writing) {
    auto* p = static_cast<std::uint8_t*>(data);
    while (n) {
        const auto done = writing ? ::send(fd, p, n, 0) : ::recv(fd, p, n, 0);
        if (done < 0 && errno == EINTR)
            continue;
        if (done <= 0)
            throw std::runtime_error(writing ? "socket send failed" : "socket closed during receive");
        p += done;
        n -= static_cast<std::size_t>(done);
    }
}
void send_bytes(int fd, const void* data, std::size_t n) {
    io(fd, const_cast<void*>(data), n, true);
}
void recv_bytes(int fd, void* data, std::size_t n) {
    io(fd, data, n, false);
}
template <class T> void send_object(int fd, const T& x) {
    send_bytes(fd, &x, sizeof(x));
}
template <class T> void recv_object(int fd, T& x) {
    recv_bytes(fd, &x, sizeof(x));
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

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

using Key = std::array<std::uint32_t, 8>;
#if !defined(__AES__) && !(defined(__aarch64__) && defined(__ARM_FEATURE_AES))
std::uint32_t rotl(std::uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}
void quarter(std::array<std::uint32_t, 16>& x, int a, int b, int c, int d) {
    x[a] += x[b];
    x[d] = rotl(x[d] ^ x[a], 16);
    x[c] += x[d];
    x[b] = rotl(x[b] ^ x[c], 12);
    x[a] += x[b];
    x[d] = rotl(x[d] ^ x[a], 8);
    x[c] += x[d];
    x[b] = rotl(x[b] ^ x[c], 7);
}
std::array<std::uint32_t, 16> chacha(const Key& key, W counter) {
    std::array<std::uint32_t, 16> x = {0x61707865,
                                       0x3320646e,
                                       0x79622d32,
                                       0x6b206574,
                                       key[0],
                                       key[1],
                                       key[2],
                                       key[3],
                                       key[4],
                                       key[5],
                                       key[6],
                                       key[7],
                                       static_cast<std::uint32_t>(counter),
                                       static_cast<std::uint32_t>(counter >> 32),
                                       0,
                                       0};
    const auto input = x;
    for (int i = 0; i < 10; ++i) {
        quarter(x, 0, 4, 8, 12);
        quarter(x, 1, 5, 9, 13);
        quarter(x, 2, 6, 10, 14);
        quarter(x, 3, 7, 11, 15);
        quarter(x, 0, 5, 10, 15);
        quarter(x, 1, 6, 11, 12);
        quarter(x, 2, 7, 8, 13);
        quarter(x, 3, 4, 9, 14);
    }
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += input[i];
    return x;
}
#endif

#if defined(__AES__) || (defined(__aarch64__) && defined(__ARM_FEATURE_AES))
constexpr std::uint8_t PrgSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16};

struct Prg {
    explicit Prg(const Key& k = {}) {
        std::memcpy(rk[0], k.data(), 16);
        nonce = W{k[4]} | (W{k[5]} << 32);
        constexpr std::uint8_t rcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36};
        for (int r = 1; r <= 10; ++r) {
            std::uint8_t t[4] = {PrgSbox[rk[r - 1][13]], PrgSbox[rk[r - 1][14]],
                                 PrgSbox[rk[r - 1][15]], PrgSbox[rk[r - 1][12]]};
            t[0] ^= rcon[r - 1];
            for (int i = 0; i < 4; ++i)
                rk[r][i] = rk[r - 1][i] ^ t[i];
            for (int i = 4; i < 16; ++i)
                rk[r][i] = rk[r - 1][i] ^ rk[r][i - 4];
        }
    }
    static Key entropy() {
        std::random_device random;
        Key k{};
        for (auto& word : k)
            word = random();
        return k;
    }
    void refill() {
#if defined(__VAES__) && defined(__AVX512F__)
        const __m512i ctr = _mm512_set_epi64(
            static_cast<long long>(nonce), static_cast<long long>(counter + 3),
            static_cast<long long>(nonce), static_cast<long long>(counter + 2),
            static_cast<long long>(nonce), static_cast<long long>(counter + 1),
            static_cast<long long>(nonce), static_cast<long long>(counter));
        counter += 4;
        auto x = _mm512_xor_si512(ctr, _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[0]))));
        for (int r = 1; r < 10; ++r)
            x = _mm512_aesenc_epi128(x, _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[r]))));
        x = _mm512_aesenclast_epi128(x, _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[10]))));
        _mm512_storeu_si512(reinterpret_cast<void*>(buffer.data()), x);
#elif defined(__AES__)
        const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[0]));
        __m128i b0 = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(nonce), static_cast<long long>(counter)), k0);
        __m128i b1 = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(nonce), static_cast<long long>(counter + 1)), k0);
        __m128i b2 = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(nonce), static_cast<long long>(counter + 2)), k0);
        __m128i b3 = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(nonce), static_cast<long long>(counter + 3)), k0);
        counter += 4;
        for (int r = 1; r < 10; ++r) {
            const __m128i kr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[r]));
            b0 = _mm_aesenc_si128(b0, kr);
            b1 = _mm_aesenc_si128(b1, kr);
            b2 = _mm_aesenc_si128(b2, kr);
            b3 = _mm_aesenc_si128(b3, kr);
        }
        const __m128i k10 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rk[10]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer.data() + 0), _mm_aesenclast_si128(b0, k10));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer.data() + 2), _mm_aesenclast_si128(b1, k10));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer.data() + 4), _mm_aesenclast_si128(b2, k10));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer.data() + 6), _mm_aesenclast_si128(b3, k10));
#elif defined(__aarch64__) && defined(__ARM_FEATURE_AES)
        for (int b = 0; b < 4; ++b) {
            W blk[2] = {counter++, nonce};
            auto x = vld1q_u8(reinterpret_cast<const std::uint8_t*>(blk));
            for (int r = 0; r < 9; ++r)
                x = vaesmcq_u8(vaeseq_u8(x, vld1q_u8(rk[r])));
            x = veorq_u8(vaeseq_u8(x, vld1q_u8(rk[9])), vld1q_u8(rk[10]));
            vst1q_u8(reinterpret_cast<std::uint8_t*>(buffer.data() + 2 * b), x);
        }
#endif
        offset = 0;
    }
    W next() {
        if (offset == buffer.size())
            refill();
        return buffer[offset++];
    }
    Key subkey() {
        Key result{};
        for (std::size_t i = 0; i < result.size(); i += 2) {
            const W x = next();
            result[i] = static_cast<std::uint32_t>(x);
            result[i + 1] = static_cast<std::uint32_t>(x >> 32);
        }
        return result;
    }
    alignas(16) std::uint8_t rk[11][16]{};
    std::array<W, 8> buffer{};
    W nonce = 0, counter = 0;
    std::size_t offset = buffer.size();
};
#else
struct Prg {
    explicit Prg(const Key& key = {}) : key(key) {}
    static Key entropy() {
        std::random_device random;
        Key key{};
        for (auto& word : key)
            word = random();
        return key;
    }
    W next() {
        if (offset == buffer.size()) {
            buffer = chacha(key, counter++);
            offset = 0;
        }
        const W result = W{buffer[offset]} | W{buffer[offset + 1]} << 32;
        offset += 2;
        return result;
    }
    Key subkey() {
        Key result{};
        for (std::size_t i = 0; i < result.size(); i += 2) {
            const W x = next();
            result[i] = static_cast<std::uint32_t>(x);
            result[i + 1] = static_cast<std::uint32_t>(x >> 32);
        }
        return result;
    }
    Key key;
    std::array<std::uint32_t, 16> buffer{};
    W counter = 0;
    std::size_t offset = buffer.size();
};
#endif

struct Seed {
    W a, b;
};
Seed operator^(Seed x, Seed y) {
    return {x.a ^ y.a, x.b ^ y.b};
}
Seed read_seed(const std::uint8_t* p) {
    return {get64(p), get64(p + 8)};
}
void write_seed(std::uint8_t* p, Seed s) {
    put64(p, s.a);
    put64(p + 8, s.b);
}

#if defined(__AES__) || (defined(__aarch64__) && defined(__ARM_FEATURE_AES))
// Expanded all-zero AES-128 key. The fixed-key PRG uses Davies–Meyer
// feedforward. Domain separation is in the low bits cleared in tree seeds.
alignas(16) constexpr std::uint8_t AesKeys[11][16] = {
    {0},
    {0x62, 0x63, 0x63, 0x63, 0x62, 0x63, 0x63, 0x63, 0x62, 0x63, 0x63, 0x63, 0x62, 0x63, 0x63, 0x63},
    {0x9b, 0x98, 0x98, 0xc9, 0xf9, 0xfb, 0xfb, 0xaa, 0x9b, 0x98, 0x98, 0xc9, 0xf9, 0xfb, 0xfb, 0xaa},
    {0x90, 0x97, 0x34, 0x50, 0x69, 0x6c, 0xcf, 0xfa, 0xf2, 0xf4, 0x57, 0x33, 0x0b, 0x0f, 0xac, 0x99},
    {0xee, 0x06, 0xda, 0x7b, 0x87, 0x6a, 0x15, 0x81, 0x75, 0x9e, 0x42, 0xb2, 0x7e, 0x91, 0xee, 0x2b},
    {0x7f, 0x2e, 0x2b, 0x88, 0xf8, 0x44, 0x3e, 0x09, 0x8d, 0xda, 0x7c, 0xbb, 0xf3, 0x4b, 0x92, 0x90},
    {0xec, 0x61, 0x4b, 0x85, 0x14, 0x25, 0x75, 0x8c, 0x99, 0xff, 0x09, 0x37, 0x6a, 0xb4, 0x9b, 0xa7},
    {0x21, 0x75, 0x17, 0x87, 0x35, 0x50, 0x62, 0x0b, 0xac, 0xaf, 0x6b, 0x3c, 0xc6, 0x1b, 0xf0, 0x9b},
    {0x0e, 0xf9, 0x03, 0x33, 0x3b, 0xa9, 0x61, 0x38, 0x97, 0x06, 0x0a, 0x04, 0x51, 0x1d, 0xfa, 0x9f},
    {0xb1, 0xd4, 0xd8, 0xe2, 0x8a, 0x7d, 0xb9, 0xda, 0x1d, 0x7b, 0xb3, 0xde, 0x4c, 0x66, 0x49, 0x41},
    {0xb4, 0xef, 0x5b, 0xcb, 0x3e, 0x92, 0xe2, 0x11, 0x23, 0xe9, 0x51, 0xcf, 0x6f, 0x8f, 0x18, 0x8e}};
#endif

Seed expand(Seed seed, unsigned domain) {
    seed.a |= domain;
#if defined(__AES__)
    __m128i input;
    std::memcpy(&input, &seed, sizeof(input));
    auto x = input;
    for (int i = 1; i < 10; ++i)
        x = _mm_aesenc_si128(x, _mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[i])));
    x = _mm_xor_si128(input,
                      _mm_aesenclast_si128(x, _mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[10]))));
    std::memcpy(&seed, &x, sizeof(seed));
    return seed;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_AES)
    const auto input = vld1q_u8(reinterpret_cast<const std::uint8_t*>(&seed));
    auto x = input;
    for (int i = 0; i < 9; ++i)
        x = vaesmcq_u8(vaeseq_u8(x, vld1q_u8(AesKeys[i])));
    x = veorq_u8(veorq_u8(input, vld1q_u8(AesKeys[10])), vaeseq_u8(x, vld1q_u8(AesKeys[9])));
    vst1q_u8(reinterpret_cast<std::uint8_t*>(&seed), x);
    return seed;
#else
    Key key{};
    std::memcpy(key.data(), &seed, sizeof(seed));
    std::copy_n(key.begin(), 4, key.begin() + 4);
    const auto x = chacha(key, 0);
    return {W{x[0]} | W{x[1]} << 32, W{x[2]} | W{x[3]} << 32};
#endif
}

std::array<Seed, 4> expand4(Seed s0, unsigned d0, Seed s1, unsigned d1, Seed s2, unsigned d2, Seed s3,
                            unsigned d3) {
#if defined(__VAES__) && defined(__AVX512F__)
    s0.a |= d0;
    s1.a |= d1;
    s2.a |= d2;
    s3.a |= d3;
    const __m512i input = _mm512_set_epi64(s3.b, s3.a, s2.b, s2.a, s1.b, s1.a, s0.b, s0.a);
    auto x = input;
    for (int i = 1; i < 10; ++i)
        x = _mm512_aesenc_epi128(
            x, _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[i]))));
    x = _mm512_xor_si512(
        input, _mm512_aesenclast_epi128(
                   x, _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[10])))));
    alignas(64) std::array<Seed, 4> out{};
    _mm512_store_si512(reinterpret_cast<void*>(out.data()), x);
    return out;
#else
    return {expand(s0, d0), expand(s1, d1), expand(s2, d2), expand(s3, d3)};
#endif
}

struct Node {
    Seed seed;
    unsigned control;
};
struct Edge {
    Node node;
    unsigned value;
};

Edge branch(Node parent, unsigned bit, Seed correction) {
    Seed raw = expand(parent.seed, bit);
    const unsigned ctl = (raw.a & 1) ^ (parent.control & (correction.a >> bit));
    const unsigned value = ((raw.a >> 1) & 1) ^ (parent.control & (correction.a >> (bit + 2)));
    raw.a &= ~W{15};
    correction.a &= ~W{15};
    if (parent.control)
        raw = raw ^ correction;
    return {{raw, ctl & 1}, value & 1};
}

std::size_t tree_bytes(int width) {
    return 16 * (static_cast<std::size_t>(width) + 1);
}

// Generate a common correction tree. In DCF mode each edge carries an XOR
// contribution, set to one on the branch leaving the threshold toward zero.
std::array<Node, 2> generate_tree(std::uint8_t* a, std::uint8_t* b, Prg& rng, W target, int width,
                                  bool compare) {
    std::array<Node, 2> nodes{
        {{{rng.next() & ~W{15}, rng.next()}, 0}, {{rng.next() & ~W{15}, rng.next()}, 1}}};
    write_seed(a, nodes[0].seed);
    write_seed(b, nodes[1].seed);
    for (int level = 0; level < width; ++level) {
        const unsigned keep = static_cast<unsigned>(target >> (width - level - 1)) & 1;
        const unsigned lose = 1 ^ keep;
        const auto [lost0, lost1, kept0, kept1] =
            expand4(nodes[0].seed, lose, nodes[1].seed, lose, nodes[0].seed, keep, nodes[1].seed, keep);
        Seed cw = lost0 ^ lost1;
        cw.a &= ~W{15};
        cw.a |= ((lost0.a ^ lost1.a) & 1) << lose;
        cw.a |= (((kept0.a ^ kept1.a) & 1) ^ 1) << keep;
        if (compare) {
            cw.a |= (((lost0.a ^ lost1.a) >> 1 & 1) ^ keep) << (lose + 2);
            cw.a |= ((kept0.a ^ kept1.a) >> 1 & 1) << (keep + 2);
        }
        write_seed(a + 16 * (level + 1), cw);
        write_seed(b + 16 * (level + 1), cw);
        for (int party = 0; party < 2; ++party) {
            const auto parent = nodes[party];
            Seed child = party ? kept1 : kept0;
            const unsigned control = static_cast<unsigned>((child.a ^ (parent.control * (cw.a >> keep))) & 1);
            child.a &= ~W{15};
            if (parent.control)
                child = child ^ Seed{cw.a & ~W{15}, cw.b};
            nodes[party] = {child, control};
        }
    }
    return nodes;
}
W compare_share(const std::uint8_t* key, int party, W x, int width) {
    Node node{read_seed(key), static_cast<unsigned>(party)};
    unsigned result = 0;
    for (int level = 0; level < width; ++level) {
        const unsigned bit = static_cast<unsigned>(x >> (width - level - 1)) & 1;
        const Edge step = branch(node, bit, read_seed(key + 16 * (level + 1)));
        result ^= step.value;
        node = step.node;
    }
    return result;
}

void compare_share4(const std::uint8_t* k0, const std::uint8_t* k1, const std::uint8_t* k2,
                    const std::uint8_t* k3, int party, W x0, W x1, W x2, W x3, int width,
                    unsigned out[4]) {
    const std::uint8_t* ks[4] = {k0, k1, k2, k3};
    const W xs[4] = {x0, x1, x2, x3};
    Seed s[4] = {read_seed(k0), read_seed(k1), read_seed(k2), read_seed(k3)};
    unsigned ctl[4] = {static_cast<unsigned>(party), static_cast<unsigned>(party),
                       static_cast<unsigned>(party), static_cast<unsigned>(party)};
    out[0] = out[1] = out[2] = out[3] = 0;
    for (int level = 0; level < width; ++level) {
        const int shift = width - level - 1;
        const unsigned b0 = static_cast<unsigned>(xs[0] >> shift) & 1;
        const unsigned b1 = static_cast<unsigned>(xs[1] >> shift) & 1;
        const unsigned b2 = static_cast<unsigned>(xs[2] >> shift) & 1;
        const unsigned b3 = static_cast<unsigned>(xs[3] >> shift) & 1;
        const auto raw = expand4(s[0], b0, s[1], b1, s[2], b2, s[3], b3);
        const unsigned bits[4] = {b0, b1, b2, b3};
        const std::size_t off = 16 * (static_cast<std::size_t>(level) + 1);
        for (int j = 0; j < 4; ++j) {
            Seed corr = read_seed(ks[j] + off);
            Seed r = raw[j];
            const unsigned bit = bits[j];
            const unsigned c = ctl[j];
            const unsigned nctl = static_cast<unsigned>((r.a & 1) ^ (c & (corr.a >> bit)));
            const unsigned val = static_cast<unsigned>(((r.a >> 1) & 1) ^ (c & (corr.a >> (bit + 2))));
            out[j] ^= val & 1;
            r.a &= ~W{15};
            corr.a &= ~W{15};
            if (c)
                r = r ^ corr;
            s[j] = r;
            ctl[j] = nctl & 1;
        }
    }
}

void generate_point(std::uint8_t* a, std::uint8_t* b, Prg& rng, W target, int width) {
    const auto nodes = generate_tree(a, b, rng, target, width, false);
    const W cw = 1 - expand(nodes[0].seed, 2).b + expand(nodes[1].seed, 2).b;
    const W signed_cw = nodes[1].control ? W{0} - cw : cw;
    put64(a + tree_bytes(width), signed_cw);
    put64(b + tree_bytes(width), signed_cw);
}
W lut_sum(Node node, const std::uint8_t* path, int levels, W index, W opened, W mask, W cw,
          const Words& table) {
    if (levels == 0) {
        const W share = expand(node.seed, 2).b + node.control * cw;
        return share * table[(opened - index) & mask];
    }
    if (levels == 2) {
        const Seed c0 = read_seed(path);
        const Seed c1 = read_seed(path + 16);
        const Node n0 = branch(node, 0, c0).node;
        const Node n1 = branch(node, 1, c0).node;
        const auto r = expand4(n0.seed, 0, n0.seed, 1, n1.seed, 0, n1.seed, 1);
        const Seed c1m{c1.a & ~W{15}, c1.b};
        Node g[4];
        const Node parents[2] = {n0, n1};
        for (int p = 0; p < 2; ++p) {
            for (int b = 0; b < 2; ++b) {
                Seed raw = r[2 * p + b];
                const unsigned ctl = (raw.a & 1) ^ (parents[p].control & (c1.a >> b));
                raw.a &= ~W{15};
                if (parents[p].control)
                    raw = raw ^ c1m;
                g[2 * p + b] = {raw, ctl & 1};
            }
        }
        const auto leaves = expand4(g[0].seed, 2, g[1].seed, 2, g[2].seed, 2, g[3].seed, 2);
        W sum = 0;
        for (int k = 0; k < 4; ++k) {
            const W share = leaves[k].b + g[k].control * cw;
            sum += share * table[(opened - (index * 4 + k)) & mask];
        }
        return sum;
    }
    const Seed corr = read_seed(path);
    return lut_sum(branch(node, 0, corr).node, path + 16, levels - 1, index * 2, opened, mask, cw, table) +
           lut_sum(branch(node, 1, corr).node, path + 16, levels - 1, index * 2 + 1, opened, mask, cw, table);
}

enum class Role { dealer, p0, p1, reference };

struct Matrix {
    int rows = 0, cols = 0;
    Words z, mask;
    Matrix() = default;
    Matrix(int r, int c, bool party)
        : rows(r), cols(c), z(static_cast<std::size_t>(r) * c), mask(party ? z.size() : 0) {}
    std::size_t size() const { return z.size(); }
};

void copy_cell(Matrix& dst, std::size_t i, const Matrix& src, std::size_t j) {
    dst.z[i] = src.z[j];
    if (!dst.mask.empty())
        dst.mask[i] = src.mask[j];
}
Matrix slice(const Matrix& x, int row, int rows, int col, int cols) {
    Matrix y(rows, cols, !x.mask.empty());
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            copy_cell(y, static_cast<std::size_t>(i) * cols + j, x,
                      static_cast<std::size_t>(row + i) * x.cols + col + j);
    return y;
}
void insert(Matrix& dst, int row, int col, const Matrix& src) {
    for (int i = 0; i < src.rows; ++i)
        for (int j = 0; j < src.cols; ++j)
            copy_cell(dst, static_cast<std::size_t>(row + i) * dst.cols + col + j, src,
                      static_cast<std::size_t>(i) * src.cols + j);
}
Matrix transpose(const Matrix& x) {
    Matrix y(x.cols, x.rows, !x.mask.empty());
    for (int i = 0; i < x.rows; ++i)
        for (int j = 0; j < x.cols; ++j)
            copy_cell(y, static_cast<std::size_t>(j) * x.rows + i, x,
                      static_cast<std::size_t>(i) * x.cols + j);
    return y;
}

struct Stats {
    W tx_bytes = 0, rx_bytes = 0, rounds = 0, ars_calls = 0, ars_batches = 0;
    W beaver_muls = 0, raw_open_elements = 0, thin_elements = 0, dealer_bytes = 0;
    W peak_rss_kb = 0;
    double online_s = 0, prep_s = 0, total_s = 0, pacing_wait_s = 0, exchange_s = 0;
    W scratch_extent_bytes = 0;
};

struct Bilinear {
    const Matrix& a;
    const Matrix& b;
    bool dot;
    int causal_start = -1;
    int rows() const { return dot ? a.rows : std::max(a.rows, b.rows); }
    int cols() const { return std::max(dot ? 0 : a.cols, b.cols); }
    std::size_t size() const {
        if (causal_start < 0)
            return static_cast<std::size_t>(rows()) * cols();
        return static_cast<std::size_t>(rows()) * (causal_start + 1) + rows() * (rows() - 1) / 2;
    }
};

std::size_t broadcast_index(const Matrix& x, int i, int j) {
    return static_cast<std::size_t>(x.rows == 1 ? 0 : i) * x.cols + (x.cols == 1 ? 0 : j);
}

// Each signed term is accumulated mod 2^64. Loop over contiguous columns to
// let the compiler vectorize and reuse the left operand across a cache line.
void product(Words& out, std::size_t offset, const Bilinear& gate, const Words& a, const Words& b, W sign) {
    const auto& lhs = gate.a;
    const auto& rhs = gate.b;
    const int rows = gate.rows(), cols = gate.cols();
    if (!gate.dot) {
        parallel_for(static_cast<std::size_t>(rows) * cols, 65536, [&](std::size_t i) {
            const int r = static_cast<int>(i / cols), c = static_cast<int>(i % cols);
            out[offset + i] += sign * a[broadcast_index(lhs, r, c)] * b[broadcast_index(rhs, r, c)];
        });
        return;
    }
#ifdef USE_CUDA
    if (use_gpu && day6_gpu::enabled() &&
        static_cast<std::size_t>(rows) * lhs.cols * cols >= (std::size_t{1} << 24)) {
        day6_gpu::matmul_mod64(out.data() + offset, gate.size(), a.data(), b.data(), rows, lhs.cols, cols,
                               gate.causal_start, sign);
        return;
    }
#endif
    if (gate.causal_start < 0 && rows == 1 && cols >= 4096) {
        parallel_for(cols, 1024, [&](std::size_t k) {
            W acc = 0;
            for (int j = 0; j < lhs.cols; ++j)
                acc += a[j] * b[static_cast<std::size_t>(j) * cols + k];
            out[offset + k] += sign * acc;
        });
        return;
    }
    parallel_for(rows, lhs.cols * cols >= 4096 ? 32 : 1024, [&](std::size_t i) {
        const bool causal = gate.causal_start >= 0;
        const auto start = causal ? i * (gate.causal_start + 1) + i * (i - 1) / 2 : i * cols;
        const int valid = causal ? gate.causal_start + static_cast<int>(i) + 1 : cols;
        auto* dst = out.data() + offset + start;
        for (int j = 0; j < lhs.cols; ++j) {
            const W x = a[i * lhs.cols + j] * sign;
            const auto* src = b.data() + static_cast<std::size_t>(j) * cols;
            for (int k = 0; k < valid; ++k)
                dst[k] += x * src[k];
        }
    });
}

struct Context {
    Role role;
    int peer;
    std::array<int, 2> dealer_fds;
    Prg rng;
    Stats stats{};
    std::array<ShmRing*, 2> shm_rings{{nullptr, nullptr}};

    bool party() const { return role == Role::p0 || role == Role::p1; }
    bool dealer() const { return role == Role::dealer; }
    bool reference() const { return role == Role::reference; }
    bool first() const { return role == Role::p0; }
    int id() const { return first() ? 0 : 1; }
    Matrix make(int r, int c) const { return Matrix(r, c, party()); }
    Matrix constant(int r, int c, W value) const {
        Matrix x = make(r, c);
        if (!dealer())
            std::fill(x.z.begin(), x.z.end(), value);
        return x;
    }
    void public_add(Matrix& x, W value) const {
        if (!dealer())
            for (W& z : x.z)
                z += value;
    }

    // Dealer generation is deterministic from one fresh private PRG key per
    // run. Parties receive only their own serialized record. The tile never
    // survives into the next request. Derived/local masks stay in each wire.
    template <class FillTile, class TakeTile>
    void records_batch(std::size_t count, std::size_t stride, FillTile fill_tile, TakeTile take_tile) {
        for (std::size_t begin = 0; begin < count; begin += KeyTile) {
            const auto n = std::min(KeyTile, count - begin);
            const std::size_t tile_bytes = n * stride;
            if (dealer()) {
                if (shm_rings[0] && shm_rings[1]) {
                    auto* a = shm_rings[0]->produce_acquire(tile_bytes);
                    auto* b = shm_rings[1]->produce_acquire(tile_bytes);
                    const auto start = Clock::now();
                    fill_tile(begin, n, a, b);
                    stats.prep_s += since(start);
                    shm_rings[0]->produce_commit();
                    shm_rings[1]->produce_commit();
                    stats.dealer_bytes += 2 * tile_bytes;
                } else {
                    const auto start = Clock::now();
                    Bytes a(tile_bytes), b(tile_bytes);
                    fill_tile(begin, n, a.data(), b.data());
                    stats.prep_s += since(start);
                    send_bytes(dealer_fds[0], a.data(), a.size());
                    send_bytes(dealer_fds[1], b.data(), b.size());
                    stats.dealer_bytes += a.size() + b.size();
                }
            } else if (party()) {
                if (shm_rings[0]) {
                    const auto start = Clock::now();
                    const auto* keys = shm_rings[0]->consume_acquire(tile_bytes);
                    stats.prep_s += since(start);
                    stats.dealer_bytes += tile_bytes;
                    take_tile(begin, n, keys);
                    shm_rings[0]->consume_release();
                } else {
                    const auto start = Clock::now();
                    Bytes keys(tile_bytes);
                    recv_bytes(dealer_fds[0], keys.data(), keys.size());
                    stats.prep_s += since(start);
                    stats.dealer_bytes += keys.size();
                    take_tile(begin, n, keys.data());
                }
            }
        }
    }

    template <class Make, class TakeTile>
    void records_tile(std::size_t count, std::size_t stride, Make fill, TakeTile take_tile) {
        records_batch(
            count, stride,
            [&](std::size_t begin, std::size_t n, std::uint8_t* a, std::uint8_t* b) {
                constexpr std::size_t grain = 64;
                std::vector<Key> keys((n + grain - 1) / grain);
                for (auto& key : keys)
                    key = rng.subkey();
                parallel_for(keys.size(), 16, [&](std::size_t tile) {
                    Prg local(keys[tile]);
                    const auto end = std::min(n, (tile + 1) * grain);
                    for (std::size_t i = tile * grain; i < end; ++i)
                        fill(begin + i, a + i * stride, b + i * stride, local);
                });
            },
            std::move(take_tile));
    }

    template <class Make, class Take>
    void records(std::size_t count, std::size_t stride, Make fill, Take take) {
        records_tile(count, stride, std::move(fill), [&](std::size_t begin, std::size_t n, const std::uint8_t* keys) {
            parallel_for(n, 512, [&](std::size_t i) { take(begin + i, keys + i * stride); });
        });
    }

    std::vector<Matrix> raw(const std::vector<Bilinear>& gates, bool fuse = false) {
        std::vector<Matrix> out;
        std::vector<std::size_t> offsets;
        std::size_t n = 0;
        for (const auto& gate : gates) {
            check(!gate.dot || gate.a.cols == gate.b.rows, "incompatible matrix product");
            offsets.push_back(fuse ? 0 : n);
            if (fuse && !out.empty()) {
                check(out.front().rows == gate.rows() && out.front().cols == gate.cols(),
                      "incompatible fusion");
            } else {
                out.push_back(gate.causal_start < 0 ? make(gate.rows(), gate.cols())
                                                    : make(1, static_cast<int>(gate.size())));
                n += out.back().size();
            }
            if (party())
                stats.beaver_muls += gate.size();
        }
        Words x(n), masks(party() ? n : 0);
        const auto mat_start = Clock::now();
        for (std::size_t i = 0; i < gates.size(); ++i) {
            const auto& gate = gates[i];
            const auto off = offsets[i];
            if (reference() || dealer() || first())
                product(x, off, gate, gate.a.z, gate.b.z, 1);
            if (party()) {
                product(x, off, gate, gate.a.mask, gate.b.z, W{0} - 1);
                product(x, off, gate, gate.a.z, gate.b.mask, W{0} - 1);
            }
        }
        if (dealer())
            stats.prep_s += since(mat_start);
        if (!reference()) {
            records(
                n, 16,
                [&](std::size_t i, auto* a, auto* b, Prg& random) {
                    const W mask = random.next(), share = random.next(), pad = random.next();
                    put64(a, pad);
                    put64(b, x[i] + mask - pad);
                    put64(a + 8, share);
                    put64(b + 8, mask - share);
                    x[i] = mask;
                },
                [&](std::size_t i, const auto* key) {
                    x[i] += get64(key);
                    masks[i] = get64(key + 8);
                });
            // Circuit batches these additive shares at their common dependency depth.
            if (party())
                stats.raw_open_elements += n;
        }
        std::size_t offset = 0;
        for (auto& m : out) {
            std::copy_n(x.begin() + offset, m.size(), m.z.begin());
            if (party())
                std::copy_n(masks.begin() + offset, m.size(), m.mask.begin());
            offset += m.size();
        }
        return out;
    }

    Matrix add(Matrix a, const Matrix& b, bool subtract = false) const {
        check(a.rows == b.rows && a.cols == b.cols, "incompatible sum");
        const W sign = subtract ? W{0} - 1 : 1;
        parallel_for(a.size(), 16384, [&](std::size_t i) { a.z[i] += sign * b.z[i]; });
        if (party())
            parallel_for(a.size(), 16384, [&](std::size_t i) { a.mask[i] += sign * b.mask[i]; });
        return a;
    }
    Matrix neg(Matrix x) const { return add(make(x.rows, x.cols), x, true); }
};

// Cold wires of a wide attention layer can exceed RAM. This process-private,
// unlinked scratch file holds only this role's own wire representation.
std::string scratch_dir;
struct Scratch {
    FILE* file = nullptr;
    std::map<std::size_t, std::vector<off_t>> free_slots;
    off_t end = 0;
    ~Scratch() {
        if (file)
            fclose(file);
    }
    void ensure() {
        if (file)
            return;
        const char* dir = scratch_dir.empty() ? std::getenv("TMPDIR") : scratch_dir.c_str();
        std::string pattern = std::string(dir && *dir ? dir : "/tmp") + "/day4-wire-XXXXXX";
        int fd = mkstemp(pattern.data());
        check(fd >= 0, "cannot create private scratch file");
        if (unlink(pattern.c_str()) != 0) {
            close(fd);
            throw std::runtime_error("cannot unlink private scratch");
        }
        file = fdopen(fd, "w+b");
        if (!file)
            close(fd);
        check(file, "cannot open scratch stream");
    }
    off_t reserve(std::size_t bytes) {
        ensure();
        auto& slots = free_slots[bytes];
        if (!slots.empty()) {
            auto off = slots.back();
            slots.pop_back();
            return off;
        }
        auto off = end;
        end += static_cast<off_t>(bytes);
        return off;
    }
    void position(off_t off) { check(fseeko(file, off, SEEK_SET) == 0, "scratch seek failed"); }
    void write(const Words& v) {
        check(v.empty() || fwrite(v.data(), sizeof(W), v.size(), file) == v.size(), "scratch write failed");
    }
    void read(Words& v) {
        check(v.empty() || fread(v.data(), sizeof(W), v.size(), file) == v.size(), "scratch read failed");
    }
};
struct Cell;
struct Cache {
    Scratch disk;
    std::list<Cell*> lru;
    std::size_t used = 0;
    void trim();
};
struct Cell {
    explicit Cell(Cache& cache) : cache(cache) {}
    Cache& cache;
    Matrix value;
    std::size_t words = 0, masks = 0;
    off_t slot = -1;
    bool resident = false, dirty = true;
    std::list<Cell*>::iterator pos;
    std::size_t bytes() const { return (words + masks) * sizeof(W); }
    ~Cell() {
        if (resident) {
            cache.used -= bytes();
            cache.lru.erase(pos);
        }
        if (slot >= 0)
            cache.disk.free_slots[bytes()].push_back(slot);
    }
    void store(Matrix x) {
        value = std::move(x);
        words = value.z.size();
        masks = value.mask.size();
        cache.used += bytes();
        cache.lru.push_back(this);
        pos = std::prev(cache.lru.end());
        resident = true;
    }
    Matrix& get() {
        if (!resident) {
            check(slot >= 0, "read before wire production");
            cache.disk.position(slot);
            value.z.resize(words);
            value.mask.resize(masks);
            cache.disk.read(value.z);
            cache.disk.read(value.mask);
            cache.used += bytes();
            cache.lru.push_back(this);
            pos = std::prev(cache.lru.end());
            resident = true;
        } else
            cache.lru.splice(cache.lru.end(), cache.lru, pos);
        return value;
    }
    void evict() {
        if (slot < 0)
            slot = cache.disk.reserve(bytes());
        if (dirty) {
            cache.disk.position(slot);
            cache.disk.write(value.z);
            cache.disk.write(value.mask);
            dirty = false;
        }
        Words{}.swap(value.z);
        Words{}.swap(value.mask);
        cache.used -= bytes();
        cache.lru.erase(pos);
        resident = false;
    }
};
void Cache::trim() {
    // Only between kernels: every operand is pinned for the duration of a kernel.
    while (used > cache_limit_bytes)
        lru.front()->evict();
}

struct Wire {
    int rows, cols, depth;
    std::shared_ptr<Cell> cell;
    Matrix& get() const { return cell->get(); }
};
struct Opening {
    Wire wire;
    int width;
};
struct Level {
    std::vector<std::function<void()>> local;
    std::vector<Opening> messages;
};
struct Pacing {
    double rtt_ms = 0, bw_mbps = 0;
    double model(W rounds, W wire) const {
        return rounds * rtt_ms / 1000 + (bw_mbps ? 8.0 * wire / (1e6 * bw_mbps) : 0);
    }
} pacing;

// Both directions advance independently. The sender never waits for a peer
// reply between segments. Freeze the outgoing stream before modifying shares.
void exchange(Context& ctx, Cache& cache, const std::vector<Opening>& messages) {
    if (!ctx.party() || messages.empty())
        return;
    std::size_t size = 0;
    for (const auto& m : messages)
        size += (static_cast<std::size_t>(m.wire.rows) * m.wire.cols * m.width + 7) / 8;
    if (!size)
        return;
    constexpr std::size_t segment = 1 << 20;
    Bytes packet;
    Scratch spool;
    if (size <= (std::size_t{2} << 30))
        packet.resize(size);
    else
        spool.ensure();
    std::size_t write_pos = 0;
    for (const auto& m : messages) {
        const auto& words = m.wire.get().z;
        const std::size_t nbytes = (words.size() * m.width + 7) / 8;
        if (spool.file) {
            auto bytes = pack(words, m.width);
            check(fwrite(bytes.data(), 1, bytes.size(), spool.file) == bytes.size(), "packet spill failed");
        } else {
            pack_into(packet.data() + write_pos, words, m.width);
            write_pos += nbytes;
        }
        cache.trim();
    }
    if (spool.file)
        spool.position(0);
    // Receive the whole stream before unpacking. Local ring arithmetic and
    // cache reloads therefore do not consume the emulated serialization delay.
    Scratch received_spool;
    Bytes received;
    if (spool.file) {
        received_spool.ensure();
        received.resize(segment);
    } else
        received.resize(size);
    const auto start = Clock::now();
    std::exception_ptr send_error;
    std::thread sender([&] {
        try {
            if (!spool.file)
                send_bytes(ctx.peer, packet.data(), packet.size());
            else {
                Bytes part(segment);
                for (std::size_t pos = 0; pos < size; pos += segment) {
                    const auto n = std::min(segment, size - pos);
                    check(fread(part.data(), 1, n, spool.file) == n, "packet reload failed");
                    send_bytes(ctx.peer, part.data(), n);
                }
            }
        } catch (...) {
            send_error = std::current_exception();
            shutdown(ctx.peer, SHUT_RDWR);
        }
    });
    try {
        if (!received_spool.file)
            recv_bytes(ctx.peer, received.data(), size);
        else
            for (std::size_t pos = 0; pos < size; pos += segment) {
                auto n = std::min(segment, size - pos);
                recv_bytes(ctx.peer, received.data(), n);
                check(fwrite(received.data(), 1, n, received_spool.file) == n, "receive spool failed");
            }
    } catch (...) {
        shutdown(ctx.peer, SHUT_RDWR);
        sender.join();
        throw;
    }
    sender.join();
    if (send_error)
        std::rethrow_exception(send_error);
    auto& s = ctx.stats;
    ++s.rounds;
    s.tx_bytes += size;
    s.rx_bytes += size;
    const double elapsed = since(start);
    s.exchange_s += elapsed;
    const double remaining = pacing.rtt_ms / 1000 + std::max(0.0, pacing.model(0, 2 * size) - elapsed);
    if (remaining > 0) {
        const auto sleep_start = Clock::now();
        std::this_thread::sleep_for(std::chrono::duration<double>(remaining));
        s.pacing_wait_s += since(sleep_start);
    }
    if (received_spool.file)
        received_spool.position(0);
    std::size_t pos = 0;
    Bytes slice_buf;
    for (const auto& m : messages) {
        auto& words = m.wire.get().z;
        const auto n = (words.size() * m.width + 7) / 8;
        const auto* data = received.data();
        if (received_spool.file) {
            slice_buf.resize(n);
            check(fread(slice_buf.data(), 1, n, received_spool.file) == n, "receive spool reload failed");
            data = slice_buf.data();
        } else
            data += pos;
        accumulate(words, data, m.width);
        m.wire.cell->dirty = true;
        pos += n;
        cache.trim();
    }
    const auto packet_extent = spool.file ? 2 * size : 0;
    s.scratch_extent_bytes = std::max<W>(s.scratch_extent_bytes, cache.disk.end + packet_extent);
}

struct Circuit {
    Context& ctx;
    Cache cache{};
    std::vector<Level> levels{};
    explicit Circuit(Context& ctx) : ctx(ctx) {}
    Level& level(int depth) {
        if (static_cast<int>(levels.size()) <= depth)
            levels.resize(depth + 1);
        return levels[depth];
    }
    template <class Fn> Wire local(int r, int c, int depth, Fn fn) {
        Wire out{r, c, depth, std::make_shared<Cell>(cache)};
        level(depth).local.emplace_back([cell = out.cell, fn = std::move(fn)] { cell->store(fn()); });
        return out;
    }
    Wire open(Wire x, int width) {
        level(x.depth).messages.push_back({x, width});
        ++x.depth;
        return x;
    }
    void run() {
        for (auto& layer : levels) {
            for (auto& fn : layer.local) {
                fn();
                fn = {};
                cache.trim();
            }
            layer.local.clear();
            exchange(ctx, cache, layer.messages);
            layer.messages.clear();
        }
    }
    Wire constant(int r, int c, W v = 0) {
        return local(r, c, 0, [=] { return ctx.constant(r, c, v); });
    }
    Wire sub(Wire x, int r, int n, int c, int m) {
        return local(n, m, x.depth, [=] { return slice(x.get(), r, n, c, m); });
    }
    Wire trans(Wire x) {
        return local(x.cols, x.rows, x.depth, [=] { return transpose(x.get()); });
    }
    Wire add(Wire a, Wire b, bool subtract = false) {
        return local(a.rows, a.cols, std::max(a.depth, b.depth),
                     [=] { return ctx.add(a.get(), b.get(), subtract); });
    }
    Wire neg(Wire a) {
        return local(a.rows, a.cols, a.depth, [=] { return ctx.neg(a.get()); });
    }
    // The two online openings are separate DAG edges. Dealer streams the
    // comparison keys once, then the parties retain just the scalar corrections.
    enum class Shift { trunc, extend, gap };
    Wire shift(Wire x, int n, int f, Shift kind, W public_offset = 0) {
        const int count = x.rows * x.cols;
        const int width = kind == Shift::extend ? n : n - f;
        const int bits = kind == Shift::extend ? n : f;
        const auto ks = tree_bytes(bits);
        const bool gap = kind == Shift::gap, ext = kind == Shift::extend;
        const int outwidth = (gap || ext) ? 64 : width;
        Wire rec = local(5, count, x.depth, [=] {
            Matrix data(5, count, false);
            auto& z = data.z;
            const auto& src = x.get();
            const std::size_t rec_stride = ks + (gap ? 32 : 24);
            const int kind_int = ext ? 1 : (gap ? 2 : 0);
            ctx.records_batch(
                count, rec_stride,
                [&](std::size_t begin, std::size_t tile_n, std::uint8_t* a_buf, std::uint8_t* b_buf) {
#ifdef USE_CUDA
                    if (use_gpu_dealer && day6_gpu::enabled() && tile_n >= 2048) {
                        const W slo = ctx.rng.next(), shi = ctx.rng.next();
                        day6_gpu::gen_shift_batch(src.z.data() + begin, tile_n, n, f, kind_int, slo, shi,
                                                  a_buf, b_buf, rec_stride, z.data() + 3 * count + begin);
                        return;
                    }
#else
                    (void)kind_int;
#endif
                    constexpr std::size_t grain = 64;
                    std::vector<Key> keys((tile_n + grain - 1) / grain);
                    for (auto& key : keys)
                        key = ctx.rng.subkey();
                    parallel_for(keys.size(), 16, [&](std::size_t tile) {
                        Prg local(keys[tile]);
                        const auto end = std::min(tile_n, (tile + 1) * grain);
                        for (std::size_t k = tile * grain; k < end; ++k) {
                            const std::size_t i = begin + k;
                            auto* a = a_buf + k * rec_stride;
                            auto* b = b_buf + k * rec_stride;
                            W r = src.z[i] & low(n), bit = local.next() & 1, ps = local.next();
                            W mask = local.next() & low(outwidth), os = local.next(), ms = local.next();
                            generate_tree(a, b, local, r & low(bits), bits, true);
                            put64(a + ks, ps);
                            put64(b + ks, bit - ps);
                            const W adjust = ext ? r + (W{1} << (n - 1)) : r >> f;
                            put64(a + ks + 8, os);
                            put64(b + ks + 8, mask - adjust - os);
                            put64(a + ks + 16, ms);
                            put64(b + ks + 16, mask - ms);
                            if (gap) {
                                const W ts = local.next();
                                put64(a + ks + 24, ts);
                                put64(b + ks + 24, ((r >> 63) << width) - ts);
                            }
                            z[3 * count + i] = mask;
                        }
                    });
                },
                [&](std::size_t begin, std::size_t tile_n, const std::uint8_t* keys) {
#ifdef USE_CUDA
                    if (use_gpu && use_gpu_dcf && day6_gpu::enabled() && tile_n >= 4096) {
                        Bytes cmp_bits(tile_n);
                        day6_gpu::compare_batch(keys, rec_stride, tile_n, ctx.id(), src.z.data() + begin,
                                                public_offset, bits, cmp_bits.data());
                        parallel_for(tile_n, 4096, [&](std::size_t k) {
                            const std::size_t i = begin + k;
                            const auto* key = keys + k * rec_stride;
                            const W ps = get64(key + ks);
                            z[i] = W{cmp_bits[k]} ^ (ps & 1);
                            z[count + i] = ps;
                            z[2 * count + i] = get64(key + ks + 8);
                            z[3 * count + i] = get64(key + ks + 16) & low(outwidth);
                            if (gap)
                                z[4 * count + i] = get64(key + ks + 24);
                        });
                        return;
                    }
#endif
                    const std::size_t quads = tile_n / 4;
                    parallel_for(quads, 128, [&](std::size_t q) {
                        const std::size_t k = 4 * q;
                        const auto* kp = keys + k * rec_stride;
                        unsigned cmp[4];
                        compare_share4(kp, kp + rec_stride, kp + 2 * rec_stride, kp + 3 * rec_stride,
                                       ctx.id(), src.z[begin + k] + public_offset,
                                       src.z[begin + k + 1] + public_offset,
                                       src.z[begin + k + 2] + public_offset,
                                       src.z[begin + k + 3] + public_offset, bits, cmp);
                        for (std::size_t j = 0; j < 4; ++j) {
                            const std::size_t i = begin + k + j;
                            const auto* key = kp + j * rec_stride;
                            const W ps = get64(key + ks);
                            z[i] = W{cmp[j]} ^ (ps & 1);
                            z[count + i] = ps;
                            z[2 * count + i] = get64(key + ks + 8);
                            z[3 * count + i] = get64(key + ks + 16) & low(outwidth);
                            if (gap)
                                z[4 * count + i] = get64(key + ks + 24);
                        }
                    });
                    for (std::size_t k = 4 * quads; k < tile_n; ++k) {
                        const std::size_t i = begin + k;
                        const auto* key = keys + k * rec_stride;
                        W ps = get64(key + ks);
                        z[i] = compare_share(key, ctx.id(), src.z[i] + public_offset, bits) ^ (ps & 1);
                        z[count + i] = ps;
                        z[2 * count + i] = get64(key + ks + 8);
                        z[3 * count + i] = get64(key + ks + 16) & low(outwidth);
                        if (gap)
                            z[4 * count + i] = get64(key + ks + 24);
                    }
                });
            return data;
        });
        Wire bit = open(sub(rec, 0, 1, 0, count), 1);
        Wire y = local(x.rows, x.cols, bit.depth, [=] {
            auto out = ctx.make(x.rows, x.cols);
            const auto& z = rec.get().z;
            const auto& bits_open = bit.get().z;
            const auto& src = x.get().z;
            if (ctx.dealer()) {
                parallel_for(count, 16384, [&](std::size_t i) { out.z[i] = z[3 * count + i]; });
            } else {
                const bool first = ctx.first();
                const W mask_n = low(n);
                parallel_for(count, 16384, [&](std::size_t i) {
                    W w = bits_open[i], borrow = (first ? w : 0) + (1 - 2 * w) * z[count + i];
                    W v = (src[i] + public_offset) & mask_n;
                    out.mask[i] = z[3 * count + i];
                    if (ext)
                        out.z[i] = z[2 * count + i] + (borrow << width) + (first ? v : 0);
                    else {
                        out.z[i] = z[2 * count + i] - borrow + (first ? (v >> f) : 0);
                        if (gap)
                            out.z[i] +=
                                (1 ^ (v >> 63)) * z[4 * count + i] - (first ? (W{1} << (62 - f)) : 0);
                    }
                });
            }
            return out;
        });
        return open(y, outwidth);
    }
    Wire ars(Wire x, bool gap = false) {
        if (ctx.party()) {
            ctx.stats.ars_calls += static_cast<W>(x.rows) * x.cols;
            ++ctx.stats.ars_batches;
        }
        if (gap || use_gap_ars)
            return shift(x, 64, F, Shift::gap, One / 2 + (W{1} << 62));
        return shift(shift(x, 64, F, Shift::trunc, One / 2), 64 - F, 0, Shift::extend, W{1} << (63 - F));
    }
    Wire prod(Wire a, Wire b, bool dot, int causal = -1, bool gap = false) {
        int rows = dot ? a.rows : std::max(a.rows, b.rows);
        int cols = dot ? b.cols : std::max(a.cols, b.cols);
        if (causal >= 0) {
            cols = rows * (causal + 1) + rows * (rows - 1) / 2;
            rows = 1;
        }
        auto raw = local(rows, cols, std::max(a.depth, b.depth),
                         [=] { return std::move(ctx.raw({{a.get(), b.get(), dot, causal}}).front()); });
        return ars(open(raw, 64), gap);
    }
    Wire mat(Wire a, Wire b) { return prod(a, b, true); }
    Wire mul(Wire a, Wire b) { return prod(a, b, false); }
    Wire thin(Wire p, Wire u, Wire gamma, Wire state, bool fused) {
        if (ctx.party())
            ctx.stats.thin_elements += static_cast<W>(state.rows) * state.cols;
        if (!fused) {
            // Both products occupy the same five barriers as their fused sum.
            const int depth = std::max({p.depth, u.depth, gamma.depth, state.depth});
            p.depth = depth;
            gamma.depth = depth;
            return add(mat(p, u), mul(gamma, state));
        }
        auto x = local(p.rows, u.cols, std::max({p.depth, u.depth, gamma.depth, state.depth}), [=] {
            return std::move(
                ctx.raw({{p.get(), u.get(), true}, {gamma.get(), state.get(), false}}, true).front());
        });
        return ars(open(x, 64));
    }
};

enum class Mode { serial, hybrid, fused, softmax, fused_serial, e2e_hybrid, e2e_hybrid_h3, e2e_all_attn };
bool e2e_mode(Mode mode) {
    return mode == Mode::e2e_hybrid || mode == Mode::e2e_hybrid_h3 || mode == Mode::e2e_all_attn;
}
bool serial_schedule(Mode mode) { return mode == Mode::serial || mode == Mode::fused_serial; }
bool fused_boundary(Mode mode) { return mode == Mode::fused || mode == Mode::fused_serial; }
const char* name(Mode mode) {
    switch (mode) {
    case Mode::serial:
        return "wy_serial";
    case Mode::fused_serial:
        return "wy_fused_serial";
    case Mode::hybrid:
        return "wy_hybrid3";
    case Mode::fused:
        return "wy_fused_hybrid3";
    case Mode::softmax:
        return "softmax_attn";
    case Mode::e2e_hybrid:
        return "e2e_hybrid";
    case Mode::e2e_hybrid_h3:
        return "e2e_hybrid_h3";
    case Mode::e2e_all_attn:
        return "e2e_all_attn";
    }
    throw std::runtime_error("unknown mode");
}
struct Inputs {
    Matrix q, k, v, alpha, beta;
};
using Head = std::array<Wire, 5>;

Wire inverse(Circuit& g, Wire lower) {
    auto full = g.local(B, B, lower.depth, [&g] {
        auto m = g.ctx.make(B, B);
        if (!g.ctx.dealer())
            for (int i = 0; i < B; ++i)
                m.z[i * B + i] = One;
        return m;
    });
    for (int w = 1; w < B; w *= 2) {
        const int blocks = B / (2 * w);
        auto multiply = [&](Wire rhs, bool second) {
            auto raw = g.local(blocks * w, w, std::max(full.depth, rhs.depth), [=, &g] {
                auto all = g.ctx.make(blocks * w, w);
                const auto& f = full.get();
                const auto& r = rhs.get();
                std::vector<Matrix> as, bs;
                as.reserve(blocks);
                bs.reserve(blocks);
                for (int j = 0; j < blocks; ++j) {
                    int i = 2 * j * w;
                    as.push_back(second ? slice(f, i + w, w, i + w, w) : slice(r, i + w, w, i, w));
                    bs.push_back(second ? slice(r, j * w, w, 0, w) : slice(f, i, w, i, w));
                }
                std::vector<Bilinear> gates;
                gates.reserve(blocks);
                for (int j = 0; j < blocks; ++j)
                    gates.push_back({as[j], bs[j], true});
                auto results = g.ctx.raw(gates);
                for (int j = 0; j < blocks; ++j)
                    insert(all, j * w, 0, results[j]);
                return all;
            });
            return g.ars(g.open(raw, 64));
        };
        auto inner = multiply(lower, false);
        auto cross = multiply(inner, true);
        full = g.local(B, B, cross.depth, [=, &g] {
            auto out = full.get();
            const auto& cross_value = cross.get();
            for (int j = 0; j < blocks; ++j)
                insert(out, (2 * j + 1) * w, 2 * j * w, g.ctx.neg(slice(cross_value, j * w, w, 0, w)));
            return out;
        });
    }
    return full;
}
struct Block {
    Wire gamma, p, w, y, qp, read, bias;
};
Block prepare(Circuit& g, const Head& x, int start, int t, bool needs_bias) {
    auto padded = [&](Wire a, W padding) {
        return g.local(B, a.cols, a.depth, [=, &g] {
            auto out = g.ctx.constant(B, a.cols, padding);
            insert(out, 0, 0, slice(a.get(), start, std::min(B, t - start), 0, a.cols));
            return out;
        });
    };
    auto q = padded(x[0], 0), k = padded(x[1], 0), v = padded(x[2], 0);
    auto alpha = padded(x[3], One), beta = padded(x[4], 0);
    auto decay = g.local(B + 1, B + 1, alpha.depth, [=, &g] {
        auto out = g.ctx.make(B + 1, B + 1);
        const auto& a = alpha.get();
        if (!g.ctx.dealer())
            for (int i = 0; i <= B; ++i)
                out.z[i * (B + 1) + i] = One;
        for (int i = 0; i < B; ++i)
            copy_cell(out, (i + 1) * (B + 1) + i, a, i);
        return out;
    });
    for (int span = 1; span < B; span *= 2) {
        const int count = span * (B + 1) - (3 * span + 1) * span / 2;
        auto operand = [&](bool high) {
            return g.local(1, count, decay.depth, [=, &g] {
                auto out = g.ctx.make(1, count);
                const auto& d = decay.get();
                int index = 0;
                for (int w = span + 1; w <= 2 * span; ++w)
                    for (int lo = 0; lo + w <= B; ++lo) {
                        int mid = lo + w / 2;
                        copy_cell(out, index++, d, high ? (lo + w) * (B + 1) + mid : mid * (B + 1) + lo);
                    }
                return out;
            });
        };
        auto p = g.mul(operand(true), operand(false));
        decay = g.local(B + 1, B + 1, p.depth, [=] {
            auto out = decay.get();
            const auto& v = p.get();
            int index = 0;
            for (int w = span + 1; w <= 2 * span; ++w)
                for (int lo = 0; lo + w <= B; ++lo)
                    copy_cell(out, (lo + w) * (B + 1) + lo, v, index++);
            return out;
        });
    }
    auto causal = g.sub(decay, 1, B, 1, B), prefix = g.sub(decay, 1, B, 0, 1);
    auto kt = g.trans(k);
    auto gram = g.mul(causal, g.mat(k, kt));
    auto lower = g.mul(beta, gram);
    lower = g.local(B, B, lower.depth, [=] {
        auto a = lower.get();
        for (int i = 0; i < B; ++i)
            for (int j = i; j < B; ++j) {
                a.z[i * B + j] = 0;
                if (!a.mask.empty())
                    a.mask[i * B + j] = 0;
            }
        return a;
    });
    auto bv = g.mul(beta, v), bk = g.mul(beta, g.mul(prefix, k));
    auto rhs = g.local(B, 2 * D, std::max(bv.depth, bk.depth), [=, &g] {
        auto a = g.ctx.make(B, 2 * D);
        insert(a, 0, 0, bv.get());
        insert(a, 0, D, bk.get());
        return a;
    });
    auto solution = g.mat(inverse(g, lower), rhs);
    auto y = g.sub(solution, 0, B, 0, D), w = g.sub(solution, 0, B, D, D);
    auto keys = g.trans(g.mul(g.trans(g.sub(causal, B - 1, 1, 0, B)), k));
    return {
        g.sub(prefix, B - 1, 1, 0, 1),       g.neg(keys), w, y, g.mul(prefix, q), g.mul(causal, g.mat(q, kt)),
        needs_bias ? g.mat(keys, y) : Wire{}};
}
struct Op {
    Wire p, w, gamma, bias;
};
Wire apply(Circuit& g, const Op& op, Wire state, bool fused) {
    if (!op.w.cell)
        return g.add(g.mat(op.p, state), op.bias);
    return g.add(g.thin(op.p, g.mat(op.w, state), op.gamma, state, fused), op.bias);
}
Wire dense(Circuit& g, const Op& op) {
    if (!op.w.cell)
        return op.p;
    auto a = g.mat(op.p, op.w);
    return g.local(a.rows, a.cols, std::max(a.depth, op.gamma.depth), [=] {
        auto out = a.get();
        const auto& decay = op.gamma.get();
        for (int i = 0; i < out.rows; ++i) {
            out.z[i * out.cols + i] += decay.z[0];
            if (!out.mask.empty())
                out.mask[i * out.cols + i] += decay.mask[0];
        }
        return out;
    });
}
struct Tree {
    int lo, hi;
    Op op{};
    std::unique_ptr<Tree> left, right;
    Tree(int lo, int hi) : lo(lo), hi(hi) {}
};
std::unique_ptr<Tree> tree(Circuit& g, const std::vector<Block>& blocks, int lo, int hi, bool keep,
                           bool fused) {
    auto node = std::make_unique<Tree>(lo, hi);
    if (lo + 1 == hi) {
        const auto& b = blocks[lo];
        node->op = {b.p, b.w, b.gamma, b.bias};
    } else {
        int mid = (lo + hi) / 2;
        node->left = tree(g, blocks, lo, mid, true, fused);
        node->right = tree(g, blocks, mid, hi, keep, fused);
        if (keep) {
            const auto& a = node->left->op;
            const auto& b = node->right->op;
            node->op = {g.mat(dense(g, b), dense(g, a)), {}, {}, apply(g, b, a.bias, fused)};
        }
    }
    return node;
}
void descend(Circuit& g, const Tree& node, Wire state, bool zero, bool fused, std::vector<Wire>& states) {
    if (!node.left) {
        states[node.lo] = state;
        return;
    }
    const auto& left = node.left->op;
    auto right = zero ? left.bias : apply(g, left, state, fused);
    right.depth = std::max(state.depth, right.depth);
    descend(g, *node.left, state, zero, fused, states);
    descend(g, *node.right, right, false, fused, states);
}
Wire assemble_cols(Circuit& g, std::vector<Wire> rows, int length, int cols) {
    int depth = 0;
    for (const auto& y : rows)
        depth = std::max(depth, y.depth);
    return g.local(length, cols, depth, [rows = std::move(rows), length, cols, &g] {
        auto out = g.ctx.make(length, cols);
        int pos = 0;
        for (const auto& y : rows) {
            int n = std::min(y.rows, length - pos);
            insert(out, pos, 0, slice(y.get(), 0, n, 0, cols));
            pos += n;
        }
        return out;
    });
}
Wire assemble(Circuit& g, std::vector<Wire> rows, int length) {
    return assemble_cols(g, std::move(rows), length, D);
}
Wire wy(Circuit& g, const Head& head, Mode mode) {
    const int t = head[0].rows, c = (t + B - 1) / B;
    const bool fused = fused_boundary(mode);
    std::vector<Block> blocks;
    for (int i = 0; i < c; ++i)
        blocks.push_back(prepare(g, head, i * B, t, i + 1 < c));
    std::vector<Wire> states(c), projected(c);
    Wire state = g.constant(D, D);
    if (serial_schedule(mode)) {
        for (int i = 0; i < c; ++i) {
            const auto& b = blocks[i];
            states[i] = state;
            if (i && i + 1 < c)
                projected[i] = g.mat(b.w, state);
            if (i + 1 < c)
                state = i ? g.add(g.thin(b.p, projected[i], b.gamma, state, fused), b.bias) : b.bias;
        }
    } else {
        std::vector<std::unique_ptr<Tree>> roots;
        std::vector<Wire> incoming;
        int depth = 0;
        for (int i = 0; i < c; i += 8) {
            auto root = tree(g, blocks, i, std::min(c, i + 8), i + 8 < c, fused);
            incoming.push_back(state);
            if (i + 8 < c)
                state = i ? apply(g, root->op, state, fused) : root->op.bias;
            depth = std::max(depth, state.depth);
            roots.push_back(std::move(root));
        }
        for (std::size_t i = 0; i < roots.size(); ++i) {
            incoming[i].depth = depth;
            descend(g, *roots[i], incoming[i], i == 0, fused, states);
        }
    }
    int depth = 0;
    for (auto s : states)
        depth = std::max(depth, s.depth);
    std::vector<Wire> ys;
    for (int i = 0; i < c; ++i) {
        const auto& b = blocks[i];
        auto u = b.y;
        u.depth = std::max(u.depth, depth);
        if (i) {
            states[i].depth = depth;
            auto proj = projected[i].cell ? projected[i] : g.mat(b.w, states[i]);
            auto innovation = g.add(u, proj, true);
            ys.push_back(g.add(g.mat(b.read, innovation), g.mat(b.qp, states[i])));
        } else
            ys.push_back(g.mat(b.read, u));
    }
    return assemble(g, std::move(ys), t);
}
Matrix sign_bit(Context& ctx, const Matrix& x) {
    Matrix out = ctx.make(x.rows, x.cols);
    if (ctx.reference()) {
        for (std::size_t i = 0; i < x.size(); ++i)
            out.z[i] = x.z[i] >> 63;
        return out;
    }
    const auto size = tree_bytes(63);
    const std::size_t rec_stride = size + 1;
    ctx.records_batch(
        x.size(), rec_stride,
        [&](std::size_t begin, std::size_t tile_n, std::uint8_t* a_buf, std::uint8_t* b_buf) {
#ifdef USE_CUDA
            if (use_gpu_dealer && day6_gpu::enabled() && tile_n >= 2048) {
                const W slo = ctx.rng.next(), shi = ctx.rng.next();
                day6_gpu::gen_sign_batch(x.z.data() + begin, tile_n, slo, shi, a_buf, b_buf, rec_stride,
                                         out.z.data() + begin);
                return;
            }
#endif
            constexpr std::size_t grain = 64;
            std::vector<Key> keys((tile_n + grain - 1) / grain);
            for (auto& key : keys)
                key = ctx.rng.subkey();
            parallel_for(keys.size(), 16, [&](std::size_t tile) {
                Prg local(keys[tile]);
                const auto end = std::min(tile_n, (tile + 1) * grain);
                for (std::size_t k = tile * grain; k < end; ++k) {
                    const std::size_t i = begin + k;
                    auto* a = a_buf + k * rec_stride;
                    auto* b = b_buf + k * rec_stride;
                    out.z[i] = local.next() & 1;
                    generate_tree(a, b, local, x.z[i] & low(63), 63, true);
                    a[size] = local.next() & 1;
                    b[size] = a[size] ^ out.z[i] ^ (x.z[i] >> 63);
                }
            });
        },
        [&](std::size_t begin, std::size_t tile_n, const std::uint8_t* keys) {
#ifdef USE_CUDA
            if (use_gpu && use_gpu_dcf && day6_gpu::enabled() && tile_n >= 4096) {
                Bytes cmp_bits(tile_n);
                day6_gpu::compare_batch(keys, rec_stride, tile_n, ctx.id(), x.z.data() + begin, 0, 63,
                                        cmp_bits.data());
                const bool first = ctx.first();
                parallel_for(tile_n, 4096, [&](std::size_t k) {
                    const std::size_t i = begin + k;
                    const auto* key = keys + k * rec_stride;
                    out.z[i] = W{cmp_bits[k]} ^ key[size] ^ (first ? x.z[i] >> 63 : 0);
                });
                return;
            }
#endif
            const std::size_t quads = tile_n / 4;
            const bool first = ctx.first();
            parallel_for(quads, 128, [&](std::size_t q) {
                const std::size_t k = 4 * q;
                const auto* kp = keys + k * rec_stride;
                unsigned cmp[4];
                compare_share4(kp, kp + rec_stride, kp + 2 * rec_stride, kp + 3 * rec_stride, ctx.id(),
                               x.z[begin + k], x.z[begin + k + 1], x.z[begin + k + 2], x.z[begin + k + 3],
                               63, cmp);
                for (std::size_t j = 0; j < 4; ++j) {
                    const std::size_t i = begin + k + j;
                    const auto* key = kp + j * rec_stride;
                    out.z[i] = W{cmp[j]} ^ key[size] ^ (first ? x.z[i] >> 63 : 0);
                }
            });
            for (std::size_t k = 4 * quads; k < tile_n; ++k) {
                const std::size_t i = begin + k;
                const auto* key = keys + k * rec_stride;
                out.z[i] = compare_share(key, ctx.id(), x.z[i], 63) ^ key[size] ^ (first ? x.z[i] >> 63 : 0);
            }
        });

    return out;
}

Matrix select(Context& ctx, const Matrix& bit, const Matrix& x, int width) {
    Matrix out = ctx.make(x.rows, x.cols);
    if (ctx.reference()) {
        for (std::size_t i = 0; i < x.size(); ++i)
            out.z[i] = bit.z[i] * x.z[i] & low(width);
        return out;
    }
    ctx.records(
        x.size(), 24,
        [&](std::size_t i, auto* a, auto* b, Prg& rng) {
            const W r = rng.next() & low(width), ms = rng.next(), bs = rng.next(), ps = rng.next();
            out.z[i] = r;
            put64(a, bs);
            put64(b, bit.z[i] - bs);
            put64(a + 8, ps);
            put64(b + 8, bit.z[i] * x.z[i] - ps);
            put64(a + 16, ms);
            put64(b + 16, r - ms);
        },
        [&](std::size_t i, const auto* key) {
            const W z = bit.z[i], factor = 1 - 2 * z, mask = get64(key + 16);
            out.mask[i] = mask & low(width);
            out.z[i] = mask + factor * (get64(key) * x.z[i] - get64(key + 8)) - z * x.mask[i] +
                       (ctx.first() ? z * x.z[i] : 0);
        });

    return out;
}

Wire sign(Circuit& g, Wire x) {
    return g.open(g.local(x.rows, x.cols, x.depth, [=, &g] { return sign_bit(g.ctx, x.get()); }), 1);
}
Wire choose(Circuit& g, Wire bit, Wire x, int width) {
    return g.open(g.local(x.rows, x.cols, std::max(bit.depth, x.depth),
                          [=, &g] { return select(g.ctx, bit.get(), x.get(), width); }),
                  width);
}
Wire public_add(Circuit& g, Wire x, W value) {
    return g.local(x.rows, x.cols, x.depth, [=, &g] {
        auto v = x.get();
        g.ctx.public_add(v, value);
        return v;
    });
}
enum class Table { exp_hi, exp_lo, inverse, silu_delta, softplus_delta, sigmoid_pos, inv_sqrt };
W eval_table(Table kind, std::size_t j) {
    switch (kind) {
    case Table::inverse:
        return j ? (One << 6) / j : 0;
    case Table::exp_hi:
        return static_cast<W>(One * std::exp(-static_cast<double>(j) / (One >> 8)));
    case Table::exp_lo:
        return static_cast<W>(One * std::exp(-static_cast<double>(j) / One));
    case Table::silu_delta: {
        const double x = static_cast<double>(j) / 64.0;
        return static_cast<W>(std::llround(One * x / (1.0 + std::exp(x))));
    }
    case Table::softplus_delta: {
        const double x = static_cast<double>(j) / 64.0;
        return static_cast<W>(std::llround(One * std::log1p(std::exp(-x))));
    }
    case Table::sigmoid_pos: {
        const double x = static_cast<double>(j) / 64.0;
        return static_cast<W>(std::llround(One / (1.0 + std::exp(-x))));
    }
    case Table::inv_sqrt: {
        const double x = std::max<double>(static_cast<double>(j), 1.0) / 64.0;
        return static_cast<W>(std::llround(One / std::sqrt(x)));
    }
    }
    throw std::runtime_error("unknown LUT table");
}
Wire lookup(Circuit& g, Wire x, int width, Table kind) {
    return g.open(g.local(x.rows, x.cols, x.depth,
                          [=, &g] {
                              auto& ctx = g.ctx;
                              auto out = ctx.make(x.rows, x.cols);
                              const auto ks = tree_bytes(width);
                              const auto& in = x.get().z;
                              // Public LUTs are immutable and reused by all row/head tiles.
                              static std::map<std::pair<Table, int>, Words> tables;
                              auto& table = tables[{kind, width}];
                              if (ctx.party() && table.empty()) {
                                  table.resize(std::size_t{1} << width);
                                  for (std::size_t j = 0; j < table.size(); ++j)
                                      table[j] = eval_table(kind, j);
                              }
                              const std::size_t rec_stride = ks + 16;
                              ctx.records_batch(
                                  out.size(), rec_stride,
                                  [&](std::size_t begin, std::size_t tile_n, std::uint8_t* a_buf,
                                      std::uint8_t* b_buf) {
#ifdef USE_CUDA
                                      if (use_gpu_dealer && day6_gpu::enabled() && tile_n >= 2048) {
                                          const W slo = ctx.rng.next(), shi = ctx.rng.next();
                                          day6_gpu::gen_lookup_batch(in.data() + begin, tile_n, width, slo, shi,
                                                                     a_buf, b_buf, rec_stride,
                                                                     out.z.data() + begin);
                                          return;
                                      }
#endif
                                      constexpr std::size_t grain = 64;
                                      std::vector<Key> keys((tile_n + grain - 1) / grain);
                                      for (auto& key : keys)
                                          key = ctx.rng.subkey();
                                      parallel_for(keys.size(), 16, [&](std::size_t tile) {
                                          Prg local(keys[tile]);
                                          const auto end = std::min(tile_n, (tile + 1) * grain);
                                          for (std::size_t k = tile * grain; k < end; ++k) {
                                              const std::size_t i = begin + k;
                                              auto* a = a_buf + k * rec_stride;
                                              auto* b = b_buf + k * rec_stride;
                                              const W mask = local.next(), ms = local.next();
                                              out.z[i] = mask;
                                              generate_point(a, b, local, in[i] & low(width), width);
                                              put64(a + ks + 8, ms);
                                              put64(b + ks + 8, mask - ms);
                                          }
                                      });
                                  },
                                  [&](std::size_t begin, std::size_t tile_n, const std::uint8_t* keys) {
#ifdef USE_CUDA
                                      if (use_gpu && day6_gpu::enabled() && tile_n >= 8) {
                                          Words shares(tile_n);
                                          day6_gpu::lut_eval_batch(keys, rec_stride, tile_n, ctx.id(),
                                                                   in.data() + begin, width, table.data(),
                                                                   table.size(), shares.data());
                                          const bool first = ctx.first();
                                          parallel_for(tile_n, 4096, [&](std::size_t k) {
                                              const std::size_t i = begin + k;
                                              const auto* key = keys + k * rec_stride;
                                              out.mask[i] = get64(key + ks + 8);
                                              out.z[i] = out.mask[i] + (first ? shares[k] : W{0} - shares[k]);
                                          });
                                          return;
                                      }
#endif
                                      parallel_for(tile_n, 512, [&](std::size_t k) {
                                          const std::size_t i = begin + k;
                                          const auto* key = keys + k * rec_stride;
                                          const W share =
                                              lut_sum({read_seed(key), static_cast<unsigned>(ctx.id())},
                                                      key + 16, width, 0, in[i], low(width), get64(key + ks),
                                                      table);
                                          out.mask[i] = get64(key + ks + 8);
                                          out.z[i] = out.mask[i] + (ctx.first() ? share : W{0} - share);
                                      });
                                  });
                              return out;
                          }),
                  64);
}
Wire softmax_qkv(Circuit& g, Wire q, Wire k, Wire v) {
    const int t = q.rows, d_head = q.cols;
    auto kt = g.trans(k);
    std::vector<Wire> output;
    // Bound each kernel's workspace; all tiles still share one barrier at
    // each depth. Split at bit-width changes for the row reciprocal LUT.
    for (int start = 0; start < t;) {
        int bits = bit_width(start + 1);
        int end = std::min({start + 32, t, (1 << bits) - 1});
        int rows = end - start;
        auto scores = g.prod(g.sub(q, start, rows, 0, d_head), g.sub(kt, 0, d_head, 0, end), true, start);
        Wire maxima = scores;
        std::vector<int> counts(rows);
        for (int i = 0; i < rows; ++i)
            counts[i] = start + i + 1;
        while (counts.back() > 1) {
            int pairs = 0;
            for (int n : counts)
                pairs += n / 2;
            auto half = [&](int parity) {
                return g.local(1, pairs, maxima.depth, [=, &g] {
                    auto out = g.ctx.make(1, pairs);
                    int off = 0, index = 0;
                    const auto& val = maxima.get();
                    for (int n : counts) {
                        for (int i = 0; i < n / 2; ++i)
                            copy_cell(out, index++, val, off + 2 * i + parity);
                        off += n;
                    }
                    return out;
                });
            };
            auto a = half(0), b = half(1);
            auto diff = g.add(a, b, true);
            auto winners = g.add(choose(g, sign(g, g.neg(diff)), diff, 64), b);
            int remaining = maxima.cols - pairs;
            maxima = g.local(1, remaining, winners.depth, [=, &g] {
                auto out = g.ctx.make(1, remaining);
                const auto& won = winners.get();
                const auto& old = maxima.get();
                int off = 0, index = 0, pos = 0;
                for (int n : counts) {
                    for (int j = 0; j < n / 2; ++j)
                        copy_cell(out, pos++, won, index++);
                    if (n % 2)
                        copy_cell(out, pos++, old, off + n - 1);
                    off += n;
                }
                return out;
            });
            for (auto& n : counts)
                n = (n + 1) / 2;
        }
        auto repeat = [&](Wire scalars) {
            return g.local(1, scores.cols, scalars.depth, [=, &g] {
                auto out = g.ctx.make(1, scores.cols);
                const auto& val = scalars.get();
                int p = 0;
                for (int i = 0; i < rows; ++i)
                    for (int j = 0; j <= start + i; ++j)
                        copy_cell(out, p++, val, i);
                return out;
            });
        };
        auto diff = g.add(repeat(maxima), scores, true);
        constexpr int width = F + 4, cut = 8;
        auto inside = sign(g, public_add(g, diff, W{0} - (W{1} << width)));
        auto clipped =
            public_add(g, choose(g, inside, public_add(g, diff, W{0} - low(width)), width), low(width));
        auto hi = g.shift(clipped, width, cut, Circuit::Shift::trunc);
        auto exp = g.prod(lookup(g, hi, width - cut, Table::exp_hi), lookup(g, clipped, cut, Table::exp_lo),
                          false, -1, true);
        auto sums = g.local(1, rows, exp.depth, [=, &g] {
            auto out = g.ctx.make(1, rows);
            const auto& val = exp.get();
            int p = 0;
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j <= start + i; ++j, ++p) {
                    out.z[i] += val.z[p];
                    if (g.ctx.party())
                        out.mask[i] += val.mask[p];
                }
            return out;
        });
        auto reduced = g.shift(sums, F + bits, F - 6, Circuit::Shift::trunc);
        auto weights = g.prod(exp, repeat(lookup(g, reduced, bits + 6, Table::inverse)), false, -1, true);
        auto causal = g.local(rows, end, weights.depth, [=, &g] {
            auto out = g.ctx.make(rows, end);
            const auto& val = weights.get();
            int p = 0;
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j <= start + i; ++j)
                    copy_cell(out, i * end + j, val, p++);
            return out;
        });
        auto values = v;
        values.depth = causal.depth; // Slice the values when their weights are ready.
        output.push_back(g.mat(causal, g.sub(values, 0, end, 0, d_head)));
        start = end;
    }
    return assemble_cols(g, std::move(output), t, d_head);
}
Wire softmax(Circuit& g, const Head& h) {
    return softmax_qkv(g, h[0], h[1], h[2]);
}
// Separate cleartext oracle. It evaluates the fixed-point equations without
// dealer masks, streaming order, or the online gate batching code.
Matrix clear_dot(const Matrix& a, const Matrix& b, bool rescale = true) {
    Matrix out(a.rows, b.cols, false);
    parallel_for(a.rows, a.cols * b.cols >= 4096 ? 32 : 1024, [&](std::size_t i) {
        for (int k = 0; k < a.cols; ++k)
            for (int j = 0; j < b.cols; ++j)
                out.z[i * b.cols + j] += a.z[i * a.cols + k] * b.z[k * b.cols + j];
        if (rescale)
            for (int j = 0; j < b.cols; ++j)
                out.z[i * b.cols + j] = nearest(out.z[i * b.cols + j]);
    });
    return out;
}

Matrix clear_inverse(const Matrix& l, int start, int length) {
    if (length == 1) {
        Matrix unit(1, 1, false);
        unit.z[0] = One;
        return unit;
    }
    const int m = length / 2;
    const auto a = clear_inverse(l, start, m);
    const auto d = clear_inverse(l, start + m, m);
    auto inner = clear_dot(slice(l, start + m, m, start, m), a);
    auto c = clear_dot(d, inner);
    for (W& z : c.z)
        z = W{0} - z;
    Matrix result(length, length, false);
    insert(result, 0, 0, a);
    insert(result, m, m, d);
    insert(result, m, 0, c);
    return result;
}

struct ClearChunk {
    Matrix p, w, y, qp, read, bias;
    W gamma = 0;
};

ClearChunk clear_chunk(const Inputs& in, int base) {
    const int n = std::min(B, in.q.rows - base), dk = in.k.cols, dv = in.v.cols;
    const auto alpha = [&](int t) { return t < n ? in.alpha.z[base + t] : One; };
    Words interval((B + 1) * (B + 1));
    auto decay = [&](int hi, int lo) -> W& { return interval[hi * (B + 1) + lo]; };
    for (int i = 0; i < B; ++i)
        decay(i + 1, i) = alpha(i);
    for (int i = 0; i <= B; ++i)
        decay(i, i) = One;
    for (int span = 2; span <= B; ++span)
        for (int lo = 0; lo + span <= B; ++lo)
            decay(lo + span, lo) = nearest(decay(lo + span, lo + span / 2) * decay(lo + span / 2, lo));
    Matrix lower(B, B, false), rhs(B, dv + dk, false), keys(dk, B, false), qp(B, dk, false),
        read(B, B, false);
    for (int i = 0; i < n; ++i) {
        const int row = base + i;
        const W beta = in.beta.z[row], prefix = decay(i + 1, 0);
        for (int j = 0; j <= i; ++j) {
            W kk = 0, qk = 0;
            for (int h = 0; h < dk; ++h) {
                const W kj = in.k.z[(base + j) * dk + h];
                kk += in.k.z[row * dk + h] * kj;
                qk += in.q.z[row * dk + h] * kj;
            }
            const W d = decay(i + 1, j + 1);
            if (i > j)
                lower.z[i * B + j] = nearest(beta * nearest(d * nearest(kk)));
            read.z[i * B + j] = nearest(d * nearest(qk));
        }
        for (int h = 0; h < dk; ++h) {
            const W k = in.k.z[row * dk + h];
            keys.z[h * B + i] = nearest(decay(B, i + 1) * k);
            qp.z[i * dk + h] = nearest(prefix * in.q.z[row * dk + h]);
            rhs.z[i * (dv + dk) + dv + h] = nearest(beta * nearest(prefix * k));
        }
        for (int j = 0; j < dv; ++j)
            rhs.z[i * (dv + dk) + j] = nearest(beta * in.v.z[row * dv + j]);
    }
    auto solution = clear_dot(clear_inverse(lower, 0, B), rhs);
    auto y = slice(solution, 0, B, 0, dv), w = slice(solution, 0, B, dv, dk);
    auto bias = clear_dot(keys, y);
    for (W& z : keys.z)
        z = W{0} - z;
    return {std::move(keys), std::move(w),    std::move(y), std::move(qp),
            std::move(read), std::move(bias), decay(B, 0)};
}

struct ClearAffine {
    Matrix p, w, bias;
    W gamma = 0;
};

// Diagnostics run on clear verification inputs only, outside the timed online circuit.
struct BoundaryErrors {
    W elements = 0, strictly_better = 0;
    W separate_max = 0, fused_max = 0; // Absolute defects in raw (scale 2f) units.
};
W magnitude(W word) { return word >> 63 ? W{0} - word : word; }
W max_word(const Matrix& m) {
    W peak = 0;
    for (W x : m.z)
        peak = std::max(peak, magnitude(x));
    return peak;
}

// Check a conservative signed envelope before interpreting ring residues as real errors.
void check_thin_range(const ClearAffine& op, const Matrix& u, const Matrix& state) {
    const W limit = static_cast<W>(std::numeric_limits<std::int64_t>::max()) - One / 2;
    const W gamma = magnitude(op.gamma), x = max_word(state);
    check(!gamma || x <= limit / gamma, "thin decay range certificate failed");
    const W p = max_word(op.p), unit_cap = (limit - gamma * x) / op.p.cols;
    check(!p || max_word(u) <= unit_cap / p, "thin sum range certificate failed");
}
void observe_boundary(BoundaryErrors& errors, W a, W b) {
    const W raw = a + b;
    const W separate = magnitude((nearest(a) + nearest(b)) * One - raw);
    const W fused = magnitude(nearest(raw) * One - raw);
    check(fused <= One / 2 && separate <= One && fused <= separate, "boundary rounding bound failed");
    ++errors.elements;
    errors.strictly_better += fused < separate;
    errors.separate_max = std::max(errors.separate_max, separate);
    errors.fused_max = std::max(errors.fused_max, fused);
}

Matrix clear_apply(const ClearAffine& op, const Matrix& state, bool fused, BoundaryErrors* errors = nullptr) {
    Matrix projected;
    if (op.w.rows)
        projected = clear_dot(op.w, state);
    if (errors)
        check_thin_range(op, projected, state);
    auto out = clear_dot(op.p, op.w.rows ? projected : state, !op.w.rows);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (op.w.rows) {
            const W decay = op.gamma * state.z[i];
            if (errors)
                observe_boundary(*errors, out.z[i], decay);
            out.z[i] = fused ? nearest(out.z[i] + decay) : nearest(out.z[i]) + nearest(decay);
        }
        out.z[i] += op.bias.z[i];
    }
    return out;
}

Matrix clear_dense(const ClearAffine& op) {
    if (!op.w.rows)
        return op.p;
    auto m = clear_dot(op.p, op.w);
    for (int i = 0; i < m.rows; ++i)
        m.z[i * m.cols + i] += op.gamma;
    return m;
}

Matrix clear_wy(const Inputs& input, Mode mode, BoundaryErrors* errors = nullptr) {
    const int length = input.q.rows, count = (length + B - 1) / B;
    const int dk = input.k.cols, dv = input.v.cols;
    const bool serial = serial_schedule(mode), fused = fused_boundary(mode);
    Matrix result(length, dv, false), carry(dk, dv, false);
    for (int base = 0; base < count; base += serial ? 1 : 8) {
        const int n = std::min(serial ? 1 : 8, count - base);
        std::vector<ClearChunk> blocks;
        std::array<std::array<ClearAffine, 9>, 8> summaries;
        std::array<Matrix, 8> states;
        for (int i = 0; i < n; ++i) {
            blocks.push_back(clear_chunk(input, (base + i) * B));
            const auto& b = blocks.back();
            summaries[i][i + 1] = {b.p, b.w, b.bias, b.gamma};
        }
        const auto build = [&](auto&& self, int lo, int hi, bool keep) -> void {
            if (hi == lo + 1)
                return;
            const int mid = (lo + hi) / 2;
            self(self, lo, mid, true);
            self(self, mid, hi, keep);
            if (keep) {
                const auto& a = summaries[lo][mid];
                const auto& b = summaries[mid][hi];
                summaries[lo][hi] = {
                    clear_dot(clear_dense(b), clear_dense(a)), {}, clear_apply(b, a.bias, fused), 0};
            }
        };
        const auto scan = [&](auto&& self, int lo, int hi, const Matrix& state) -> void {
            if (hi == lo + 1) {
                states[lo] = state;
                return;
            }
            const int mid = (lo + hi) / 2;
            self(self, lo, mid, state);
            self(self, mid, hi, clear_apply(summaries[lo][mid], state, fused));
        };
        build(build, 0, n, base + n < count);
        scan(scan, 0, n, carry);
        if (base + n < count)
            carry = clear_apply(summaries[0][n], carry, fused, serial && base > 0 ? errors : nullptr);
        for (int i = 0; i < n; ++i) {
            const auto& block = blocks[i];
            auto u = clear_dot(block.w, states[i]);
            for (std::size_t j = 0; j < u.size(); ++j)
                u.z[j] = block.y.z[j] - u.z[j];
            auto y = clear_dot(block.read, u), from_state = clear_dot(block.qp, states[i]);
            for (std::size_t j = 0; j < y.size(); ++j)
                y.z[j] += from_state.z[j];
            const int start = (base + i) * B;
            insert(result, start, 0, slice(y, 0, std::min(length - start, B), 0, dv));
        }
    }
    return result;
}

Matrix clear_softmax(const Inputs& x) {
    const int t = x.q.rows, dk = x.q.cols, dv = x.v.cols;
    Matrix y(t, dv, false);
    for (int i = 0; i < t; ++i) {
        Words row(i + 1);
        W maximum = W{1} << 63;
        for (int j = 0; j <= i; ++j) {
            W dot = 0;
            for (int k = 0; k < dk; ++k)
                dot += x.q.z[i * dk + k] * x.k.z[j * dk + k];
            row[j] = nearest(dot);
            if ((row[j] ^ (W{1} << 63)) > (maximum ^ (W{1} << 63)))
                maximum = row[j];
        }
        W total = 0;
        for (W& score : row) {
            const W diff = std::min(low(F + 4), maximum - score);
            const W hi = static_cast<W>(One * std::exp(-static_cast<double>(diff & ~W{255}) / One));
            const W lo = static_cast<W>(One * std::exp(-static_cast<double>(diff & 255) / One));
            score = nearest(hi * lo);
            total += score;
        }
        const W reciprocal = (One << 6) / (total >> (F - 6));
        for (int j = 0; j <= i; ++j) {
            const W weight = nearest(row[j] * reciprocal);
            for (int k = 0; k < dv; ++k)
                y.z[i * dv + k] += weight * x.v.z[j * dv + k];
        }
        for (int j = 0; j < dv; ++j)
            y.z[i * dv + j] = nearest(y.z[i * dv + j]);
    }
    return y;
}

double decode(W z) {
    const double x = static_cast<double>(magnitude(z)) / One;
    return z >> 63 ? -x : x;
}

// Token-by-token FP64 GDN, independent of chunking and fixed-point gate order.
// Inputs use exactly the same decoded Q16 words as the two online parties.
double fp64_max_error(const Inputs& in, const W* output) {
    const int dk = in.k.cols, dv = in.v.cols;
    std::vector<double> state(dk * dv), delta(dv), prediction(dv), y(dv);
    double peak = 0;
    for (int t = 0; t < in.q.rows; ++t) {
        const double alpha = decode(in.alpha.z[t]), beta = decode(in.beta.z[t]);
        std::fill(prediction.begin(), prediction.end(), 0);
        std::fill(y.begin(), y.end(), 0);
        for (int i = 0; i < dk; ++i) {
            const double k = decode(in.k.z[t * dk + i]);
            for (int j = 0; j < dv; ++j) {
                double& s = state[i * dv + j];
                s *= alpha;
                prediction[j] += k * s;
            }
        }
        for (int j = 0; j < dv; ++j)
            delta[j] = beta * (decode(in.v.z[t * dv + j]) - prediction[j]);
        for (int i = 0; i < dk; ++i) {
            const double k = decode(in.k.z[t * dk + i]), q = decode(in.q.z[t * dk + i]);
            for (int j = 0; j < dv; ++j) {
                double& s = state[i * dv + j];
                s += k * delta[j];
                y[j] += q * s;
            }
        }
        for (int j = 0; j < dv; ++j) {
            const double error = std::abs(decode(output[t * dv + j]) - y[j]);
            check(std::isfinite(error), "non-finite FP64 reference");
            peak = std::max(peak, error);
        }
    }
    return peak;
}

W peak_rss() {
    rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
#ifdef __APPLE__
    return (static_cast<W>(usage.ru_maxrss) + 1023) / 1024;
#else
    return static_cast<W>(usage.ru_maxrss);
#endif
}

W read_le(std::istream& stream, int n) {
    std::array<unsigned char, 8> buf{};
    check(static_cast<bool>(stream.read(reinterpret_cast<char*>(buf.data()), n)), "truncated fixture");
    W x = 0;
    for (int i = 0; i < n; ++i)
        x |= W{buf[i]} << (8 * i);
    return x;
}

struct Source {
    int length = 0, heads = 0, layer = -1;
    std::string path;

    Words load_array(int field, int head) const {
        check(!path.empty(), "missing fixture path");
        std::ifstream file(path, std::ios::binary);
        check(static_cast<bool>(file), "cannot reopen fixture");
        const W vector = static_cast<W>(length) * D;
        W offset = 0;
        for (int i = 0; i < field; ++i)
            offset += heads * (i == 3 || i == 4 ? length : vector);
        const W size = field == 3 || field == 4 ? static_cast<W>(length) : vector;
        file.seekg(static_cast<std::streamoff>(32 + 8 * (offset + size * head)));
        Words words(size);
        // Both target machines are little endian. The portable decoder also
        // accepts fixtures on a big-endian POSIX build.
        for (W& word : words)
            word = read_le(file, 8);
        return words;
    }

    Inputs input(Context& ctx, int head) const {
        Inputs data{ctx.make(length, D), ctx.make(length, D), ctx.make(length, D), ctx.make(length, 1),
                    ctx.make(length, 1)};
        const std::array<Matrix*, 5> arrays{&data.q, &data.k, &data.v, &data.alpha, &data.beta};
        if (!path.empty()) {
            for (int field = 0; field < 5; ++field)
                arrays[field]->z = load_array(field, head);
            return data;
        }
        Key seed{};
        seed[0] = 20260305;
        seed[1] = static_cast<std::uint32_t>(head);
        Prg rng(seed);
        for (int i = 0; i < length; ++i) {
            data.alpha.z[i] = i == 13 || i == 271 ? 0 : One - 1 - rng.next() % 190;
            data.beta.z[i] = One / 2 + rng.next() % (One / 3);
            for (int j = 0; j < D; ++j) {
                data.q.z[i * D + j] = rng.next() % 4097 - 2048;
                data.k.z[i * D + j] = rng.next() % 8193 - 4096;
                data.v.z[i * D + j] = rng.next() % 32769 - 16384;
            }
        }
        return data;
    }
};

Source fixture(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    check(static_cast<bool>(file), "cannot open fixture");
    std::array<char, 8> magic{};
    check(static_cast<bool>(file.read(magic.data(), magic.size())) &&
              std::string(magic.data(), magic.size()) == "GDN2FX01",
          "invalid fixture magic");
    const W t = read_le(file, 4), h = read_le(file, 4), dk = read_le(file, 4), dv = read_le(file, 4),
            frac = read_le(file, 4), layer = read_le(file, 4);
    check(t <= 8192 && t > 0 && h > 0 && h <= 16 && dk == D && dv == D && frac == F && layer <= 23,
          "unsupported fixture dimensions");
    const W expected = 32 + h * t * (6 * D + 2) * 8;
    file.seekg(0, std::ios::end);
    check(file.tellg() == static_cast<std::streamoff>(expected), "wrong fixture length");
    return {static_cast<int>(t), static_cast<int>(h), static_cast<int>(layer), path};
}

// Fresh input shares come over dealer IPC. Their masked openings share the
// first online message across all heads, including the softmax baseline.
Head share_head(Circuit& g, const Source& source, int h) {
    auto& ctx = g.ctx;
    Inputs inputs;
    if (ctx.dealer())
        inputs = source.input(ctx, h);
    std::array<Matrix*, 5> data{&inputs.q, &inputs.k, &inputs.v, &inputs.alpha, &inputs.beta};
    Head head;
    for (int j = 0; j < 5; ++j) {
        int cols = j < 3 ? D : 1;
        auto& matrix = *data[j];
        if (ctx.party())
            matrix = ctx.make(source.length, cols);
        for (std::size_t off = 0; off < matrix.size(); off += KeyTile) {
            const auto n = std::min(KeyTile, matrix.size() - off);
            const std::size_t bytes = 2 * n * sizeof(W);
            if (ctx.dealer()) {
                if (ctx.shm_rings[0] && ctx.shm_rings[1]) {
                    auto* p0 = reinterpret_cast<W*>(ctx.shm_rings[0]->produce_acquire(bytes));
                    auto* p1 = reinterpret_cast<W*>(ctx.shm_rings[1]->produce_acquire(bytes));
                    for (std::size_t i = 0; i < n; ++i) {
                        const W share = ctx.rng.next(), a = ctx.rng.next(), b = ctx.rng.next();
                        p0[2 * i] = share;
                        p0[2 * i + 1] = a;
                        p1[2 * i] = matrix.z[off + i] - share;
                        p1[2 * i + 1] = b;
                        matrix.z[off + i] = a + b;
                    }
                    ctx.shm_rings[0]->produce_commit();
                    ctx.shm_rings[1]->produce_commit();
                } else {
                    Words packet(2 * n), other(2 * n);
                    for (std::size_t i = 0; i < n; ++i) {
                        const W share = ctx.rng.next(), a = ctx.rng.next(), b = ctx.rng.next();
                        packet[2 * i] = share;
                        packet[2 * i + 1] = a;
                        other[2 * i] = matrix.z[off + i] - share;
                        other[2 * i + 1] = b;
                        matrix.z[off + i] = a + b;
                    }
                    send_bytes(ctx.dealer_fds[0], packet.data(), bytes);
                    send_bytes(ctx.dealer_fds[1], other.data(), bytes);
                }
            } else {
                if (ctx.shm_rings[0]) {
                    auto start = Clock::now();
                    const auto* packet = reinterpret_cast<const W*>(ctx.shm_rings[0]->consume_acquire(bytes));
                    ctx.stats.prep_s += since(start);
                    for (std::size_t i = 0; i < n; ++i) {
                        matrix.z[off + i] = packet[2 * i] + packet[2 * i + 1];
                        matrix.mask[off + i] = packet[2 * i + 1];
                    }
                    ctx.shm_rings[0]->consume_release();
                } else {
                    Words packet(2 * n);
                    auto start = Clock::now();
                    recv_bytes(ctx.dealer_fds[0], packet.data(), bytes);
                    ctx.stats.prep_s += since(start);
                    for (std::size_t i = 0; i < n; ++i) {
                        matrix.z[off + i] = packet[2 * i] + packet[2 * i + 1];
                        matrix.mask[off + i] = packet[2 * i + 1];
                    }
                }
            }
        }
        Wire w{source.length, cols, 0, std::make_shared<Cell>(g.cache)};
        w.cell->store(std::move(matrix));
        head[j] = g.open(w, 64);
    }
    return head;
}
// ============================================================================
// End-to-end 24-layer Qwen3.5-0.8B vs 24-layer All-Attention 2PC runtime
// ============================================================================

Matrix make_clear_weight(int rows, int cols, int layer, int tag, int mag, bool positive_center = false) {
    Matrix m(rows, cols, false);
    const std::size_t n = m.size();
    const std::size_t tiles = (n + KeyTile - 1) / KeyTile;
    parallel_for(tiles, 4, [&](std::size_t tile) {
        Key seed{};
        seed[0] = 20260601u;
        seed[1] = static_cast<std::uint32_t>(layer + 100);
        seed[2] = static_cast<std::uint32_t>(tag);
        seed[3] = static_cast<std::uint32_t>(tile);
        Prg rng(seed);
        const std::size_t begin = tile * KeyTile;
        const std::size_t end = std::min(n, begin + KeyTile);
        const W span = static_cast<W>(2 * mag + 1);
        for (std::size_t i = begin; i < end; ++i) {
            if (positive_center)
                m.z[i] = static_cast<W>(One - mag + static_cast<std::int64_t>(rng.next() % span));
            else
                m.z[i] = static_cast<W>(static_cast<std::int64_t>(rng.next() % span) - mag);
        }
    });
    return m;
}

Matrix make_clear_embeddings(int length) {
    return make_clear_weight(length, E2E_HIDDEN, 0, 1, static_cast<int>(One / 2), false);
}

// Provision a linked pre-masked weight matrix (matching Table 5's linked setup contract):
// dealer holds z = r_0 + r_1; P0 holds (W + r, r_0); P1 holds (W + r, r_1).
Wire provision_weight(Circuit& g, int rows, int cols, int layer, int tag, int mag,
                      bool positive_center = false) {
    return g.local(rows, cols, 0, [=, &g] {
        auto& ctx = g.ctx;
        Matrix m = ctx.make(rows, cols);
        Matrix clear_w;
        if (ctx.dealer())
            clear_w = make_clear_weight(rows, cols, layer, tag, mag, positive_center);
        const std::size_t total = m.size();
        for (std::size_t off = 0; off < total; off += KeyTile) {
            const std::size_t n = std::min(KeyTile, total - off);
            const std::size_t bytes = 2 * n * sizeof(W);
            if (ctx.dealer()) {
                auto fill_w = [&](W* p0, W* p1) {
                    const auto start = Clock::now();
                    constexpr std::size_t grain = 256;
                    std::vector<Key> keys((n + grain - 1) / grain);
                    for (auto& k : keys)
                        k = ctx.rng.subkey();
                    parallel_for(keys.size(), 16, [&](std::size_t tile) {
                        Prg local(keys[tile]);
                        const std::size_t end = std::min(n, (tile + 1) * grain);
                        for (std::size_t i = tile * grain; i < end; ++i) {
                            const W r0 = local.next(), r1 = local.next();
                            const W r = r0 + r1;
                            const W z = clear_w.z[off + i] + r;
                            m.z[off + i] = r;
                            p0[2 * i] = z;
                            p0[2 * i + 1] = r0;
                            p1[2 * i] = z;
                            p1[2 * i + 1] = r1;
                        }
                    });
                    ctx.stats.prep_s += since(start);
                };
                if (ctx.shm_rings[0] && ctx.shm_rings[1]) {
                    auto* p0 = reinterpret_cast<W*>(ctx.shm_rings[0]->produce_acquire(bytes));
                    auto* p1 = reinterpret_cast<W*>(ctx.shm_rings[1]->produce_acquire(bytes));
                    fill_w(p0, p1);
                    ctx.shm_rings[0]->produce_commit();
                    ctx.shm_rings[1]->produce_commit();
                } else {
                    Words p0(2 * n), p1(2 * n);
                    fill_w(p0.data(), p1.data());
                    send_bytes(ctx.dealer_fds[0], p0.data(), bytes);
                    send_bytes(ctx.dealer_fds[1], p1.data(), bytes);
                }
                ctx.stats.dealer_bytes += 2 * bytes;
            } else {
                if (ctx.shm_rings[0]) {
                    const auto start = Clock::now();
                    const auto* pkt = reinterpret_cast<const W*>(ctx.shm_rings[0]->consume_acquire(bytes));
                    ctx.stats.prep_s += since(start);
                    ctx.stats.dealer_bytes += bytes;
                    parallel_for(n, 8192, [&](std::size_t i) {
                        m.z[off + i] = pkt[2 * i];
                        m.mask[off + i] = pkt[2 * i + 1];
                    });
                    ctx.shm_rings[0]->consume_release();
                } else {
                    Words pkt(2 * n);
                    const auto start = Clock::now();
                    recv_bytes(ctx.dealer_fds[0], pkt.data(), bytes);
                    ctx.stats.prep_s += since(start);
                    ctx.stats.dealer_bytes += bytes;
                    parallel_for(n, 8192, [&](std::size_t i) {
                        m.z[off + i] = pkt[2 * i];
                        m.mask[off + i] = pkt[2 * i + 1];
                    });
                }
            }
        }
        return m;
    });
}

Wire wire_from_matrix(Circuit& g, Matrix m) {
    const int r = m.rows, c = m.cols;
    auto holder = std::make_shared<Matrix>(std::move(m));
    return g.local(r, c, 0, [holder] { return std::move(*holder); });
}

Wire reshape_wire(Circuit& g, Wire x, int rows, int cols) {
    check(static_cast<std::size_t>(x.rows) * x.cols == static_cast<std::size_t>(rows) * cols,
          "incompatible reshape");
    return g.local(rows, cols, x.depth, [=] {
        auto m = x.get();
        m.rows = rows;
        m.cols = cols;
        return m;
    });
}

Wire scale_public(Circuit& g, Wire x, W scalar) {
    auto scaled = g.local(x.rows, x.cols, x.depth, [=] {
        auto m = x.get();
        parallel_for(m.z.size(), 16384, [&](std::size_t i) { m.z[i] *= scalar; });
        if (!m.mask.empty())
            parallel_for(m.mask.size(), 16384, [&](std::size_t i) { m.mask[i] *= scalar; });
        return m;
    });
    return g.ars(scaled);
}

struct Abs10 {
    Wire s, idx;
};
Abs10 clamp_abs_10(Circuit& g, Wire x) {
    auto s = sign(g, x);
    auto neg2x = g.neg(g.add(x, x));
    auto abs_x = g.add(x, choose(g, s, neg2x, 64));
    auto abs_q6 = g.shift(abs_x, 64, F - 6, Circuit::Shift::gap, W{1} << 62);
    auto inside = sign(g, public_add(g, abs_q6, W{0} - (W{1} << 10)));
    auto idx = public_add(g, choose(g, inside, public_add(g, abs_q6, W{0} - low(10)), 10), low(10));
    return {s, idx};
}

Wire silu_op(Circuit& g, Wire x) {
    auto a = clamp_abs_10(g, x);
    auto x_pos = g.add(x, choose(g, a.s, g.neg(x), 64));
    auto delta = lookup(g, a.idx, 10, Table::silu_delta);
    return g.add(x_pos, delta, true);
}

Wire softplus_op(Circuit& g, Wire x) {
    auto a = clamp_abs_10(g, x);
    auto x_pos = g.add(x, choose(g, a.s, g.neg(x), 64));
    auto delta = lookup(g, a.idx, 10, Table::softplus_delta);
    return g.add(x_pos, delta);
}

Wire sigmoid_op(Circuit& g, Wire x) {
    auto a = clamp_abs_10(g, x);
    auto u = lookup(g, a.idx, 10, Table::sigmoid_pos);
    auto diff = public_add(g, g.neg(g.add(u, u)), One);
    return g.add(u, choose(g, a.s, diff, 64));
}

Wire neg_exp_op(Circuit& g, Wire d) {
    constexpr int width = F + 4, cut = 8;
    auto inside = sign(g, public_add(g, d, W{0} - (W{1} << width)));
    auto clipped =
        public_add(g, choose(g, inside, public_add(g, d, W{0} - low(width)), width), low(width));
    auto hi = g.shift(clipped, width, cut, Circuit::Shift::trunc);
    return g.prod(lookup(g, hi, width - cut, Table::exp_hi), lookup(g, clipped, cut, Table::exp_lo), false,
                  -1, true);
}

Wire norm_op(Circuit& g, Wire x, int dim, Wire gain, bool div_by_dim) {
    const int rows = x.rows;
    auto sq = g.mul(x, x);
    auto sum_sq = g.local(rows, 1, sq.depth, [=, &g] {
        auto out = g.ctx.make(rows, 1);
        const auto& v = sq.get();
        const bool is_party = g.ctx.party();
        parallel_for(rows, 64, [&](std::size_t r) {
            W sz = 0, sm = 0;
            const std::size_t base = r * dim;
            for (int c = 0; c < dim; ++c) {
                sz += v.z[base + c];
                if (is_party)
                    sm += v.mask[base + c];
            }
            out.z[r] = sz;
            if (is_party)
                out.mask[r] = sm;
        });
        return out;
    });
    int log_dim = 0;
    if (div_by_dim) {
        for (int d = dim; d > 1; d >>= 1)
            ++log_dim;
    }
    const int sh = log_dim + (F - 6);
    auto idx_raw = g.shift(sum_sq, 64, sh, Circuit::Shift::gap, W{1} << 62);
    auto inside = sign(g, public_add(g, idx_raw, W{0} - (W{1} << 13)));
    auto idx = public_add(g, choose(g, inside, public_add(g, idx_raw, W{0} - low(13)), 13), low(13));
    auto inv_std = lookup(g, idx, 13, Table::inv_sqrt);
    auto normed = g.mul(x, inv_std);
    if (gain.cell)
        normed = g.mul(normed, gain);
    return normed;
}

Wire depthwise_conv4_op(Circuit& g, Wire x, Wire w_conv) {
    const int t = x.rows, cols = x.cols;
    auto raw = g.local(t, cols, std::max(x.depth, w_conv.depth), [=, &g] {
        const auto& src = x.get();
        const auto& w = w_conv.get();
        std::array<Matrix, 4> xs, ws;
        for (int k = 0; k < 4; ++k) {
            xs[k] = g.ctx.make(t, cols);
            if (t > k) {
                const std::size_t cnt = static_cast<std::size_t>(t - k) * cols;
                std::copy_n(src.z.begin(), cnt, xs[k].z.begin() + static_cast<std::size_t>(k) * cols);
                if (!src.mask.empty())
                    std::copy_n(src.mask.begin(), cnt,
                                xs[k].mask.begin() + static_cast<std::size_t>(k) * cols);
            }
            ws[k] = slice(w, k, 1, 0, cols);
        }
        return std::move(g.ctx.raw({{xs[0], ws[0], false},
                                    {xs[1], ws[1], false},
                                    {xs[2], ws[2], false},
                                    {xs[3], ws[3], false}},
                                   true)
                             .front());
    });
    return g.ars(g.open(raw, 64));
}

Wire partial_rope_op(Circuit& g, Wire x, int n_heads, int d_head) {
    const int t = x.rows;
    auto raw_rot = g.local(t, n_heads * E2E_ROPE_DIM, x.depth, [=, &g] {
        const auto& src = x.get();
        auto out = g.ctx.make(t, n_heads * E2E_ROPE_DIM);
        const bool is_party = g.ctx.party();
        parallel_for(t, 32, [&](std::size_t row) {
            for (int p = 0; p < E2E_ROPE_DIM / 2; ++p) {
                const double theta = static_cast<double>(row) *
                                     std::pow(10000.0, -2.0 * p / static_cast<double>(E2E_ROPE_DIM));
                const W cv = static_cast<W>(std::llround(One * std::cos(theta)));
                const W sv = static_cast<W>(std::llround(One * std::sin(theta)));
                for (int h = 0; h < n_heads; ++h) {
                    const std::size_t sidx = row * (n_heads * d_head) + h * d_head + 2 * p;
                    const std::size_t didx = row * (n_heads * E2E_ROPE_DIM) + h * E2E_ROPE_DIM + 2 * p;
                    out.z[didx] = cv * src.z[sidx] - sv * src.z[sidx + 1];
                    out.z[didx + 1] = sv * src.z[sidx] + cv * src.z[sidx + 1];
                    if (is_party) {
                        out.mask[didx] = cv * src.mask[sidx] - sv * src.mask[sidx + 1];
                        out.mask[didx + 1] = sv * src.mask[sidx] + cv * src.mask[sidx + 1];
                    }
                }
            }
        });
        return out;
    });
    auto rot = g.ars(raw_rot);
    return g.local(t, n_heads * d_head, std::max(x.depth, rot.depth), [=] {
        auto out = x.get();
        const auto& r = rot.get();
        const bool has_mask = !out.mask.empty();
        parallel_for(t, 32, [&](std::size_t row) {
            for (int h = 0; h < n_heads; ++h) {
                const std::size_t dst_off = row * (n_heads * d_head) + h * d_head;
                const std::size_t src_off = row * (n_heads * E2E_ROPE_DIM) + h * E2E_ROPE_DIM;
                for (int j = 0; j < E2E_ROPE_DIM; ++j) {
                    out.z[dst_off + j] = r.z[src_off + j];
                    if (has_mask)
                        out.mask[dst_off + j] = r.mask[src_off + j];
                }
            }
        });
        return out;
    });
}

Wire swiglu_ffn_op(Circuit& g, Wire h2, int layer) {
    auto gain = provision_weight(g, 1, E2E_HIDDEN, layer, 80, static_cast<int>(One / 8), true);
    auto h3 = norm_op(g, h2, E2E_HIDDEN, gain, true);
    auto w_gu = provision_weight(g, E2E_HIDDEN, 2 * E2E_FFN, layer, 81, 1024);
    auto w_dn = provision_weight(g, E2E_FFN, E2E_HIDDEN, layer, 82, 512);
    auto gu = g.mat(h3, w_gu);
    auto gate = g.sub(gu, 0, h2.rows, 0, E2E_FFN);
    auto up = g.sub(gu, 0, h2.rows, E2E_FFN, E2E_FFN);
    auto mid = g.mul(silu_op(g, gate), up);
    auto out = g.mat(mid, w_dn);
    return g.add(h2, out);
}

Matrix run_gdn_layer(Context& ctx, Matrix hidden, int layer, Mode wy_mode) {
    Circuit g(ctx);
    const int t = hidden.rows;
    auto h0 = wire_from_matrix(g, std::move(hidden));
    auto n1_gain = provision_weight(g, 1, E2E_HIDDEN, layer, 10, static_cast<int>(One / 8), true);
    auto h1 = norm_op(g, h0, E2E_HIDDEN, n1_gain, true);

    constexpr int CH = E2E_GDN_HEADS * D; // 2048
    auto w_qkvz = provision_weight(g, E2E_HIDDEN, 4 * CH, layer, 11, 1024);
    auto w_ab = provision_weight(g, E2E_HIDDEN, 2 * E2E_GDN_HEADS, layer, 12, 1024);
    auto qkvz = g.mat(h1, w_qkvz);
    auto ab = g.mat(h1, w_ab);

    auto qkv = g.sub(qkvz, 0, t, 0, 3 * CH);
    auto z_gate = g.sub(qkvz, 0, t, 3 * CH, CH);
    auto w_conv = provision_weight(g, 4, 3 * CH, layer, 13, static_cast<int>(One / 8));
    auto qkv_act = silu_op(g, depthwise_conv4_op(g, qkv, w_conv));

    auto q_raw = g.sub(qkv_act, 0, t, 0, CH);
    auto k_raw = g.sub(qkv_act, 0, t, CH, CH);
    auto v_all = g.sub(qkv_act, 0, t, 2 * CH, CH);

    auto q_norm = reshape_wire(g, norm_op(g, reshape_wire(g, q_raw, t * E2E_GDN_HEADS, D), D, Wire{}, false),
                               t, CH);
    auto k_norm = reshape_wire(g, norm_op(g, reshape_wire(g, k_raw, t * E2E_GDN_HEADS, D), D, Wire{}, false),
                               t, CH);
    const W q_scale = static_cast<W>(std::llround(One / std::sqrt(static_cast<double>(D))));
    auto q_scaled = scale_public(g, q_norm, q_scale);

    auto a_raw = g.sub(ab, 0, t, 0, E2E_GDN_HEADS);
    auto b_raw = g.sub(ab, 0, t, E2E_GDN_HEADS, E2E_GDN_HEADS);
    auto a_log = provision_weight(g, 1, E2E_GDN_HEADS, layer, 14, static_cast<int>(One / 4), true);
    auto alpha_all = neg_exp_op(g, g.mul(softplus_op(g, a_raw), a_log));
    auto beta_all = sigmoid_op(g, b_raw);

    std::vector<Wire> head_outs;
    head_outs.reserve(E2E_GDN_HEADS);
    for (int h = 0; h < E2E_GDN_HEADS; ++h) {
        Head head{g.sub(q_scaled, 0, t, h * D, D), g.sub(k_norm, 0, t, h * D, D),
                  g.sub(v_all, 0, t, h * D, D), g.sub(alpha_all, 0, t, h, 1), g.sub(beta_all, 0, t, h, 1)};
        head_outs.push_back(wy(g, head, wy_mode));
    }
    int y_depth = 0;
    for (const auto& ho : head_outs)
        y_depth = std::max(y_depth, ho.depth);
    auto y_cat = g.local(t, CH, y_depth, [head_outs = std::move(head_outs), t, &g] {
        auto out = g.ctx.make(t, CH);
        for (int h = 0; h < E2E_GDN_HEADS; ++h)
            insert(out, 0, h * D, head_outs[h].get());
        return out;
    });

    auto out_norm_gain = provision_weight(g, 1, D, layer, 15, static_cast<int>(One / 8), true);
    auto y_norm = reshape_wire(
        g, norm_op(g, reshape_wire(g, y_cat, t * E2E_GDN_HEADS, D), D, out_norm_gain, true), t, CH);
    auto y_gated = g.mul(y_norm, silu_op(g, z_gate));
    auto w_o = provision_weight(g, CH, E2E_HIDDEN, layer, 16, 768);
    auto h2 = g.add(h0, g.mat(y_gated, w_o));
    auto h_out = swiglu_ffn_op(g, h2, layer);

    g.run();
    ctx.stats.scratch_extent_bytes = std::max<W>(ctx.stats.scratch_extent_bytes, g.cache.disk.end);
    return std::move(h_out.get());
}

Matrix run_attn_layer(Context& ctx, Matrix hidden, int layer) {
    Circuit g(ctx);
    const int t = hidden.rows;
    auto h0 = wire_from_matrix(g, std::move(hidden));
    auto n1_gain = provision_weight(g, 1, E2E_HIDDEN, layer, 20, static_cast<int>(One / 8), true);
    auto h1 = norm_op(g, h0, E2E_HIDDEN, n1_gain, true);

    constexpr int Q_CH = E2E_ATTN_Q_HEADS * E2E_ATTN_DIM;   // 2048
    constexpr int KV_CH = E2E_ATTN_KV_HEADS * E2E_ATTN_DIM; // 512
    auto w_qkvg = provision_weight(g, E2E_HIDDEN, 2 * Q_CH + 2 * KV_CH, layer, 21, 1024);
    auto qkvg = g.mat(h1, w_qkvg);

    auto q_raw = g.sub(qkvg, 0, t, 0, Q_CH);
    auto g_raw = g.sub(qkvg, 0, t, Q_CH, Q_CH);
    auto k_raw = g.sub(qkvg, 0, t, 2 * Q_CH, KV_CH);
    auto v_all = g.sub(qkvg, 0, t, 2 * Q_CH + KV_CH, KV_CH);

    auto q_gain = provision_weight(g, 1, E2E_ATTN_DIM, layer, 22, static_cast<int>(One / 8), true);
    auto k_gain = provision_weight(g, 1, E2E_ATTN_DIM, layer, 23, static_cast<int>(One / 8), true);
    auto q_norm = reshape_wire(
        g, norm_op(g, reshape_wire(g, q_raw, t * E2E_ATTN_Q_HEADS, E2E_ATTN_DIM), E2E_ATTN_DIM, q_gain, true),
        t, Q_CH);
    auto k_norm = reshape_wire(
        g,
        norm_op(g, reshape_wire(g, k_raw, t * E2E_ATTN_KV_HEADS, E2E_ATTN_DIM), E2E_ATTN_DIM, k_gain, true),
        t, KV_CH);

    auto q_rope = scale_public(g, partial_rope_op(g, q_norm, E2E_ATTN_Q_HEADS, E2E_ATTN_DIM), One / 16);
    auto k_rope = partial_rope_op(g, k_norm, E2E_ATTN_KV_HEADS, E2E_ATTN_DIM);

    std::vector<Wire> head_outs;
    head_outs.reserve(E2E_ATTN_Q_HEADS);
    constexpr int group = E2E_ATTN_Q_HEADS / E2E_ATTN_KV_HEADS; // 4
    for (int h = 0; h < E2E_ATTN_Q_HEADS; ++h) {
        const int kv_h = h / group;
        head_outs.push_back(softmax_qkv(g, g.sub(q_rope, 0, t, h * E2E_ATTN_DIM, E2E_ATTN_DIM),
                                        g.sub(k_rope, 0, t, kv_h * E2E_ATTN_DIM, E2E_ATTN_DIM),
                                        g.sub(v_all, 0, t, kv_h * E2E_ATTN_DIM, E2E_ATTN_DIM)));
    }
    int y_depth = 0;
    for (const auto& ho : head_outs)
        y_depth = std::max(y_depth, ho.depth);
    auto y_cat = g.local(t, Q_CH, y_depth, [head_outs = std::move(head_outs), t, &g] {
        auto out = g.ctx.make(t, Q_CH);
        for (int h = 0; h < E2E_ATTN_Q_HEADS; ++h)
            insert(out, 0, h * E2E_ATTN_DIM, head_outs[h].get());
        return out;
    });

    auto y_gated = g.mul(y_cat, sigmoid_op(g, g_raw));
    auto w_o = provision_weight(g, Q_CH, E2E_HIDDEN, layer, 24, 768);
    auto h2 = g.add(h0, g.mat(y_gated, w_o));
    auto h_out = swiglu_ffn_op(g, h2, layer);

    g.run();
    ctx.stats.scratch_extent_bytes = std::max<W>(ctx.stats.scratch_extent_bytes, g.cache.disk.end);
    return std::move(h_out.get());
}

Matrix run_lm_head(Context& ctx, Matrix hidden) {
    Circuit g(ctx);
    const int t = hidden.rows;
    auto h0 = wire_from_matrix(g, std::move(hidden));
    auto last = g.sub(h0, t - 1, 1, 0, E2E_HIDDEN);
    auto gain = provision_weight(g, 1, E2E_HIDDEN, 99, 90, static_cast<int>(One / 8), true);
    auto normed = norm_op(g, last, E2E_HIDDEN, gain, true);
    auto w_vocab = provision_weight(g, E2E_HIDDEN, E2E_VOCAB, 99, 91, 1024);
    auto logits = g.mat(normed, w_vocab);
    g.run();
    ctx.stats.scratch_extent_bytes = std::max<W>(ctx.stats.scratch_extent_bytes, g.cache.disk.end);
    return std::move(logits.get());
}

Matrix evaluate_e2e(Context& ctx, int length, Mode mode) {
    // Share initial linked embeddings H_0 (T x 1024)
    Matrix hidden;
    {
        Circuit g(ctx);
        auto emb = provision_weight(g, length, E2E_HIDDEN, 0, 1, static_cast<int>(One / 2), false);
        g.run();
        hidden = std::move(emb.get());
    }
    const Mode wy_mode = mode == Mode::e2e_hybrid_h3 ? Mode::fused : Mode::fused_serial;
    for (int layer = 0; layer < e2e_layers; ++layer) {
        const bool is_attn = (mode == Mode::e2e_all_attn) || ((layer % 4) == 3);
        if (is_attn)
            hidden = run_attn_layer(ctx, std::move(hidden), layer);
        else
            hidden = run_gdn_layer(ctx, std::move(hidden), layer, wy_mode);
    }
    return run_lm_head(ctx, std::move(hidden));
}

// Independent cleartext integer oracle for bit-exact E2E verification (mismatches == 0)
Matrix clear_add_m(const Matrix& a, const Matrix& b) {
    Matrix out(a.rows, a.cols, false);
    parallel_for(out.size(), 16384, [&](std::size_t i) { out.z[i] = a.z[i] + b.z[i]; });
    return out;
}
Matrix clear_mul_bcast(const Matrix& a, const Matrix& b) {
    const int rows = std::max(a.rows, b.rows), cols = std::max(a.cols, b.cols);
    Matrix out(rows, cols, false);
    parallel_for(out.size(), 16384, [&](std::size_t i) {
        const int r = static_cast<int>(i / cols), c = static_cast<int>(i % cols);
        out.z[i] = nearest(a.z[broadcast_index(a, r, c)] * b.z[broadcast_index(b, r, c)]);
    });
    return out;
}
Matrix clear_scale_public(const Matrix& x, W scalar) {
    Matrix out(x.rows, x.cols, false);
    parallel_for(out.size(), 16384, [&](std::size_t i) { out.z[i] = nearest(x.z[i] * scalar); });
    return out;
}
Matrix clear_silu(const Matrix& x) {
    Matrix out(x.rows, x.cols, false);
    parallel_for(out.size(), 8192, [&](std::size_t i) {
        const W v = x.z[i], s = v >> 63;
        const W abs_x = s ? (W{0} - v) : v;
        const W abs_q6 = abs_x >> (F - 6);
        const W idx = abs_q6 < 1024 ? abs_q6 : 1023;
        out.z[i] = (s ? W{0} : v) - eval_table(Table::silu_delta, idx);
    });
    return out;
}
Matrix clear_softplus(const Matrix& x) {
    Matrix out(x.rows, x.cols, false);
    parallel_for(out.size(), 8192, [&](std::size_t i) {
        const W v = x.z[i], s = v >> 63;
        const W abs_x = s ? (W{0} - v) : v;
        const W abs_q6 = abs_x >> (F - 6);
        const W idx = abs_q6 < 1024 ? abs_q6 : 1023;
        out.z[i] = (s ? W{0} : v) + eval_table(Table::softplus_delta, idx);
    });
    return out;
}
Matrix clear_sigmoid(const Matrix& x) {
    Matrix out(x.rows, x.cols, false);
    parallel_for(out.size(), 8192, [&](std::size_t i) {
        const W v = x.z[i], s = v >> 63;
        const W abs_x = s ? (W{0} - v) : v;
        const W abs_q6 = abs_x >> (F - 6);
        const W idx = abs_q6 < 1024 ? abs_q6 : 1023;
        const W u = eval_table(Table::sigmoid_pos, idx);
        out.z[i] = s ? (One - u) : u;
    });
    return out;
}
Matrix clear_neg_exp(const Matrix& d) {
    Matrix out(d.rows, d.cols, false);
    parallel_for(out.size(), 8192, [&](std::size_t i) {
        const W inside = ((d.z[i] - (W{1} << (F + 4))) >> 63) & 1;
        const W c = inside ? (d.z[i] & low(F + 4)) : low(F + 4);
        out.z[i] = nearest(eval_table(Table::exp_hi, c >> 8) * eval_table(Table::exp_lo, c & 255));
    });
    return out;
}
Matrix clear_norm(const Matrix& x, int dim, const Matrix* gain, bool div_by_dim) {
    const int rows = static_cast<int>(x.size() / dim);
    Matrix out(x.rows, x.cols, false);
    int log_dim = 0;
    if (div_by_dim)
        for (int d = dim; d > 1; d >>= 1)
            ++log_dim;
    const int sh = log_dim + (F - 6);
    parallel_for(rows, 64, [&](std::size_t r) {
        W sum_sq = 0;
        const std::size_t base = r * dim;
        for (int c = 0; c < dim; ++c)
            sum_sq += nearest(x.z[base + c] * x.z[base + c]);
        const W idx_raw = sum_sq >> sh;
        const W idx = idx_raw < 8192 ? idx_raw : 8191;
        const W inv_std = eval_table(Table::inv_sqrt, idx);
        for (int c = 0; c < dim; ++c) {
            W y = nearest(x.z[base + c] * inv_std);
            if (gain)
                y = nearest(y * gain->z[c]);
            out.z[base + c] = y;
        }
    });
    return out;
}
Matrix clear_conv4(const Matrix& x, const Matrix& w) {
    const int t = x.rows, cols = x.cols;
    Matrix out(t, cols, false);
    parallel_for(t, 32, [&](std::size_t row) {
        for (int c = 0; c < cols; ++c) {
            W acc = 0;
            for (int k = 0; k < 4; ++k)
                if (static_cast<int>(row) >= k)
                    acc += x.z[(row - k) * cols + c] * w.z[k * cols + c];
            out.z[row * cols + c] = nearest(acc);
        }
    });
    return out;
}
Matrix clear_rope(Matrix x, int n_heads, int d_head) {
    const int t = x.rows;
    parallel_for(t, 32, [&](std::size_t row) {
        for (int p = 0; p < E2E_ROPE_DIM / 2; ++p) {
            const double theta =
                static_cast<double>(row) * std::pow(10000.0, -2.0 * p / static_cast<double>(E2E_ROPE_DIM));
            const W cv = static_cast<W>(std::llround(One * std::cos(theta)));
            const W sv = static_cast<W>(std::llround(One * std::sin(theta)));
            for (int h = 0; h < n_heads; ++h) {
                const std::size_t off = row * (n_heads * d_head) + h * d_head + 2 * p;
                const W e = x.z[off], o = x.z[off + 1];
                x.z[off] = nearest(cv * e - sv * o);
                x.z[off + 1] = nearest(sv * e + cv * o);
            }
        }
    });
    return x;
}
Matrix clear_softmax_qkv(const Matrix& q, const Matrix& k, const Matrix& v) {
    const int t = q.rows, dk = q.cols, dv = v.cols;
    Matrix y(t, dv, false);
    parallel_for(t, 16, [&](std::size_t i) {
        Words row(i + 1);
        W maximum = W{1} << 63;
        for (std::size_t j = 0; j <= i; ++j) {
            W dot = 0;
            for (int c = 0; c < dk; ++c)
                dot += q.z[i * dk + c] * k.z[j * dk + c];
            row[j] = nearest(dot);
            if ((row[j] ^ (W{1} << 63)) > (maximum ^ (W{1} << 63)))
                maximum = row[j];
        }
        W total = 0;
        for (W& score : row) {
            const W diff = std::min(low(F + 4), maximum - score);
            score = nearest(eval_table(Table::exp_hi, diff >> 8) * eval_table(Table::exp_lo, diff & 255));
            total += score;
        }
        const W reciprocal = eval_table(Table::inverse, total >> (F - 6));
        for (std::size_t j = 0; j <= i; ++j) {
            const W weight = nearest(row[j] * reciprocal);
            for (int c = 0; c < dv; ++c)
                y.z[i * dv + c] += weight * v.z[j * dv + c];
        }
        for (int c = 0; c < dv; ++c)
            y.z[i * dv + c] = nearest(y.z[i * dv + c]);
    });
    return y;
}
Matrix clear_swiglu_ffn(const Matrix& h2, int layer) {
    const auto gain = make_clear_weight(1, E2E_HIDDEN, layer, 80, static_cast<int>(One / 8), true);
    const auto h3 = clear_norm(h2, E2E_HIDDEN, &gain, true);
    const auto w_gu = make_clear_weight(E2E_HIDDEN, 2 * E2E_FFN, layer, 81, 1024);
    const auto w_dn = make_clear_weight(E2E_FFN, E2E_HIDDEN, layer, 82, 512);
    const auto gu = clear_dot(h3, w_gu);
    const auto gate = slice(gu, 0, h2.rows, 0, E2E_FFN);
    const auto up = slice(gu, 0, h2.rows, E2E_FFN, E2E_FFN);
    const auto mid = clear_mul_bcast(clear_silu(gate), up);
    return clear_add_m(h2, clear_dot(mid, w_dn));
}
Matrix clear_e2e_model(int length, Mode mode) {
    Matrix hidden = make_clear_embeddings(length);
    const Mode wy_mode = mode == Mode::e2e_hybrid_h3 ? Mode::fused : Mode::fused_serial;
    for (int layer = 0; layer < e2e_layers; ++layer) {
        const bool is_attn = (mode == Mode::e2e_all_attn) || ((layer % 4) == 3);
        if (!is_attn) {
            constexpr int CH = E2E_GDN_HEADS * D;
            const auto n1g = make_clear_weight(1, E2E_HIDDEN, layer, 10, static_cast<int>(One / 8), true);
            const auto h1 = clear_norm(hidden, E2E_HIDDEN, &n1g, true);
            const auto qkvz = clear_dot(h1, make_clear_weight(E2E_HIDDEN, 4 * CH, layer, 11, 1024));
            const auto ab = clear_dot(h1, make_clear_weight(E2E_HIDDEN, 2 * E2E_GDN_HEADS, layer, 12, 1024));
            const auto qkv = slice(qkvz, 0, length, 0, 3 * CH);
            const auto z_gate = slice(qkvz, 0, length, 3 * CH, CH);
            const auto w_conv = make_clear_weight(4, 3 * CH, layer, 13, static_cast<int>(One / 8));
            const auto qkv_act = clear_silu(clear_conv4(qkv, w_conv));
            const W q_scale = static_cast<W>(std::llround(One / std::sqrt(static_cast<double>(D))));
            const auto q_sc = clear_scale_public(clear_norm(slice(qkv_act, 0, length, 0, CH), D, nullptr, false), q_scale);
            const auto k_nm = clear_norm(slice(qkv_act, 0, length, CH, CH), D, nullptr, false);
            const auto v_all = slice(qkv_act, 0, length, 2 * CH, CH);
            const auto a_log = make_clear_weight(1, E2E_GDN_HEADS, layer, 14, static_cast<int>(One / 4), true);
            const auto alpha_all = clear_neg_exp(clear_mul_bcast(clear_softplus(slice(ab, 0, length, 0, E2E_GDN_HEADS)), a_log));
            const auto beta_all = clear_sigmoid(slice(ab, 0, length, E2E_GDN_HEADS, E2E_GDN_HEADS));
            Matrix y_cat(length, CH, false);
            for (int h = 0; h < E2E_GDN_HEADS; ++h) {
                Inputs in{slice(q_sc, 0, length, h * D, D), slice(k_nm, 0, length, h * D, D),
                          slice(v_all, 0, length, h * D, D), slice(alpha_all, 0, length, h, 1),
                          slice(beta_all, 0, length, h, 1)};
                insert(y_cat, 0, h * D, clear_wy(in, wy_mode));
            }
            const auto og = make_clear_weight(1, D, layer, 15, static_cast<int>(One / 8), true);
            const auto y_gated = clear_mul_bcast(clear_norm(y_cat, D, &og, true), clear_silu(z_gate));
            const auto h2 = clear_add_m(hidden, clear_dot(y_gated, make_clear_weight(CH, E2E_HIDDEN, layer, 16, 768)));
            hidden = clear_swiglu_ffn(h2, layer);
        } else {
            constexpr int Q_CH = E2E_ATTN_Q_HEADS * E2E_ATTN_DIM;
            constexpr int KV_CH = E2E_ATTN_KV_HEADS * E2E_ATTN_DIM;
            const auto n1g = make_clear_weight(1, E2E_HIDDEN, layer, 20, static_cast<int>(One / 8), true);
            const auto h1 = clear_norm(hidden, E2E_HIDDEN, &n1g, true);
            const auto qkvg = clear_dot(h1, make_clear_weight(E2E_HIDDEN, 2 * Q_CH + 2 * KV_CH, layer, 21, 1024));
            const auto qg = make_clear_weight(1, E2E_ATTN_DIM, layer, 22, static_cast<int>(One / 8), true);
            const auto kg = make_clear_weight(1, E2E_ATTN_DIM, layer, 23, static_cast<int>(One / 8), true);
            const auto q_rope = clear_scale_public(
                clear_rope(clear_norm(slice(qkvg, 0, length, 0, Q_CH), E2E_ATTN_DIM, &qg, true),
                           E2E_ATTN_Q_HEADS, E2E_ATTN_DIM),
                One / 16);
            const auto g_raw = slice(qkvg, 0, length, Q_CH, Q_CH);
            const auto k_rope =
                clear_rope(clear_norm(slice(qkvg, 0, length, 2 * Q_CH, KV_CH), E2E_ATTN_DIM, &kg, true),
                           E2E_ATTN_KV_HEADS, E2E_ATTN_DIM);
            const auto v_all = slice(qkvg, 0, length, 2 * Q_CH + KV_CH, KV_CH);
            Matrix y_cat(length, Q_CH, false);
            constexpr int group = E2E_ATTN_Q_HEADS / E2E_ATTN_KV_HEADS;
            for (int h = 0; h < E2E_ATTN_Q_HEADS; ++h) {
                const int kv_h = h / group;
                insert(y_cat, 0, h * E2E_ATTN_DIM,
                       clear_softmax_qkv(slice(q_rope, 0, length, h * E2E_ATTN_DIM, E2E_ATTN_DIM),
                                         slice(k_rope, 0, length, kv_h * E2E_ATTN_DIM, E2E_ATTN_DIM),
                                         slice(v_all, 0, length, kv_h * E2E_ATTN_DIM, E2E_ATTN_DIM)));
            }
            const auto y_gated = clear_mul_bcast(y_cat, clear_sigmoid(g_raw));
            const auto h2 = clear_add_m(hidden, clear_dot(y_gated, make_clear_weight(Q_CH, E2E_HIDDEN, layer, 24, 768)));
            hidden = clear_swiglu_ffn(h2, layer);
        }
    }
    const auto last = slice(hidden, length - 1, 1, 0, E2E_HIDDEN);
    const auto fn_g = make_clear_weight(1, E2E_HIDDEN, 99, 90, static_cast<int>(One / 8), true);
    const auto normed = clear_norm(last, E2E_HIDDEN, &fn_g, true);
    const auto w_vocab = make_clear_weight(E2E_HIDDEN, E2E_VOCAB, 99, 91, 1024);
    Matrix logits(1, E2E_VOCAB, false);
    parallel_for(E2E_VOCAB, 1024, [&](std::size_t col) {
        W acc = 0;
        for (int k = 0; k < E2E_HIDDEN; ++k)
            acc += normed.z[k] * w_vocab.z[static_cast<std::size_t>(k) * E2E_VOCAB + col];
        logits.z[col] = nearest(acc);
    });
    return logits;
}

std::vector<Matrix> evaluate(Context& ctx, const Source& source, Mode mode, bool verify) {
    if (e2e_mode(mode)) {
        auto logits = evaluate_e2e(ctx, source.length, mode);
        std::vector<Matrix> result;
        if (verify && ctx.party())
            result.push_back(std::move(logits));
        return result;
    }
    Circuit g(ctx);
    std::vector<Wire> outputs;
    for (int h = 0; h < source.heads; ++h) {
        auto input = share_head(g, source, h);
        outputs.push_back(mode == Mode::softmax ? softmax(g, input) : wy(g, input, mode));
    }
    g.run();
    ctx.stats.scratch_extent_bytes = std::max<W>(ctx.stats.scratch_extent_bytes, g.cache.disk.end);
    std::vector<Matrix> result;
    if (verify && ctx.party())
        for (const auto& w : outputs)
            result.push_back(w.get());
    return result;
}
int tcp_endpoint(int id, int listener, const sockaddr_in& address) {
    int fd = -1;
    if (id == 0) {
        fd = accept(listener, nullptr, nullptr);
    } else {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        check(fd >= 0, "TCP client socket creation failed");
        check(connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
              "TCP loopback connect failed");
    }
    check(fd >= 0, "TCP loopback accept failed");
    int enabled = 1;
    check(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) == 0, "TCP_NODELAY failed");
    int buf_sz = 16 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    return fd;
}

struct Run {
    std::array<Stats, 2> parties{};
    double streaming_wall_s = 0, dealer_generation_s = 0;
    W dealer_scratch_bytes = 0;
    W dealer_rss_kb = 0, mismatches = 0, fixture_mismatches = 0;
    BoundaryErrors boundary_errors{};
    double max_abs_diff_fp64 = 0;
    Words output;
    bool tcp = true;
};

void set_threads(int threads) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

int wait_for(pid_t pid) {
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

void pin_role_cpus(int id) {
#ifdef __linux__
    if (!pin_cpus)
        return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(id) + "/cpulist");
    std::string line;
    int added = 0;
    if (f && std::getline(f, line)) {
        std::size_t pos = 0;
        while (pos < line.size()) {
            const auto comma = line.find(',', pos);
            const auto tok = line.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const auto dash = tok.find('-');
            if (dash == std::string::npos) {
                const int c = std::stoi(tok);
                if (c >= 0 && c < CPU_SETSIZE) {
                    CPU_SET(c, &mask);
                    ++added;
                }
            } else {
                const int a = std::stoi(tok.substr(0, dash));
                const int b = std::stoi(tok.substr(dash + 1));
                for (int c = a; c <= b && c < CPU_SETSIZE; ++c) {
                    if (c >= 0) {
                        CPU_SET(c, &mask);
                        ++added;
                    }
                }
            }
            if (comma == std::string::npos)
                break;
            pos = comma + 1;
        }
    }
    if (added > 0) {
        sched_setaffinity(0, sizeof(mask), &mask);
        return;
    }
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0)
        return;
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &cur))
            cpus.push_back(c);
    if (cpus.size() < 4)
        return;
    const std::size_t half = cpus.size() / 2;
    const std::size_t lo = id == 0 ? 0 : half;
    const std::size_t hi = id == 0 ? half : cpus.size();
    for (std::size_t i = lo; i < hi; ++i)
        CPU_SET(cpus[i], &mask);
    sched_setaffinity(0, sizeof(mask), &mask);
#else
    (void)id;
#endif
}

Run execute(const Source& source, Mode mode, bool verify, int threads, bool tcp = true) {
    int listener = -1;
    sockaddr_in address{};
    if (tcp) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        check(listener >= 0, "TCP listen socket creation failed");
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t size = sizeof(address);
        if (bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            listen(listener, 1) != 0 ||
            getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
            const std::string error = std::string("TCP loopback setup failed: ") + std::strerror(errno);
            close(listener);
            throw std::runtime_error(error);
        }
    }

    std::array<std::array<int, 2>, 2> channels{{{{-1, -1}}, {{-1, -1}}}};
    std::array<int, 2> unix_peer{{-1, -1}};
    std::array<pid_t, 2> pids{{-1, -1}};
    std::array<ShmRing*, 2> shm_rings{{nullptr, nullptr}};
    bool dealer_pinned_shm = false;
    auto cleanup = [&] {
        for (auto* r : shm_rings)
            if (r)
                r->failed.store(true, std::memory_order_release);
        if (listener >= 0)
            close(listener);
        for (int fd : unix_peer)
            if (fd >= 0)
                close(fd);
        for (auto& pair : channels)
            for (int fd : pair)
                if (fd >= 0)
                    close(fd);
        for (const auto pid : pids)
            if (pid > 0)
                kill(pid, SIGTERM);
        for (const auto pid : pids)
            if (pid > 0)
                wait_for(pid);
#ifdef USE_CUDA
        if (dealer_pinned_shm) {
            for (auto* r : shm_rings)
                if (r)
                    day6_gpu::unregister_host(r->data);
            dealer_pinned_shm = false;
        }
#else
        (void)dealer_pinned_shm;
#endif
        for (auto*& r : shm_rings) {
            if (r) {
                ShmRing::destroy(r);
                r = nullptr;
            }
        }
    };

    Run result;
    result.tcp = tcp;
    const auto wall = Clock::now();
    try {
        for (auto& pair : channels)
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()) == 0, "dealer socketpair failed");
        if (!tcp)
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, unix_peer.data()) == 0, "test socketpair failed");
        if (use_shm) {
            shm_rings[0] = ShmRing::create();
            shm_rings[1] = ShmRing::create();
        }
        for (int id = 0; id < 2; ++id) {
            pids[id] = fork();
            check(pids[id] >= 0, "fork for a party failed");
            if (pids[id] == 0) {
                try {
                    close(channels[0][0]);
                    close(channels[1][0]);
                    close(channels[1 - id][1]);
                    const int link = tcp ? tcp_endpoint(id, listener, address) : unix_peer[id];
                    if (tcp)
                        close(listener);
                    else
                        close(unix_peer[1 - id]);
                    pin_role_cpus(id);
                    set_threads(threads);
                    bool party_pinned_shm = false;
#ifdef USE_CUDA
                    if (use_gpu) {
                        const int dev = gpu_device >= 0 ? gpu_device : id;
                        check(day6_gpu::init(dev), "GPU initialization failed in party process");
                        if (pin_shm && shm_rings[id])
                            party_pinned_shm =
                                day6_gpu::register_host(shm_rings[id]->data, sizeof(shm_rings[id]->data));
                    }
#else
                    (void)party_pinned_shm;
#endif
                    Context party{id == 0 ? Role::p0 : Role::p1, link, {channels[id][1], -1}, Prg{}, {},
                                  {shm_rings[id], nullptr}};
                    const auto start = Clock::now();
                    auto outputs = evaluate(party, source, mode, verify);
                    party.stats.total_s = since(start);
                    for (auto& out : outputs) {
                        for (std::size_t i = 0; i < out.size(); ++i)
                            out.z[i] = (party.first() ? out.z[i] : 0) - out.mask[i];
                        send_bytes(channels[id][1], out.z.data(), out.size() * sizeof(W));
                    }
                    party.stats.online_s = std::max(0.0, party.stats.total_s - party.stats.prep_s);
                    party.stats.peak_rss_kb = peak_rss();
                    send_object(channels[id][1], party.stats);
#ifdef USE_CUDA
                    if (party_pinned_shm && shm_rings[id])
                        day6_gpu::unregister_host(shm_rings[id]->data);
#endif
                    close(link);
                    close(channels[id][1]);
                    _exit(0);
                } catch (const std::exception& error) {
                    if (shm_rings[id])
                        shm_rings[id]->failed.store(true, std::memory_order_release);
                    std::cerr << "party" << id << ": " << error.what() << std::endl;
                    _exit(1);
                }
            }
        }
        if (tcp)
            close(listener);
        listener = -1;
        for (auto& fd : unix_peer)
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        for (auto& pair : channels) {
            close(pair[1]);
            pair[1] = -1;
        }
        // Entropy is sampled after fork so neither party inherits the dealer seed.
        set_threads(dealer_threads > 0 ? dealer_threads : threads);
#ifdef USE_CUDA
        if (use_gpu_dealer) {
            const int ddev = gpu_device >= 0 ? gpu_device : 0;
            check(day6_gpu::init(ddev), "GPU initialization failed in dealer process");
            if (pin_shm && shm_rings[0] && shm_rings[1]) {
                const bool p0 = day6_gpu::register_host(shm_rings[0]->data, sizeof(shm_rings[0]->data));
                const bool p1 = day6_gpu::register_host(shm_rings[1]->data, sizeof(shm_rings[1]->data));
                dealer_pinned_shm = p0 && p1;
            }
        }
#endif
        Context dealer{Role::dealer, -1, {channels[0][0], channels[1][0]}, Prg(Prg::entropy()), {}, shm_rings};
        evaluate(dealer, source, mode, verify);
        if (verify) {
            if (e2e_mode(mode)) {
                Words a(E2E_VOCAB), b(E2E_VOCAB);
                recv_bytes(channels[0][0], a.data(), a.size() * sizeof(W));
                recv_bytes(channels[1][0], b.data(), b.size() * sizeof(W));
                for (std::size_t i = 0; i < a.size(); ++i)
                    a[i] += b[i];
                result.output = std::move(a);
            } else {
                for (int h = 0; h < source.heads; ++h) {
                    Words a(static_cast<std::size_t>(source.length) * D), b(a.size());
                    recv_bytes(channels[0][0], a.data(), a.size() * sizeof(W));
                    recv_bytes(channels[1][0], b.data(), b.size() * sizeof(W));
                    for (std::size_t i = 0; i < a.size(); ++i)
                        a[i] += b[i];
                    result.output.insert(result.output.end(), a.begin(), a.end());
                }
            }
        }
        for (int id = 0; id < 2; ++id)
            recv_object(channels[id][0], result.parties[id]);
        result.streaming_wall_s = since(wall);
        result.dealer_generation_s = dealer.stats.prep_s;
        result.dealer_rss_kb = peak_rss();
        result.dealer_scratch_bytes = dealer.stats.scratch_extent_bytes;
        for (auto& pid : pids) {
            const int status = wait_for(pid);
            pid = -1;
            check(status == 0, "party process failed");
        }
        const auto& a = result.parties[0];
        const auto& b = result.parties[1];
        check(a.tx_bytes == b.rx_bytes && b.tx_bytes == a.rx_bytes && a.rounds == b.rounds &&
                  a.ars_calls == b.ars_calls && a.beaver_muls == b.beaver_muls &&
                  a.dealer_bytes + b.dealer_bytes == dealer.stats.dealer_bytes,
              "party counters disagree");
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
    if (verify) {
        if (e2e_mode(mode)) {
            const auto reference = clear_e2e_model(source.length, mode);
            for (std::size_t i = 0; i < reference.size(); ++i)
                result.mismatches += reference.z[i] != result.output[i];
        } else {
            Context clear{Role::reference, -1, {-1, -1}, Prg{}, {}, {nullptr, nullptr}};
            for (int h = 0; h < source.heads; ++h) {
                const auto input = source.input(clear, h);
                const auto reference =
                    mode == Mode::softmax ? clear_softmax(input) : clear_wy(input, mode, &result.boundary_errors);
                const auto offset = h * reference.size();
                for (std::size_t i = 0; i < reference.size(); ++i)
                    result.mismatches += reference.z[i] != result.output[offset + i];
                if (mode != Mode::softmax)
                    result.max_abs_diff_fp64 =
                        std::max(result.max_abs_diff_fp64, fp64_max_error(input, result.output.data() + offset));
                if (!source.path.empty() && mode != Mode::fused_serial) {
                    const int field = mode == Mode::serial ? 5 : mode == Mode::hybrid ? 6 : 7;
                    const auto expected = source.load_array(field, h);
                    for (std::size_t i = 0; i < expected.size(); ++i)
                        result.fixture_mismatches += expected[i] != result.output[offset + i];
                }
            }
        }
    }
    return result;
}

void print_party(const Stats& s) {
    std::cout << "{\"tx_bytes\":" << s.tx_bytes << ",\"rx_bytes\":" << s.rx_bytes
              << ",\"rounds\":" << s.rounds << ",\"ars_calls\":" << s.ars_calls
              << ",\"ars_batches\":" << s.ars_batches << ",\"beaver_muls\":" << s.beaver_muls
              << ",\"raw_open_elements\":" << s.raw_open_elements << ",\"thin_elements\":" << s.thin_elements
              << ",\"dealer_bytes\":" << s.dealer_bytes << ",\"peak_rss_kb\":" << s.peak_rss_kb
              << ",\"online_s\":" << s.online_s << ",\"prep_s\":" << s.prep_s
              << ",\"exchange_s\":" << s.exchange_s << ",\"scratch_extent_bytes\":" << s.scratch_extent_bytes
              << ",\"pacing_wait_s\":" << s.pacing_wait_s << ",\"total_s\":" << s.total_s << "}";
}

void print_run(const Source& source, Mode mode, const Run& run, const char* kind, int rep, int threads) {
    const auto& a = run.parties[0];
    const auto& b = run.parties[1];
    const W wire = a.tx_bytes + a.rx_bytes;
    const double wait = std::max(a.pacing_wait_s, b.pacing_wait_s);
    const bool verified = std::strcmp(kind, "verify") == 0;
    std::cout << "{\"kind\":\"" << kind << "\",\"transport\":\""
              << (run.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"T\":" << source.length
              << ",\"heads\":" << source.heads << ",\"mode\":\"" << name(mode) << "\",\"rep\":" << rep
              << ",\"threads_per_process\":" << threads
#ifdef _OPENMP
              << ",\"openmp\":true"
#else
              << ",\"openmp\":false"
#endif
              << ",\"gpu\":" << (use_gpu ? "true" : "false")
              << ",\"gpu_dealer\":" << (use_gpu_dealer ? "true" : "false")
              << ",\"gpu_dcf\":" << (use_gpu_dcf ? "true" : "false")
              << ",\"gap_ars\":" << (use_gap_ars ? "true" : "false")
              << ",\"shm_ipc\":" << (use_shm ? "true" : "false")
              << ",\"layers\":" << (e2e_mode(mode) ? e2e_layers : 1)
              << ",\"layer\":" << source.layer << ",\"tx_bytes\":" << a.tx_bytes
              << ",\"rx_bytes\":" << a.rx_bytes << ",\"rounds\":" << a.rounds
              << ",\"ars_calls\":" << a.ars_calls << ",\"beaver_muls\":" << a.beaver_muls
              << ",\"logical_serialized_dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"online_s\":" << std::max(a.online_s, b.online_s)
              << ",\"prep_s\":" << std::max(a.prep_s, b.prep_s) << ",\"total_s\":" << run.streaming_wall_s
              << ",\"dealer_generation_s\":" << run.dealer_generation_s
              << ",\"dealer_peak_rss_kb\":" << run.dealer_rss_kb
              << ",\"dealer_scratch_extent_bytes\":" << run.dealer_scratch_bytes
              << ",\"peak_rss_kb\":" << std::max({a.peak_rss_kb, b.peak_rss_kb, run.dealer_rss_kb})
              << ",\"mismatches\":" << (verified ? std::to_string(run.mismatches) : "null")
              << ",\"fixture_mismatches\":"
              << (verified && !source.path.empty() && mode != Mode::fused_serial ? std::to_string(run.fixture_mismatches) : "null")
              << ",\"pacing\":{\"rtt_ms\":" << pacing.rtt_ms << ",\"bw_mbps\":" << pacing.bw_mbps << "}"
              << ",\"pacing_wait_s\":" << wait << ",\"raw_compute_and_ipc_s\":" << run.streaming_wall_s - wait
              << ",\"network_model_s\":" << pacing.model(a.rounds, wire) << ",\"party0\":";
    print_party(a);
    std::cout << ",\"party1\":";
    print_party(b);
    if (verified && mode != Mode::softmax && !e2e_mode(mode))
        std::cout << ",\"max_abs_diff_fp64\":" << run.max_abs_diff_fp64;
    if (verified && serial_schedule(mode) && !e2e_mode(mode)) {
        const auto& e = run.boundary_errors;
        check(e.elements == a.thin_elements, "oracle boundary count differs from online circuit");
        std::cout << ",\"boundary_errors\":{\"elements\":" << e.elements
                  << ",\"strictly_better\":" << e.strictly_better
                  << ",\"separate_max_raw\":" << e.separate_max
                  << ",\"fused_max_raw\":" << e.fused_max << "}";
    }
    std::cout << "}" << std::endl;
}

int thin_boundaries(int chunks) {
    // For b=d_k all non-leaf summaries are dense. Count leaf applies
    // from public tree structure, independently of the protocol counters.
    const auto merges = [](auto self, int n, bool summarize) -> int {
        if (n <= 1)
            return 0;
        return (summarize && n - n / 2 == 1) + self(self, n / 2, true) + self(self, n - n / 2, summarize);
    };
    const auto visits = [](auto self, int n, bool zero) -> int {
        if (n <= 1)
            return 0;
        return (n / 2 == 1 && !zero) + self(self, n / 2, zero) + self(self, n - n / 2, false);
    };
    int count = 0;
    for (int i = 0; i < chunks; i += 8) {
        const int n = std::min(8, chunks - i);
        const bool more = i + n < chunks;
        count += merges(merges, n, more) + visits(visits, n, i == 0) + (more && n == 1 && i != 0);
    }
    return count;
}

void compare_fused(const Source& source, Mode fused_mode, const Run& unfused, const Run& fused) {
    const auto& a = unfused.parties[0];
    const auto& b = fused.parties[0];
    const int chunks = (source.length + B - 1) / B;
    const int boundaries = serial_schedule(fused_mode) ? std::max(0, chunks - 2) : thin_boundaries(chunks);
    const W elements = static_cast<W>(boundaries) * D * D * source.heads;
    // Day 1b linked bilinear output (128 bits) plus ARS bits at f=16
    // (228 bits for 2-phase trunc+extend, 130 bits for 1-phase gap ARS).
    // Every thin output has D*D elements, so the bit batches are byte-aligned.
    const W bits_per_output = use_gap_ars ? W{2 * (64 + 1 + 64)} : W{2 * (64 + 1 + (64 - F) + 1 + 64)};
    const W actual = a.tx_bytes + a.rx_bytes - b.tx_bytes - b.rx_bytes;
    check(a.thin_elements == elements && b.thin_elements == elements &&
              a.ars_calls == b.ars_calls + elements &&
              a.raw_open_elements == b.raw_open_elements + elements && a.beaver_muls == b.beaver_muls &&
              a.rounds == b.rounds && actual == elements * bits_per_output / 8,
          "unexpected fusion wire/ARS delta");
    W max_diff = 0;
    for (std::size_t i = 0; i < fused.output.size(); ++i)
        max_diff = std::max(max_diff, distance(fused.output[i], unfused.output[i]));
    std::cout << "{\"kind\":\"fusion\",\"transport\":\""
              << (fused.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"T\":" << source.length
              << ",\"heads\":" << source.heads
              << ",\"mode\":\"" << name(fused_mode) << "\",\"thin_boundaries_per_head\":" << boundaries
              << ",\"saved_wire_bytes\":" << actual
              << ",\"expected_wire_bytes\":" << elements * bits_per_output / 8
              << ",\"saved_ars_calls\":" << elements
              << ",\"rounds_saved\":0,\"max_abs_output_diff_ring\":" << max_diff
              << ",\"max_abs_output_diff\":" << static_cast<double>(max_diff) / One << "}" << std::endl;
}

Run verify_one(const Source& source, Mode mode, int threads, bool tcp = true) {
    // Keep the caller free of OpenMP teams before forking subsequent runs.
    std::array<int, 2> ipc{};
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, ipc.data()) == 0, "verification socketpair failed");
    const auto pid = fork();
    if (pid < 0) {
        close(ipc[0]);
        close(ipc[1]);
        throw std::runtime_error("fork for verification failed");
    }
    if (pid == 0) {
        close(ipc[0]);
        try {
            const auto run = execute(source, mode, true, threads, tcp);
            send_object(ipc[1], run.parties);
            send_object(ipc[1], run.streaming_wall_s);
            send_object(ipc[1], run.dealer_generation_s);
            send_object(ipc[1], run.dealer_rss_kb);
            send_object(ipc[1], run.dealer_scratch_bytes);
            send_object(ipc[1], run.boundary_errors);
            send_object(ipc[1], run.max_abs_diff_fp64);
            send_object(ipc[1], run.mismatches);
            send_object(ipc[1], run.fixture_mismatches);
            send_bytes(ipc[1], run.output.data(), run.output.size() * sizeof(W));
            close(ipc[1]);
            _exit(0);
        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            _exit(1);
        }
    }
    close(ipc[1]);
    Run run;
    run.tcp = tcp;
    run.output.resize(e2e_mode(mode) ? static_cast<std::size_t>(E2E_VOCAB)
                                     : static_cast<std::size_t>(source.heads) * source.length * D);
    try {
        recv_object(ipc[0], run.parties);
        recv_object(ipc[0], run.streaming_wall_s);
        recv_object(ipc[0], run.dealer_generation_s);
        recv_object(ipc[0], run.dealer_rss_kb);
        recv_object(ipc[0], run.dealer_scratch_bytes);
        recv_object(ipc[0], run.boundary_errors);
        recv_object(ipc[0], run.max_abs_diff_fp64);
        recv_object(ipc[0], run.mismatches);
        recv_object(ipc[0], run.fixture_mismatches);
        recv_bytes(ipc[0], run.output.data(), run.output.size() * sizeof(W));
    } catch (...) {
        close(ipc[0]);
        wait_for(pid);
        throw;
    }
    close(ipc[0]);
    check(wait_for(pid) == 0, "verification driver failed");
    print_run(source, mode, run, "verify", 0, threads);
    check(run.mismatches == 0 && run.fixture_mismatches == 0, "ring-element verification failed");
    return run;
}

void selftest(int threads, bool tcp) {
    check(thin_boundaries(64) == 62, "8K Day 1b thin boundary count");
    check(nearest(One / 2) == 1 && nearest(W{0} - One / 2) == 0 && nearest(W{0} - One / 2 - 1) == ~W{0} &&
              nearest((W{1} << 63) - One / 2) == W{0} - (W{1} << 47),
          "nearest-ring edges");
    for (int h : {1, 4}) {
        for (int t : {64, 192, 256, 385, 512}) {
            const Source src{t, h, -1, {}};
            const auto serial = verify_one(src, Mode::serial, threads, tcp);
            const auto fused_serial = verify_one(src, Mode::fused_serial, threads, tcp);
            compare_fused(src, Mode::fused_serial, serial, fused_serial);
            auto u = verify_one(src, Mode::hybrid, threads, tcp);
            auto f = verify_one(src, Mode::fused, threads, tcp);
            compare_fused(src, Mode::fused, u, f);
            verify_one(src, Mode::softmax, threads, tcp);
        }
    }
    std::cout << "{\"kind\":\"selftest\",\"transport\":\"" << (tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair")
              << "\",\"passed\":true}" << std::endl;
}

Mode parse_mode(const std::string& text) {
    for (const auto mode : {Mode::serial, Mode::fused_serial, Mode::hybrid, Mode::fused, Mode::softmax,
                            Mode::e2e_hybrid, Mode::e2e_hybrid_h3, Mode::e2e_all_attn})
        if (text == name(mode))
            return mode;
    throw std::runtime_error("unknown --mode");
}
int integer(const std::string& s) {
    std::size_t n = 0;
    const int value = std::stoi(s, &n);
    check(n == s.size() && value > 0, "expected a positive integer");
    return value;
}

double decimal(const std::string& arg) {
    std::size_t n = 0;
    double v = std::stod(arg, &n);
    check(n == arg.size() && std::isfinite(v) && v >= 0, "invalid pacing parameter");
    return v;
}

int entry(int argc, char** argv) {
    bool bench = false, test = false, unix_test = false, synthetic = false, unix_synthetic = false;
    std::string path;
    Source source{512, 1, -1, {}};
    int reps = 3, threads = 1;
    Mode mode = Mode::fused;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, "missing command-line value");
            return std::string(argv[++i]);
        };
        if (arg == "--selftest")
            test = true;
        else if (arg == "--selftest-unix")
            unix_test = true;
        else if (arg == "--scratch-dir")
            scratch_dir = value();
        else if (arg == "--rtt-ms")
            pacing.rtt_ms = decimal(value());
        else if (arg == "--bw-mbps")
            pacing.bw_mbps = decimal(value());
        else if (arg == "--bench")
            bench = true;
        else if (arg == "--verify-synthetic-unix")
            unix_synthetic = true;
        else if (arg == "--verify-synthetic")
            synthetic = true;
        else if (arg == "--verify-fixture")
            path = value();
        else if (arg == "--T")
            source.length = integer(value());
        else if (arg == "--heads")
            source.heads = integer(value());
        else if (arg == "--reps")
            reps = integer(value());
        else if (arg == "--threads")
            threads = integer(value());
        else if (arg == "--mode")
            mode = parse_mode(value());
        else if (arg == "--gpu")
            use_gpu = true;
        else if (arg == "--gpu-dcf")
            use_gpu_dcf = true;
        else if (arg == "--gpu-dealer")
            use_gpu_dealer = true;
        else if (arg == "--gap-ars")
            use_gap_ars = true;
        else if (arg == "--no-shm")
            use_shm = false;
        else if (arg == "--pin-shm")
            pin_shm = true;
        else if (arg == "--pin-cpus")
            pin_cpus = true;
        else if (arg == "--dealer-threads")
            dealer_threads = integer(value());
        else if (arg == "--layers")
            e2e_layers = integer(value());
        else if (arg == "--cache-gib")
            cache_limit_bytes = static_cast<std::size_t>(integer(value())) << 30;
        else if (arg == "--gpu-device")
            gpu_device = std::stoi(value());
        else
            throw std::runtime_error("unknown command-line argument " + arg);
    }
#ifndef USE_CUDA
    check(!use_gpu && !use_gpu_dealer, "--gpu/--gpu-dealer requested but binary was compiled without -DUSE_CUDA");
#endif
    check(test + unix_test + bench + synthetic + unix_synthetic + !path.empty() == 1,
          "use --selftest, --selftest-unix, --verify-synthetic, --verify-fixture FILE, or --bench");
    check(source.length <= 8192 && source.heads <= 16, "T or head count exceeds supported shape");
    if (synthetic || unix_synthetic) {
        verify_one(source, mode, threads, synthetic);
    } else if (test || unix_test) {
        selftest(threads, test);
    } else if (!path.empty()) {
        source = fixture(path);
        const bool tcp = true;
        const auto serial = verify_one(source, Mode::serial, threads, tcp);
        const auto fused_serial = verify_one(source, Mode::fused_serial, threads, tcp);
        compare_fused(source, Mode::fused_serial, serial, fused_serial);
        const auto unfused = verify_one(source, Mode::hybrid, threads, tcp);
        const auto fused = verify_one(source, Mode::fused, threads, tcp);
        compare_fused(source, Mode::fused, unfused, fused);
    } else {
        for (int rep = 1; rep <= reps; ++rep) {
            // A dedicated dealer/driver per repetition resets its RSS high-water mark.
            const auto pid = fork();
            check(pid >= 0, "fork for repetition failed");
            if (pid == 0) {
                try {
                    const auto result = execute(source, mode, false, threads);
                    print_run(source, mode, result, "bench", rep, threads);
                    _exit(0);
                } catch (const std::exception& error) {
                    std::cerr << error.what() << std::endl;
                    _exit(1);
                }
            }
            check(wait_for(pid) == 0, "benchmark repetition failed");
        }
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::cout << std::setprecision(17);
    try {
        return entry(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "day6_e2e_2pc: " << error.what() << std::endl;
        return 1;
    }
}
