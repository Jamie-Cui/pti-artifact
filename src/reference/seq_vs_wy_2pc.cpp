// Day 2 dealer-assisted, semi-honest loopback benchmark.
// Party sockets carry packed protocol payloads only. A separate parent streams
// one-use mask correlations over UNIX sockets and sees no online openings.
// Build: clang++ -O3 -std=c++17 -Wall -Wextra day2_gdn_2pc.cpp -o /tmp/day2_gdn_2pc
#include <algorithm>
#include <array>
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
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AES__
#include <wmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_AES)
#include <arm_neon.h>
#endif

namespace {
using W = std::uint64_t;
using Words = std::vector<W>;
using Bytes = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr int F = 16, B = 128, D = 128;
constexpr W One = W{1} << F;
constexpr std::size_t KeyTile = 2048;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
constexpr W low(int width) { return width == 64 ? ~W{0} : (W{1} << width) - 1; }
W sign_extend(W x, int width) {
    const W sign = W{1} << (width - 1);
    return (x ^ sign) - sign;
}
W nearest(W x) { return sign_extend((x + One / 2) >> F, 64 - F); }
W distance(W a, W b) {
    if ((a >> 63) != (b >> 63)) return (a >> 63) ? b - a : a - b;
    return a >= b ? a - b : b - a;
}
int bit_width(std::size_t n) {
    int width = 0;
    while (n) { ++width; n >>= 1; }
    return width;
}
template<class Fn> void parallel_for(std::size_t n, std::size_t grain, Fn fn) {
#ifndef _OPENMP
    (void)grain;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= grain)
#endif
    for (std::size_t i = 0; i < n; ++i) fn(i);
}

void io(int fd, void* data, std::size_t n, bool writing) {
    auto* p = static_cast<std::uint8_t*>(data);
    while (n) {
        const auto done = writing ? ::send(fd, p, n, 0) : ::recv(fd, p, n, 0);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) throw std::runtime_error(writing ? "socket send failed" : "socket closed during receive");
        p += done;
        n -= static_cast<std::size_t>(done);
    }
}
void send_bytes(int fd, const void* data, std::size_t n) {
    io(fd, const_cast<void*>(data), n, true);
}
void recv_bytes(int fd, void* data, std::size_t n) { io(fd, data, n, false); }
template<class T> void send_object(int fd, const T& x) { send_bytes(fd, &x, sizeof(x)); }
template<class T> void recv_object(int fd, T& x) { recv_bytes(fd, &x, sizeof(x)); }

W get64(const std::uint8_t* data) {
    W x;
    std::memcpy(&x, data, sizeof(x));
    return x;
}
void put64(std::uint8_t* data, W x) { std::memcpy(data, &x, sizeof(x)); }

Bytes pack(const Words& values, int width) {
    Bytes result((values.size() * width + 7) / 8);
    if (width == 64) {
        std::memcpy(result.data(), values.data(), result.size());
        return result;
    }
    std::size_t bit = 0;
    for (W x : values) {
        x &= low(width);
        for (int left = width; left > 0;) {
            const int offset = static_cast<int>(bit % 8);
            const int take = std::min(8 - offset, left);
            result[bit / 8] |= static_cast<std::uint8_t>((x & low(take)) << offset);
            x >>= take;
            left -= take;
            bit += take;
        }
    }
    return result;
}
void accumulate(Words& result, const Bytes& from, int width) {
    if (width == 64) {
        for (std::size_t i = 0; i < result.size(); ++i) result[i] += get64(from.data() + 8 * i);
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
std::uint32_t rotl(std::uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
void quarter(std::array<std::uint32_t, 16>& x, int a, int b, int c, int d) {
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 16);
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 12);
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 8);
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 7);
}
std::array<std::uint32_t, 16> chacha(const Key& key, W counter) {
    std::array<std::uint32_t, 16> x = {
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        static_cast<std::uint32_t>(counter), static_cast<std::uint32_t>(counter >> 32), 0, 0};
    const auto input = x;
    for (int i = 0; i < 10; ++i) {
        quarter(x, 0, 4, 8, 12); quarter(x, 1, 5, 9, 13);
        quarter(x, 2, 6, 10, 14); quarter(x, 3, 7, 11, 15);
        quarter(x, 0, 5, 10, 15); quarter(x, 1, 6, 11, 12);
        quarter(x, 2, 7, 8, 13); quarter(x, 3, 4, 9, 14);
    }
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += input[i];
    return x;
}

struct Prg {
    explicit Prg(const Key& key = {}) : key(key) {}
    static Key entropy() {
        std::random_device random;
        Key key{};
        for (auto& word : key) word = random();
        return key;
    }
    W next() {
        if (offset == buffer.size()) { buffer = chacha(key, counter++); offset = 0; }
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

struct Seed { W a, b; };
Seed operator^(Seed x, Seed y) { return {x.a ^ y.a, x.b ^ y.b}; }
Seed read_seed(const std::uint8_t* p) { return {get64(p), get64(p + 8)}; }
void write_seed(std::uint8_t* p, Seed s) { put64(p, s.a); put64(p + 8, s.b); }

#if defined(__AES__) || (defined(__aarch64__) && defined(__ARM_FEATURE_AES))
// Expanded all-zero AES-128 key. The fixed-key PRG uses Davies–Meyer
// feedforward. Domain separation is in the low bits cleared in tree seeds.
alignas(16) constexpr std::uint8_t AesKeys[11][16] = {
    {0},
    {0x62,0x63,0x63,0x63,0x62,0x63,0x63,0x63,0x62,0x63,0x63,0x63,0x62,0x63,0x63,0x63},
    {0x9b,0x98,0x98,0xc9,0xf9,0xfb,0xfb,0xaa,0x9b,0x98,0x98,0xc9,0xf9,0xfb,0xfb,0xaa},
    {0x90,0x97,0x34,0x50,0x69,0x6c,0xcf,0xfa,0xf2,0xf4,0x57,0x33,0x0b,0x0f,0xac,0x99},
    {0xee,0x06,0xda,0x7b,0x87,0x6a,0x15,0x81,0x75,0x9e,0x42,0xb2,0x7e,0x91,0xee,0x2b},
    {0x7f,0x2e,0x2b,0x88,0xf8,0x44,0x3e,0x09,0x8d,0xda,0x7c,0xbb,0xf3,0x4b,0x92,0x90},
    {0xec,0x61,0x4b,0x85,0x14,0x25,0x75,0x8c,0x99,0xff,0x09,0x37,0x6a,0xb4,0x9b,0xa7},
    {0x21,0x75,0x17,0x87,0x35,0x50,0x62,0x0b,0xac,0xaf,0x6b,0x3c,0xc6,0x1b,0xf0,0x9b},
    {0x0e,0xf9,0x03,0x33,0x3b,0xa9,0x61,0x38,0x97,0x06,0x0a,0x04,0x51,0x1d,0xfa,0x9f},
    {0xb1,0xd4,0xd8,0xe2,0x8a,0x7d,0xb9,0xda,0x1d,0x7b,0xb3,0xde,0x4c,0x66,0x49,0x41},
    {0xb4,0xef,0x5b,0xcb,0x3e,0x92,0xe2,0x11,0x23,0xe9,0x51,0xcf,0x6f,0x8f,0x18,0x8e}};
#endif

Seed expand(Seed seed, unsigned domain) {
    seed.a |= domain;
#if defined(__AES__)
    __m128i input;
    std::memcpy(&input, &seed, sizeof(input));
    auto x = input;
    for (int i = 1; i < 10; ++i)
        x = _mm_aesenc_si128(x, _mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[i])));
    x = _mm_xor_si128(input, _mm_aesenclast_si128(
        x, _mm_load_si128(reinterpret_cast<const __m128i*>(AesKeys[10]))));
    std::memcpy(&seed, &x, sizeof(seed));
    return seed;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_AES)
    const auto input = vld1q_u8(reinterpret_cast<const std::uint8_t*>(&seed));
    auto x = input;
    for (int i = 0; i < 9; ++i) x = vaesmcq_u8(vaeseq_u8(x, vld1q_u8(AesKeys[i])));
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

struct Node { Seed seed; unsigned control; };
struct Edge { Node node; unsigned value; };

Edge branch(Node parent, unsigned bit, Seed correction) {
    Seed raw = expand(parent.seed, bit);
    const unsigned ctl = (raw.a & 1) ^ (parent.control & (correction.a >> bit));
    const unsigned value = ((raw.a >> 1) & 1) ^ (parent.control & (correction.a >> (bit + 2)));
    raw.a &= ~W{15};
    correction.a &= ~W{15};
    if (parent.control) raw = raw ^ correction;
    return {{raw, ctl & 1}, value & 1};
}

std::size_t tree_bytes(int width) { return 16 * (static_cast<std::size_t>(width) + 1); }

// Generate a common correction tree. In DCF mode each edge carries an XOR
// contribution, set to one on the branch leaving the threshold toward zero.
std::array<Node, 2> generate_tree(std::uint8_t* a, std::uint8_t* b, Prg& rng,
                                  W target, int width, bool compare) {
    std::array<Node, 2> nodes{{{{rng.next() & ~W{15}, rng.next()}, 0},
                               {{rng.next() & ~W{15}, rng.next()}, 1}}};
    write_seed(a, nodes[0].seed);
    write_seed(b, nodes[1].seed);
    for (int level = 0; level < width; ++level) {
        const unsigned keep = static_cast<unsigned>(target >> (width - level - 1)) & 1;
        const unsigned lose = 1 ^ keep;
        const Seed lost0 = expand(nodes[0].seed, lose);
        const Seed lost1 = expand(nodes[1].seed, lose);
        const Seed kept0 = expand(nodes[0].seed, keep);
        const Seed kept1 = expand(nodes[1].seed, keep);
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
            if (parent.control) child = child ^ Seed{cw.a & ~W{15}, cw.b};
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

void generate_point(std::uint8_t* a, std::uint8_t* b, Prg& rng, W target, int width) {
    const auto nodes = generate_tree(a, b, rng, target, width, false);
    const W cw = 1 - expand(nodes[0].seed, 2).b + expand(nodes[1].seed, 2).b;
    const W signed_cw = nodes[1].control ? W{0} - cw : cw;
    put64(a + tree_bytes(width), signed_cw);
    put64(b + tree_bytes(width), signed_cw);
}
W lut_sum(Node node, const std::uint8_t* path, int levels, W index,
          W opened, W mask, W cw, const Words& table) {
    if (levels == 0) {
        const W share = expand(node.seed, 2).b + node.control * cw;
        return share * table[(opened - index) & mask];
    }
    const Seed corr = read_seed(path);
    return lut_sum(branch(node, 0, corr).node, path + 16, levels - 1,
                   index * 2, opened, mask, cw, table)
         + lut_sum(branch(node, 1, corr).node, path + 16, levels - 1,
                   index * 2 + 1, opened, mask, cw, table);
}

enum class Role { dealer, p0, p1, reference };

struct Matrix {
    int rows = 0, cols = 0;
    Words z, mask;
    Matrix() = default;
    Matrix(int r, int c, bool party) : rows(r), cols(c), z(static_cast<std::size_t>(r) * c),
        mask(party ? z.size() : 0) {}
    std::size_t size() const { return z.size(); }
};

void copy_cell(Matrix& dst, std::size_t i, const Matrix& src, std::size_t j) {
    dst.z[i] = src.z[j];
    if (!dst.mask.empty()) dst.mask[i] = src.mask[j];
}
Matrix slice(const Matrix& x, int row, int rows, int col, int cols) {
    Matrix y(rows, cols, !x.mask.empty());
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            copy_cell(y, static_cast<std::size_t>(i) * cols + j,
                      x, static_cast<std::size_t>(row + i) * x.cols + col + j);
    return y;
}
void insert(Matrix& dst, int row, int col, const Matrix& src) {
    for (int i = 0; i < src.rows; ++i)
        for (int j = 0; j < src.cols; ++j)
            copy_cell(dst, static_cast<std::size_t>(row + i) * dst.cols + col + j,
                      src, static_cast<std::size_t>(i) * src.cols + j);
}
Matrix transpose(const Matrix& x) {
    Matrix y(x.cols, x.rows, !x.mask.empty());
    for (int i = 0; i < x.rows; ++i)
        for (int j = 0; j < x.cols; ++j)
            copy_cell(y, static_cast<std::size_t>(j) * x.rows + i,
                      x, static_cast<std::size_t>(i) * x.cols + j);
    return y;
}

struct Stats {
    W tx_bytes = 0, rx_bytes = 0, rounds = 0, ars_calls = 0, ars_batches = 0;
    W beaver_muls = 0, raw_open_elements = 0, thin_elements = 0, dealer_bytes = 0;
    W peak_rss_kb = 0;
    double online_s = 0, prep_s = 0, total_s = 0;
};

struct Bilinear {
    const Matrix& a;
    const Matrix& b;
    bool dot;
    int causal_start = -1;
    int rows() const { return dot ? a.rows : std::max(a.rows, b.rows); }
    int cols() const { return std::max(dot ? 0 : a.cols, b.cols); }
    std::size_t size() const {
        if (causal_start < 0) return static_cast<std::size_t>(rows()) * cols();
        return static_cast<std::size_t>(rows()) * (causal_start + 1) + rows() * (rows() - 1) / 2;
    }
};

std::size_t broadcast_index(const Matrix& x, int i, int j) {
    return static_cast<std::size_t>(x.rows == 1 ? 0 : i) * x.cols + (x.cols == 1 ? 0 : j);
}

// Each signed term is accumulated mod 2^64. Loop over contiguous columns to
// let the compiler vectorize and reuse the left operand across a cache line.
void product(Words& out, std::size_t offset, const Bilinear& gate,
             const Words& a, const Words& b, W sign) {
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
    parallel_for(rows, lhs.cols * cols >= 4096 ? 32 : 1024, [&](std::size_t i) {
        const bool causal = gate.causal_start >= 0;
        const auto start = causal ? i * (gate.causal_start + 1) + i * (i - 1) / 2 : i * cols;
        const int valid = causal ? gate.causal_start + static_cast<int>(i) + 1 : cols;
        auto* dst = out.data() + offset + start;
        for (int j = 0; j < lhs.cols; ++j) {
            const W x = a[i * lhs.cols + j] * sign;
            const auto* src = b.data() + static_cast<std::size_t>(j) * cols;
            for (int k = 0; k < valid; ++k) dst[k] += x * src[k];
        }
    });
}

struct Context {
    Role role;
    int peer;
    std::array<int, 2> dealer_fds;
    Prg rng;
    Stats stats{};

    bool party() const { return role == Role::p0 || role == Role::p1; }
    bool dealer() const { return role == Role::dealer; }
    bool reference() const { return role == Role::reference; }
    bool first() const { return role == Role::p0; }
    int id() const { return first() ? 0 : 1; }
    Matrix make(int r, int c) const { return Matrix(r, c, party()); }
    Matrix constant(int r, int c, W value) const {
        Matrix x = make(r, c);
        if (!dealer()) std::fill(x.z.begin(), x.z.end(), value);
        return x;
    }
    void public_add(Matrix& x, W value) const {
        if (!dealer()) for (W& z : x.z) z += value;
    }

    // Dealer generation is deterministic from one fresh private PRG key per
    // run. Parties receive only their own serialized record. The tile never
    // survives into the next request. Derived/local masks stay in each wire.
    template<class Make, class Take>
    void records(std::size_t count, std::size_t stride, Make fill, Take take) {
        for (std::size_t begin = 0; begin < count; begin += KeyTile) {
            const auto n = std::min(KeyTile, count - begin);
            if (dealer()) {
                const auto start = Clock::now();
                Bytes a(n * stride), b(n * stride);
                constexpr std::size_t grain = 64;
                std::vector<Key> keys((n + grain - 1) / grain);
                for (auto& key : keys) key = rng.subkey();
                parallel_for(keys.size(), 16, [&](std::size_t tile) {
                    Prg local(keys[tile]);
                    const auto end = std::min(n, (tile + 1) * grain);
                    for (std::size_t i = tile * grain; i < end; ++i)
                        fill(begin + i, a.data() + i * stride, b.data() + i * stride, local);
                });
                stats.prep_s += since(start);
                send_bytes(dealer_fds[0], a.data(), a.size());
                send_bytes(dealer_fds[1], b.data(), b.size());
                stats.dealer_bytes += a.size() + b.size();
            } else if (party()) {
                const auto start = Clock::now();
                Bytes keys(n * stride);
                recv_bytes(dealer_fds[0], keys.data(), keys.size());
                stats.prep_s += since(start);
                stats.dealer_bytes += keys.size();
                parallel_for(n, 512, [&](std::size_t i) { take(begin + i, keys.data() + i * stride); });
            }
        }
    }

    // Each call is one full bidirectional exchange. No TCP length headers
    // are needed because shapes and bit widths are public.
    void open(Words& x, int width) {
        if (!party() || x.empty()) return;
        const Bytes outgoing = pack(x, width);
        Bytes incoming(outgoing.size());
        if (first()) {
            send_bytes(peer, outgoing.data(), outgoing.size());
            recv_bytes(peer, incoming.data(), incoming.size());
        } else {
            recv_bytes(peer, incoming.data(), incoming.size());
            send_bytes(peer, outgoing.data(), outgoing.size());
        }
        stats.tx_bytes += outgoing.size();
        stats.rx_bytes += incoming.size();
        ++stats.rounds;
        accumulate(x, incoming, width);
    }

    std::vector<Matrix> raw(const std::vector<Bilinear>& gates, bool fuse = false) {
        std::vector<Matrix> out;
        std::vector<std::size_t> offsets;
        std::size_t n = 0;
        for (const auto& gate : gates) {
            check(!gate.dot || gate.a.cols == gate.b.rows, "incompatible matrix product");
            offsets.push_back(fuse ? 0 : n);
            if (fuse && !out.empty()) {
                check(out.front().rows == gate.rows() && out.front().cols == gate.cols(), "incompatible fusion");
            } else {
                out.push_back(gate.causal_start < 0 ? make(gate.rows(), gate.cols())
                              : make(1, static_cast<int>(gate.size())));
                n += out.back().size();
            }
            if (party()) stats.beaver_muls += gate.size();
        }
        Words x(n), masks(party() ? n : 0);
        const auto mat_start = Clock::now();
        for (std::size_t i = 0; i < gates.size(); ++i) {
            const auto& gate = gates[i];
            const auto off = offsets[i];
            if (reference() || dealer() || first()) product(x, off, gate, gate.a.z, gate.b.z, 1);
            if (party()) {
                product(x, off, gate, gate.a.mask, gate.b.z, W{0} - 1);
                product(x, off, gate, gate.a.z, gate.b.mask, W{0} - 1);
            }
        }
        if (dealer()) stats.prep_s += since(mat_start);
        if (!reference()) {
            records(n, 16, [&](std::size_t i, auto* a, auto* b, Prg& random) {
                const W mask = random.next(), share = random.next(), pad = random.next();
                put64(a, pad); put64(b, x[i] + mask - pad);
                put64(a + 8, share); put64(b + 8, mask - share);
                x[i] = mask;
            }, [&](std::size_t i, const auto* key) {
                x[i] += get64(key);
                masks[i] = get64(key + 8);
            });
            open(x, 64);
            if (party()) stats.raw_open_elements += n;
        }
        std::size_t offset = 0;
        for (auto& m : out) {
            std::copy_n(x.begin() + offset, m.size(), m.z.begin());
            if (party()) std::copy_n(masks.begin() + offset, m.size(), m.mask.begin());
            offset += m.size();
        }
        return out;
    }

    Matrix add(Matrix a, const Matrix& b, bool subtract = false) const {
        check(a.rows == b.rows && a.cols == b.cols, "incompatible sum");
        const W sign = subtract ? W{0} - 1 : 1;
        for (std::size_t i = 0; i < a.size(); ++i) a.z[i] += sign * b.z[i];
        if (party()) for (std::size_t i = 0; i < a.size(); ++i) a.mask[i] += sign * b.mask[i];
        return a;
    }
    Matrix neg(Matrix x) const { return add(make(x.rows, x.cols), x, true); }

    // Dealer record: FSS share of [z_low < r_low], an additive share of
    // the random bit hiding that borrow, and output-mask minus r_high.
    Matrix truncate(Matrix x, int n, int f) {
        if (reference()) {
            for (auto& word : x.z) word = (word & low(n)) >> f;
            return x;
        }
        const int width = n - f;
        const auto key_size = tree_bytes(f);
        Matrix out = make(x.rows, x.cols);
        Words carry(x.size()), pad(x.size()), offset(x.size());
        records(x.size(), key_size + 24, [&](std::size_t i, auto* a, auto* b, Prg& random) {
            const W r = x.z[i] & low(n), c = random.next() & 1, share = random.next();
            const W mask = random.next() & low(width), adjust = random.next();
            out.z[i] = mask;
            generate_tree(a, b, random, r & low(f), f, true);
            put64(a + key_size, share); put64(b + key_size, c - share);
            put64(a + key_size + 8, adjust);
            put64(b + key_size + 8, mask - (r >> f) - adjust);
            const W ms = random.next();
            put64(a + key_size + 16, ms);
            put64(b + key_size + 16, mask - ms);
        }, [&](std::size_t i, const auto* key) {
            pad[i] = get64(key + key_size);
            offset[i] = get64(key + key_size + 8);
            carry[i] = compare_share(key, id(), x.z[i], f) ^ (pad[i] & 1);
            out.mask[i] = get64(key + key_size + 16) & low(width);
        });
        if (party()) {
            open(carry, 1);
            for (std::size_t i = 0; i < x.size(); ++i) {
                const W c = carry[i];
                const W borrow = (first() ? c : 0) + (1 - 2 * c) * pad[i];
                out.z[i] = offset[i] - borrow + (first() ? ((x.z[i] & low(n)) >> f) : 0);
            }
            open(out.z, width);
        }
        return out;
    }

    Matrix extend(Matrix x, int width) {
        if (reference()) {
            for (auto& word : x.z) word = sign_extend(word, width);
            return x;
        }
        const W half = W{1} << (width - 1);
        public_add(x, half);
        const auto key_size = tree_bytes(width);
        Matrix out = make(x.rows, x.cols);
        Words wrap(x.size()), pad(x.size()), offset(x.size());
        records(x.size(), key_size + 24, [&](std::size_t i, auto* a, auto* b, Prg& random) {
            const W r = x.z[i] & low(width), c = random.next() & 1, share = random.next();
            const W mask = random.next(), adjust = random.next(), ms = random.next();
            out.z[i] = mask;
            generate_tree(a, b, random, r, width, true);
            put64(a + key_size, share); put64(b + key_size, c - share);
            put64(a + key_size + 8, adjust); put64(b + key_size + 8, mask - r - half - adjust);
            put64(a + key_size + 16, ms); put64(b + key_size + 16, mask - ms);
        }, [&](std::size_t i, const auto* key) {
            pad[i] = get64(key + key_size);
            offset[i] = get64(key + key_size + 8);
            out.mask[i] = get64(key + key_size + 16);
            wrap[i] = compare_share(key, id(), x.z[i], width) ^ (pad[i] & 1);
        });
        if (party()) {
            open(wrap, 1);
            for (std::size_t i = 0; i < x.size(); ++i) {
                const W w = wrap[i];
                const W flag = (first() ? w : 0) + (1 - 2 * w) * pad[i];
                out.z[i] = offset[i] + (flag << width) + (first() ? (x.z[i] & low(width)) : 0);
            }
            open(out.z, 64);
        }
        return out;
    }

    Matrix ars(Matrix x) {
        if (party()) { stats.ars_calls += x.size(); ++stats.ars_batches; }
        if (reference()) {
            for (W& word : x.z) word = nearest(word);
            return x;
        }
        public_add(x, One / 2);
        return extend(truncate(std::move(x), 64, F), 64 - F);
    }

    std::vector<Matrix> scaled(const std::vector<Bilinear>& gates, bool fuse = false) {
        auto parts = raw(gates, fuse);
        int length = 0;
        for (const auto& x : parts) length += static_cast<int>(x.size());
        Matrix joined = make(1, length);
        std::size_t offset = 0;
        for (const auto& x : parts) {
            for (std::size_t i = 0; i < x.size(); ++i) copy_cell(joined, offset + i, x, i);
            offset += x.size();
        }
        joined = ars(std::move(joined));
        offset = 0;
        for (auto& x : parts) {
            for (std::size_t i = 0; i < x.size(); ++i) copy_cell(x, i, joined, offset + i);
            offset += x.size();
        }
        return parts;
    }
    Matrix mat(const Matrix& a, const Matrix& b) { return std::move(scaled({{a, b, true}}).front()); }
    Matrix mul(const Matrix& a, const Matrix& b) { return std::move(scaled({{a, b, false}}).front()); }
};

Matrix sign_bit(Context& ctx, const Matrix& x) {
    Matrix out = ctx.make(x.rows, x.cols);
    if (ctx.reference()) {
        for (std::size_t i = 0; i < x.size(); ++i) out.z[i] = x.z[i] >> 63;
        return out;
    }
    const auto size = tree_bytes(63);
    ctx.records(x.size(), size + 1, [&](std::size_t i, auto* a, auto* b, Prg& rng) {
        out.z[i] = rng.next() & 1;
        generate_tree(a, b, rng, x.z[i] & low(63), 63, true);
        a[size] = rng.next() & 1;
        b[size] = a[size] ^ out.z[i] ^ (x.z[i] >> 63);
    }, [&](std::size_t i, const auto* key) {
        out.z[i] = compare_share(key, ctx.id(), x.z[i], 63) ^ key[size]
                 ^ (ctx.first() ? x.z[i] >> 63 : 0);
    });
    ctx.open(out.z, 1);
    return out;
}

Matrix select(Context& ctx, const Matrix& bit, const Matrix& x, int width) {
    Matrix out = ctx.make(x.rows, x.cols);
    if (ctx.reference()) {
        for (std::size_t i = 0; i < x.size(); ++i) out.z[i] = bit.z[i] * x.z[i] & low(width);
        return out;
    }
    ctx.records(x.size(), 24, [&](std::size_t i, auto* a, auto* b, Prg& rng) {
        const W r = rng.next() & low(width), ms = rng.next(), bs = rng.next(), ps = rng.next();
        out.z[i] = r;
        put64(a, bs); put64(b, bit.z[i] - bs);
        put64(a + 8, ps); put64(b + 8, bit.z[i] * x.z[i] - ps);
        put64(a + 16, ms); put64(b + 16, r - ms);
    }, [&](std::size_t i, const auto* key) {
        const W z = bit.z[i], factor = 1 - 2 * z, mask = get64(key + 16);
        out.mask[i] = mask & low(width);
        out.z[i] = mask + factor * (get64(key) * x.z[i] - get64(key + 8))
                 - z * x.mask[i] + (ctx.first() ? z * x.z[i] : 0);
    });
    ctx.open(out.z, width);
    return out;
}

Matrix gap_ars(Context& ctx, Matrix x) {
    if (ctx.party()) { ctx.stats.ars_calls += x.size(); ++ctx.stats.ars_batches; }
    if (ctx.reference()) {
        for (auto& word : x.z) {
            const W shifted = word + One / 2 + (W{1} << 62);
            check(shifted < (W{1} << 63), "GapARS reference domain exceeded");
            word = (shifted >> F) - (W{1} << (62 - F));
        }
        return x;
    }
    ctx.public_add(x, One / 2 + (W{1} << 62));
    const auto size = tree_bytes(F);
    Matrix out = ctx.make(x.rows, x.cols);
    Words c(x.size()), pad(x.size()), offset(x.size()), top(x.size());
    ctx.records(x.size(), size + 32, [&](std::size_t i, auto* a, auto* b, Prg& rng) {
        const W r = x.z[i], bit = rng.next() & 1;
        const W mask = rng.next(), ps = rng.next(), os = rng.next(), ts = rng.next(), ms = rng.next();
        out.z[i] = mask;
        generate_tree(a, b, rng, r & low(F), F, true);
        put64(a + size, ps); put64(b + size, bit - ps);
        put64(a + size + 8, os); put64(b + size + 8, mask - (r >> F) - os);
        put64(a + size + 16, ts); put64(b + size + 16, ((r >> 63) << (64 - F)) - ts);
        put64(a + size + 24, ms); put64(b + size + 24, mask - ms);
    }, [&](std::size_t i, const auto* key) {
        pad[i] = get64(key + size);
        offset[i] = get64(key + size + 8);
        top[i] = get64(key + size + 16);
        out.mask[i] = get64(key + size + 24);
        c[i] = compare_share(key, ctx.id(), x.z[i], F) ^ (pad[i] & 1);
    });
    if (ctx.party()) {
        ctx.open(c, 1);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const W borrow = (ctx.first() ? c[i] : 0) + (1 - 2 * c[i]) * pad[i];
            out.z[i] = offset[i] - borrow + (1 ^ (x.z[i] >> 63)) * top[i]
                     + (ctx.first() ? (x.z[i] >> F) - (W{1} << (62 - F)) : 0);
        }
        ctx.open(out.z, 64);
    }
    return out;
}

struct Lookup {
    const Matrix& input;
    const Words& table;
    int width;
};

std::vector<Matrix> lookup(Context& ctx, const std::vector<Lookup>& requests) {
    std::vector<Matrix> outputs;
    Words combined;
    for (const auto& req : requests) {
        const auto& x = req.input;
        const auto size = tree_bytes(req.width);
        Matrix out = ctx.make(x.rows, x.cols);
        if (ctx.reference()) {
            for (std::size_t i = 0; i < x.size(); ++i) out.z[i] = req.table[x.z[i] & low(req.width)];
        } else {
            ctx.records(x.size(), size + 16, [&](std::size_t i, auto* a, auto* b, Prg& rng) {
                const W mask = rng.next(), ms = rng.next();
                out.z[i] = mask;
                generate_point(a, b, rng, x.z[i] & low(req.width), req.width);
                put64(a + size + 8, ms); put64(b + size + 8, mask - ms);
            }, [&](std::size_t i, const auto* record) {
                const W share = lut_sum({read_seed(record), static_cast<unsigned>(ctx.id())},
                    record + 16, req.width, 0, x.z[i], low(req.width), get64(record + size), req.table);
                out.mask[i] = get64(record + size + 8);
                out.z[i] = out.mask[i] + (ctx.first() ? share : W{0} - share);
            });
        }
        if (ctx.party()) combined.insert(combined.end(), out.z.begin(), out.z.end());
        outputs.push_back(std::move(out));
    }
    if (ctx.party()) {
        ctx.open(combined, 64);
        std::size_t offset = 0;
        for (auto& out : outputs) {
            std::copy_n(combined.begin() + offset, out.size(), out.z.begin());
            offset += out.size();
        }
    }
    return outputs;
}

Matrix negative_exp(Context& ctx, Matrix x) {
    constexpr int width = F + 4, cut = 8;
    static const auto tables = [] {
        std::array<Words, 2> result{Words(1 << (width - cut)), Words(1 << cut)};
        for (int i = 0; i < 2; ++i) {
            const double denom = static_cast<double>(i == 0 ? One >> cut : One);
            for (std::size_t j = 0; j < result[i].size(); ++j)
                result[i][j] = static_cast<W>(One * std::exp(-static_cast<double>(j) / denom));
        }
        return result;
    }();
    Matrix compared = x;
    ctx.public_add(compared, W{0} - (W{1} << width));
    auto inside = sign_bit(ctx, compared);
    ctx.public_add(x, W{0} - low(width));
    Matrix clipped = select(ctx, inside, x, width);
    ctx.public_add(clipped, low(width));
    Matrix upper = ctx.truncate(clipped, width, cut);
    auto parts = lookup(ctx, {{upper, tables[0], width - cut}, {clipped, tables[1], cut}});
    return gap_ars(ctx, std::move(ctx.raw({{parts[0], parts[1], false}}).front()));
}

struct Inputs { Matrix q, k, v, alpha, beta; };

Matrix softmax_attention(Context& ctx, const Inputs& x) {
    // Queries arrive pre-scaled by 1/sqrt(d_k). Tile query rows to bound RSS.
    // The maximum/clip/two LUTs/reciprocal/GapARS schedule follows SIGMA
    // Sec. 5.2, using an arithmetic DPF LUT and the Day 1b f+4 clip width.
    constexpr int row_tile = 32;
    const int t = x.q.rows;
    Matrix output = ctx.make(t, x.v.cols);
    const auto kt = transpose(x.k);
    for (int start = 0; start < t; start += row_tile) {
        const int rows = std::min(t - start, row_tile), end = start + rows;
        const auto q = slice(x.q, start, rows, 0, x.q.cols);
        const auto k = slice(kt, 0, kt.rows, 0, end);
        const auto scores = ctx.scaled({{q, k, true, start}}).front();
        std::vector<Matrix> maxima;
        int offset = 0;
        for (int i = 0; i < rows; ++i) {
            maxima.push_back(slice(scores, 0, 1, offset, start + i + 1));
            offset += start + i + 1;
        }
        for (int width = end; width > 1; width = (width + 1) / 2) {
            int pairs = 0;
            for (const auto& row : maxima) pairs += row.cols / 2;
            Matrix a = ctx.make(1, pairs), b = ctx.make(1, pairs);
            int offset = 0;
            for (const auto& row : maxima) {
                for (int j = 0; j + 1 < row.cols; j += 2) {
                    copy_cell(a, offset, row, j);
                    copy_cell(b, offset++, row, j + 1);
                }
            }
            auto diff = ctx.add(std::move(a), b, true);
            auto gt = sign_bit(ctx, ctx.neg(diff));
            auto chosen = ctx.add(select(ctx, gt, diff, 64), b);
            offset = 0;
            for (auto& row : maxima) {
                Matrix compact = ctx.make(1, (row.cols + 1) / 2);
                for (int j = 0; j < row.cols / 2; ++j) copy_cell(compact, j, chosen, offset++);
                if (row.cols % 2) copy_cell(compact, compact.cols - 1, row, row.cols - 1);
                row = std::move(compact);
            }
        }
        const int pairs = scores.cols;
        Matrix packed = ctx.make(1, pairs);
        offset = 0;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j <= start + i; ++j) {
                packed.z[offset] = maxima[i].z[0] - scores.z[offset];
                if (ctx.party()) packed.mask[offset] = maxima[i].mask[0] - scores.mask[offset];
                ++offset;
            }
        }
        packed = negative_exp(ctx, std::move(packed));
        Matrix sums = ctx.make(1, rows);
        offset = 0;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j <= start + i; ++j) {
                sums.z[i] += packed.z[offset];
                if (ctx.party()) sums.mask[i] += packed.mask[offset];
                ++offset;
            }
        }
        Matrix reciprocal = ctx.make(1, rows);
        for (int i = 0; i < rows;) {
            const int bits = bit_width(start + i + 1);
            int next = i + 1;
            while (next < rows && bit_width(start + next + 1) == bits) ++next;
            const auto reduced = ctx.truncate(slice(sums, 0, 1, i, next - i), F + bits, F - 6);
            Words inverse(W{1} << (bits + 6));
            for (std::size_t j = 1; j < inverse.size(); ++j) inverse[j] = (One << 6) / j;
            const auto part = lookup(ctx, {{reduced, inverse, bits + 6}});
            insert(reciprocal, 0, i, part[0]);
            i = next;
        }
        Matrix repeated = ctx.make(1, pairs);
        offset = 0;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j <= start + i; ++j) copy_cell(repeated, offset++, reciprocal, i);
        auto weights = gap_ars(ctx, std::move(ctx.raw({{packed, repeated, false}}).front()));
        Matrix causal = ctx.make(rows, end);
        offset = 0;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j <= start + i; ++j) copy_cell(causal, i * end + j, weights, offset++);
        auto values = slice(x.v, 0, end, 0, x.v.cols);
        insert(output, start, 0, ctx.mat(causal, values));
    }
    return output;
}

Matrix sequential(Context& ctx, const Inputs& x) {
    Matrix state = ctx.make(x.k.cols, x.v.cols);
    Matrix y = ctx.make(x.q.rows, x.v.cols);
    for (int i = 0; i < x.q.rows; ++i) {
        const auto k = slice(x.k, i, 1, 0, x.k.cols);
        const auto kt = transpose(k);
        const auto q = slice(x.q, i, 1, 0, x.q.cols);
        const auto v = slice(x.v, i, 1, 0, x.v.cols);
        const auto beta = slice(x.beta, i, 1, 0, 1);
        if (i != 0) {
            const auto alpha = slice(x.alpha, i, 1, 0, 1);
            state = ctx.mul(alpha, state);
        }
        const auto residual = i == 0 ? v : ctx.add(v, ctx.mat(k, state), true);
        state = ctx.add(std::move(state), ctx.mul(kt, ctx.mul(beta, residual)));
        insert(y, i, 0, ctx.mat(q, state));
    }
    return y;
}

struct Affine {
    Matrix gamma, p, w, bias;
    bool dense() const { return w.rows == 0; }
};
struct Chunk {
    Matrix gamma, p, w, y, qp, read;
};

Matrix thin_update(Context& ctx, const Affine& a, const Matrix& u,
                   const Matrix& state, bool fused) {
    if (ctx.party()) ctx.stats.thin_elements += state.size();
    auto parts = ctx.scaled({{a.p, u, true}, {a.gamma, state, false}}, fused);
    if (fused) return std::move(parts[0]);
    return ctx.add(std::move(parts[0]), parts[1]);
}
Matrix apply(Context& ctx, const Affine& a, const Matrix& state, bool fused, const Matrix* projected = nullptr) {
    if (a.dense()) return ctx.add(ctx.mat(a.p, state), a.bias);
    const auto u = projected ? Matrix{} : ctx.mat(a.w, state);
    return ctx.add(thin_update(ctx, a, projected ? *projected : u, state, fused), a.bias);
}
Matrix materialize(Context& ctx, const Affine& a) {
    if (a.dense()) return a.p;
    Matrix p = ctx.mat(a.p, a.w);
    for (int i = 0; i < p.rows; ++i) {
        p.z[i * p.cols + i] += a.gamma.z[0];
        if (ctx.party()) p.mask[i * p.cols + i] += a.gamma.mask[0];
    }
    return p;
}
Affine compose(Context& ctx, const Affine& left, const Affine& right, bool fused) {
    auto bias = apply(ctx, right, left.bias, fused);
    // Every b=128 leaf has rank bound 128, even the last padded chunk.
    // Thus the first merge reaches the public cap d_k=128.
    check(left.dense() || right.dense() || left.w.rows + right.w.rows >= left.p.rows,
          "rank below the fixed b=128 merge cap");
    const auto a = materialize(ctx, left), b = materialize(ctx, right);
    return {{}, ctx.mat(b, a), {}, std::move(bias)};
}

Matrix inversion(Context& ctx, const Matrix& lower) {
    auto full = ctx.make(B, B);
    if (!ctx.dealer()) for (int i = 0; i < B; ++i) full.z[i * B + i] = One;
    // All independent blocks of a size are evaluated in one gate batch.
    for (int width = 1; width < B; width *= 2) {
        std::vector<Matrix> a, c, d;
        for (int i = 0; i < B; i += 2 * width) {
            a.push_back(slice(full, i, width, i, width));
            d.push_back(slice(full, i + width, width, i + width, width));
            c.push_back(slice(lower, i + width, width, i, width));
        }
        std::vector<Bilinear> gates;
        for (std::size_t i = 0; i < a.size(); ++i) gates.push_back({c[i], a[i], true});
        const auto inner = ctx.scaled(gates);
        gates.clear();
        for (std::size_t i = 0; i < d.size(); ++i) gates.push_back({d[i], inner[i], true});
        auto result = ctx.scaled(gates);
        for (std::size_t i = 0; i < result.size(); ++i) {
            const int j = static_cast<int>(i) * 2 * width;
            insert(full, j + width, j, ctx.neg(std::move(result[i])));
        }
    }
    return full;
}

Chunk prepare(Context& ctx, const Inputs& source, int start) {
    const int count = std::min(B, source.q.rows - start);
    const auto padded = [&](const Matrix& input, W padding) {
        auto out = ctx.constant(B, input.cols, padding);
        insert(out, 0, 0, slice(input, start, count, 0, input.cols));
        return out;
    };
    const Matrix q = padded(source.q, 0), k = padded(source.k, 0), v = padded(source.v, 0);
    const auto alpha = padded(source.alpha, One), beta = padded(source.beta, 0);
    auto decay = ctx.make(B + 1, B + 1);
    if (!ctx.dealer()) for (int i = 0; i <= B; ++i) decay.z[i * (B + 1) + i] = One;
    for (int i = 0; i < B; ++i) copy_cell(decay, (i + 1) * (B + 1) + i, alpha, i);
    for (int span = 1; span < B; span *= 2) {
        int pairs = 0;
        for (int width = span + 1; width <= 2 * span; ++width) pairs += B + 1 - width;
        Matrix a = ctx.make(1, pairs), b = ctx.make(1, pairs);
        int offset = 0;
        for (int width = span + 1; width <= 2 * span; ++width)
            for (int lo = 0; lo + width <= B; ++lo) {
                const int mid = lo + width / 2, hi = lo + width;
                copy_cell(a, offset, decay, hi * (B + 1) + mid);
                copy_cell(b, offset++, decay, mid * (B + 1) + lo);
            }
        auto products = ctx.mul(a, b);
        offset = 0;
        for (int width = span + 1; width <= 2 * span; ++width)
            for (int lo = 0; lo + width <= B; ++lo)
                copy_cell(decay, (lo + width) * (B + 1) + lo, products, offset++);
    }
    const auto causal = slice(decay, 1, B, 1, B);
    const auto prefix = slice(decay, 1, B, 0, 1);
    const auto kt = transpose(k);
    auto grams = ctx.scaled({{k, kt, true}, {q, kt, true}, {prefix, k, false},
                            {beta, v, false}, {prefix, q, false}});
    const auto end = transpose(slice(causal, B - 1, 1, 0, B));
    auto coeff = ctx.scaled({{causal, grams[0], false}, {causal, grams[1], false},
                             {beta, grams[2], false}, {end, k, false}});
    auto lower = ctx.mul(beta, coeff[0]);
    for (int i = 0; i < B; ++i) for (int j = i; j < B; ++j) {
        lower.z[i * B + j] = 0;
        if (ctx.party()) lower.mask[i * B + j] = 0;
    }
    Matrix rhs = ctx.make(B, v.cols + k.cols);
    insert(rhs, 0, 0, grams[3]);
    insert(rhs, 0, v.cols, coeff[2]);
    const auto solution = ctx.mat(inversion(ctx, lower), rhs);
    return {slice(prefix, B - 1, 1, 0, 1), ctx.neg(transpose(coeff[3])),
            slice(solution, 0, B, v.cols, k.cols), slice(solution, 0, B, 0, v.cols),
            std::move(grams[4]), std::move(coeff[1])};
}

struct NodeSummary {
    const Affine* leaf = nullptr;
    std::unique_ptr<Affine> merged;
    std::unique_ptr<NodeSummary> left, right;
    const Affine& summary() const { return leaf ? *leaf : *merged; }
};

std::unique_ptr<NodeSummary> tree(Context& ctx, const std::vector<Affine>& leaves,
                                  int start, int end, bool summarize, bool fused) {
    auto node = std::make_unique<NodeSummary>();
    if (end - start == 1) {
        node->leaf = &leaves[start];
    } else {
        const int middle = (start + end) / 2;
        node->left = tree(ctx, leaves, start, middle, true, fused);
        node->right = tree(ctx, leaves, middle, end, summarize, fused);
        if (summarize) node->merged = std::make_unique<Affine>(
            compose(ctx, node->left->summary(), node->right->summary(), fused));
    }
    return node;
}

void descend(Context& ctx, const NodeSummary& tree_node, const Matrix& start,
             bool zero, bool fused, std::vector<Matrix>& states) {
    if (tree_node.leaf) {
        states.push_back(start);
        return;
    }
    const auto& left = tree_node.left->summary();
    descend(ctx, *tree_node.left, start, zero, fused, states);
    auto next = zero ? left.bias : apply(ctx, left, start, fused);
    descend(ctx, *tree_node.right, next, false, fused, states);
}

enum class Mode { sequential, serial, hybrid, fused, softmax };
const char* name(Mode mode) {
    switch (mode) {
        case Mode::sequential: return "seq_gdn";
        case Mode::serial: return "wy_serial";
        case Mode::hybrid: return "wy_hybrid3";
        case Mode::fused: return "wy_fused_hybrid3";
        case Mode::softmax: return "softmax_attn";
    }
    throw std::runtime_error("unknown mixer");
}

Matrix wy(Context& ctx, const Inputs& x, Mode mode) {
    const bool serial = mode == Mode::serial, fused = mode == Mode::fused;
    const int t = x.q.rows, chunks = (t + B - 1) / B;
    Matrix out = ctx.make(t, x.v.cols), state = ctx.make(x.k.cols, x.v.cols);
    for (int base = 0; base < chunks; base += (serial ? 1 : 8)) {
        const int group = std::min(chunks - base, serial ? 1 : 8);
        std::vector<Chunk> data;
        std::vector<Affine> leaves;
        data.reserve(group);
        leaves.reserve(group);
        for (int i = 0; i < group; ++i) {
            auto block = prepare(ctx, x, (base + i) * B);
            auto bias = base + i + 1 < chunks ? ctx.mat(ctx.neg(block.p), block.y)
                                             : ctx.make(x.k.cols, x.v.cols);
            leaves.push_back({std::move(block.gamma), std::move(block.p), std::move(block.w), std::move(bias)});
            data.push_back(std::move(block));
        }
        const bool has_next = base + group < chunks;
        std::vector<Matrix> states;
        std::unique_ptr<NodeSummary> root;
        if (!serial) {
            root = tree(ctx, leaves, 0, group, has_next, fused);
            descend(ctx, *root, state, base == 0, fused, states);
        }
        for (int i = 0; i < group; ++i) {
            const auto& block = data[i];
            const auto& incoming = serial ? state : states[i];
            const int index = base + i;
            auto projected = index != 0 ? ctx.mat(leaves[i].w, incoming) : ctx.make(B, x.v.cols);
            auto innovation = ctx.add(block.y, projected, true);
            Matrix y;
            if (index == 0) {
                y = ctx.mat(block.read, innovation);
            } else {
                auto parts = ctx.scaled({{block.read, innovation, true}, {block.qp, incoming, true}});
                y = ctx.add(std::move(parts[0]), parts[1]);
            }
            const int count = std::min(t - index * B, B);
            insert(out, index * B, 0, slice(y, 0, count, 0, y.cols));
            if (serial && has_next)
                state = index == 0 ? leaves[i].bias : apply(ctx, leaves[i], state, false, &projected);
        }
        if (!serial && has_next)
            state = base == 0 ? root->summary().bias : apply(ctx, root->summary(), state, fused);
    }
    return out;
}

Matrix mixer(Context& ctx, const Inputs& x, Mode mode) {
    if (mode == Mode::sequential) return sequential(ctx, x);
    if (mode == Mode::softmax) return softmax_attention(ctx, x);
    return wy(ctx, x, mode);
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
            for (int j = 0; j < b.cols; ++j) out.z[i * b.cols + j] = nearest(out.z[i * b.cols + j]);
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
    for (W& z : c.z) z = W{0} - z;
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
    for (int i = 0; i < B; ++i) decay(i + 1, i) = alpha(i);
    for (int i = 0; i <= B; ++i) decay(i, i) = One;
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
            if (i > j) lower.z[i * B + j] = nearest(beta * nearest(d * nearest(kk)));
            read.z[i * B + j] = nearest(d * nearest(qk));
        }
        for (int h = 0; h < dk; ++h) {
            const W k = in.k.z[row * dk + h];
            keys.z[h * B + i] = nearest(decay(B, i + 1) * k);
            qp.z[i * dk + h] = nearest(prefix * in.q.z[row * dk + h]);
            rhs.z[i * (dv + dk) + dv + h] = nearest(beta * nearest(prefix * k));
        }
        for (int j = 0; j < dv; ++j) rhs.z[i * (dv + dk) + j] = nearest(beta * in.v.z[row * dv + j]);
    }
    auto solution = clear_dot(clear_inverse(lower, 0, B), rhs);
    auto y = slice(solution, 0, B, 0, dv), w = slice(solution, 0, B, dv, dk);
    auto bias = clear_dot(keys, y);
    for (W& z : keys.z) z = W{0} - z;
    return {std::move(keys), std::move(w), std::move(y), std::move(qp), std::move(read),
            std::move(bias), decay(B, 0)};
}

struct ClearAffine { Matrix p, w, bias; W gamma = 0; };

Matrix clear_apply(const ClearAffine& op, const Matrix& state, bool fused) {
    auto out = clear_dot(op.p, op.w.rows ? clear_dot(op.w, state) : state, !op.w.rows);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (op.w.rows) {
            const W decay = op.gamma * state.z[i];
            out.z[i] = fused ? nearest(out.z[i] + decay) : nearest(out.z[i]) + nearest(decay);
        }
        out.z[i] += op.bias.z[i];
    }
    return out;
}

Matrix clear_dense(const ClearAffine& op) {
    if (!op.w.rows) return op.p;
    auto m = clear_dot(op.p, op.w);
    for (int i = 0; i < m.rows; ++i) m.z[i * m.cols + i] += op.gamma;
    return m;
}

Matrix clear_wy(const Inputs& input, Mode mode) {
    const int length = input.q.rows, count = (length + B - 1) / B;
    const int dk = input.k.cols, dv = input.v.cols;
    const bool serial = mode == Mode::serial, fused = mode == Mode::fused;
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
            if (hi == lo + 1) return;
            const int mid = (lo + hi) / 2;
            self(self, lo, mid, true);
            self(self, mid, hi, keep);
            if (keep) {
                const auto& a = summaries[lo][mid];
                const auto& b = summaries[mid][hi];
                summaries[lo][hi] = {clear_dot(clear_dense(b), clear_dense(a)), {},
                                     clear_apply(b, a.bias, fused), 0};
            }
        };
        const auto scan = [&](auto&& self, int lo, int hi, const Matrix& state) -> void {
            if (hi == lo + 1) { states[lo] = state; return; }
            const int mid = (lo + hi) / 2;
            self(self, lo, mid, state);
            self(self, mid, hi, clear_apply(summaries[lo][mid], state, fused));
        };
        build(build, 0, n, base + n < count);
        scan(scan, 0, n, carry);
        if (base + n < count) carry = clear_apply(summaries[0][n], carry, fused);
        for (int i = 0; i < n; ++i) {
            const auto& block = blocks[i];
            auto u = clear_dot(block.w, states[i]);
            for (std::size_t j = 0; j < u.size(); ++j) u.z[j] = block.y.z[j] - u.z[j];
            auto y = clear_dot(block.read, u), from_state = clear_dot(block.qp, states[i]);
            for (std::size_t j = 0; j < y.size(); ++j) y.z[j] += from_state.z[j];
            const int start = (base + i) * B;
            insert(result, start, 0, slice(y, 0, std::min(length - start, B), 0, dv));
        }
    }
    return result;
}

Matrix clear_sequential(const Inputs& in) {
    const int dk = in.k.cols, dv = in.v.cols;
    Matrix state(dk, dv, false), result(in.q.rows, dv, false);
    for (int t = 0; t < in.q.rows; ++t) {
        for (W& z : state.z) z = nearest(z * in.alpha.z[t]);
        for (int j = 0; j < dv; ++j) {
            W pred = 0;
            for (int k = 0; k < dk; ++k) pred += in.k.z[t * dk + k] * state.z[k * dv + j];
            const W update = nearest((in.v.z[t * dv + j] - nearest(pred)) * in.beta.z[t]);
            W y = 0;
            for (int k = 0; k < dk; ++k) {
                auto& z = state.z[k * dv + j];
                z += nearest(in.k.z[t * dk + k] * update);
                y += in.q.z[t * dk + k] * z;
            }
            result.z[t * dv + j] = nearest(y);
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
            for (int k = 0; k < dk; ++k) dot += x.q.z[i * dk + k] * x.k.z[j * dk + k];
            row[j] = nearest(dot);
            if ((row[j] ^ (W{1} << 63)) > (maximum ^ (W{1} << 63))) maximum = row[j];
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
            for (int k = 0; k < dv; ++k) y.z[i * dv + k] += weight * x.v.z[j * dv + k];
        }
        for (int j = 0; j < dv; ++j) y.z[i * dv + j] = nearest(y.z[i * dv + j]);
    }
    return y;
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
    for (int i = 0; i < n; ++i) x |= W{buf[i]} << (8 * i);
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
        for (int i = 0; i < field; ++i) offset += heads * (i == 3 || i == 4 ? length : vector);
        const W size = field == 3 || field == 4 ? static_cast<W>(length) : vector;
        file.seekg(static_cast<std::streamoff>(32 + 8 * (offset + size * head)));
        Words words(size);
        // Both target machines are little endian. The portable decoder also
        // accepts fixtures on a big-endian POSIX build.
        for (W& word : words) word = read_le(file, 8);
        return words;
    }

    Inputs input(Context& ctx, int head) const {
        Inputs data{ctx.make(length, D), ctx.make(length, D), ctx.make(length, D),
                    ctx.make(length, 1), ctx.make(length, 1)};
        const std::array<Matrix*, 5> arrays{&data.q, &data.k, &data.v, &data.alpha, &data.beta};
        if (!path.empty()) {
            for (int field = 0; field < 5; ++field) arrays[field]->z = load_array(field, head);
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
          std::string(magic.data(), magic.size()) == "GDN2FX01", "invalid fixture magic");
    const W t = read_le(file, 4), h = read_le(file, 4), dk = read_le(file, 4),
            dv = read_le(file, 4), frac = read_le(file, 4), layer = read_le(file, 4);
    check(t <= 8192 && t > 0 && h > 0 && h <= 16 && dk == D && dv == D && frac == F &&
          layer <= 23, "unsupported fixture dimensions");
    const W expected = 32 + h * t * (6 * D + 2) * 8;
    file.seekg(0, std::ios::end);
    check(file.tellg() == static_cast<std::streamoff>(expected), "wrong fixture length");
    return {static_cast<int>(t), static_cast<int>(h), static_cast<int>(layer), path};
}

Inputs share_input(Context& ctx, const Source& source, int head) {
    const int length = source.length;
    auto x = ctx.party() ? Inputs{ctx.make(length, D), ctx.make(length, D), ctx.make(length, D),
                                 ctx.make(length, 1), ctx.make(length, 1)} : source.input(ctx, head);
    const std::array<Matrix*, 5> arrays{&x.q, &x.k, &x.v, &x.alpha, &x.beta};
    const auto size = static_cast<std::size_t>(length) * (3 * D + 2);
    if (ctx.dealer()) {
        Words first(2 * size), second(2 * size);
        std::size_t offset = 0;
        for (Matrix* m : arrays) {
            for (W& word : m->z) {
                const W x0 = ctx.rng.next(), r0 = ctx.rng.next(), r1 = ctx.rng.next();
                first[2 * offset] = x0;
                first[2 * offset + 1] = r0;
                second[2 * offset] = word - x0;
                second[2 * offset + 1] = r1;
                word = r0 + r1;
                ++offset;
            }
        }
        send_bytes(ctx.dealer_fds[0], first.data(), first.size() * sizeof(W));
        send_bytes(ctx.dealer_fds[1], second.data(), second.size() * sizeof(W));
    } else {
        Words packet(2 * size), opening(size);
        recv_bytes(ctx.dealer_fds[0], packet.data(), packet.size() * sizeof(W));
        const auto start = Clock::now();
        for (std::size_t i = 0; i < size; ++i) opening[i] = packet[2 * i] + packet[2 * i + 1];
        ctx.open(opening, 64);
        std::size_t offset = 0;
        for (Matrix* m : arrays) {
            for (std::size_t i = 0; i < m->size(); ++i, ++offset) {
                m->z[i] = opening[offset];
                m->mask[i] = packet[2 * offset + 1];
            }
        }
        ctx.stats.total_s += since(start);
    }
    return x;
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
    check(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) == 0,
          "TCP_NODELAY failed");
    return fd;
}

struct Run {
    std::array<Stats, 2> parties{};
    double streaming_wall_s = 0, dealer_generation_s = 0;
    W dealer_rss_kb = 0, mismatches = 0, fixture_mismatches = 0;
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
        if (errno != EINTR) return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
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
    auto cleanup = [&] {
        if (listener >= 0) close(listener);
        for (int fd : unix_peer) if (fd >= 0) close(fd);
        for (auto& pair : channels) for (int fd : pair) if (fd >= 0) close(fd);
        for (const auto pid : pids) if (pid > 0) kill(pid, SIGTERM);
        for (const auto pid : pids) if (pid > 0) wait_for(pid);
    };

    Run result;
    result.tcp = tcp;
    const auto wall = Clock::now();
    try {
        for (auto& pair : channels)
            check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()) == 0, "dealer socketpair failed");
        if (!tcp) check(socketpair(AF_UNIX, SOCK_STREAM, 0, unix_peer.data()) == 0,
                        "test socketpair failed");
        for (int id = 0; id < 2; ++id) {
            pids[id] = fork();
            check(pids[id] >= 0, "fork for a party failed");
            if (pids[id] == 0) {
                try {
                    close(channels[0][0]);
                    close(channels[1][0]);
                    close(channels[1 - id][1]);
                    const int link = tcp ? tcp_endpoint(id, listener, address) : unix_peer[id];
                    if (tcp) close(listener);
                    else close(unix_peer[1 - id]);
                    set_threads(threads);
                    Context party{id == 0 ? Role::p0 : Role::p1, link,
                                  {channels[id][1], -1}, Prg{}};
                    for (int h = 0; h < source.heads; ++h) {
                        const auto input = share_input(party, source, h);
                        const auto start = Clock::now();
                        auto out = mixer(party, input, mode);
                        party.stats.total_s += since(start);
                        if (verify) {
                            for (std::size_t i = 0; i < out.size(); ++i)
                                out.z[i] = (party.first() ? out.z[i] : 0) - out.mask[i];
                            send_bytes(channels[id][1], out.z.data(), out.size() * sizeof(W));
                        }
                    }
                    party.stats.online_s = std::max(0.0, party.stats.total_s - party.stats.prep_s);
                    party.stats.peak_rss_kb = peak_rss();
                    send_object(channels[id][1], party.stats);
                    close(link);
                    close(channels[id][1]);
                    _exit(0);
                } catch (const std::exception& error) {
                    std::cerr << "party" << id << ": " << error.what() << std::endl;
                    _exit(1);
                }
            }
        }
        if (tcp) close(listener);
        listener = -1;
        for (auto& fd : unix_peer) if (fd >= 0) { close(fd); fd = -1; }
        for (auto& pair : channels) { close(pair[1]); pair[1] = -1; }
        // Entropy is sampled after fork so neither party inherits the dealer seed.
        set_threads(threads);
        Context dealer{Role::dealer, -1, {channels[0][0], channels[1][0]}, Prg(Prg::entropy())};
        for (int h = 0; h < source.heads; ++h) {
            const auto input = share_input(dealer, source, h);
            mixer(dealer, input, mode);
            if (verify) {
                Words a(static_cast<std::size_t>(source.length) * D), b(a.size());
                recv_bytes(channels[0][0], a.data(), a.size() * sizeof(W));
                recv_bytes(channels[1][0], b.data(), b.size() * sizeof(W));
                for (std::size_t i = 0; i < a.size(); ++i) a[i] += b[i];
                result.output.insert(result.output.end(), a.begin(), a.end());
            }
        }
        for (int id = 0; id < 2; ++id) recv_object(channels[id][0], result.parties[id]);
        result.streaming_wall_s = since(wall);
        result.dealer_generation_s = dealer.stats.prep_s;
        result.dealer_rss_kb = peak_rss();
        for (auto& pid : pids) {
            const int status = wait_for(pid);
            pid = -1;
            check(status == 0, "party process failed");
        }
        const auto& a = result.parties[0];
        const auto& b = result.parties[1];
        check(a.tx_bytes == b.rx_bytes && b.tx_bytes == a.rx_bytes && a.rounds == b.rounds &&
              a.ars_calls == b.ars_calls && a.beaver_muls == b.beaver_muls &&
              a.dealer_bytes + b.dealer_bytes == dealer.stats.dealer_bytes, "party counters disagree");
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
    if (verify) {
        Context clear{Role::reference, -1, {-1, -1}, Prg{}};
        for (int h = 0; h < source.heads; ++h) {
            const auto input = source.input(clear, h);
            const auto reference = mode == Mode::sequential ? clear_sequential(input)
                : mode == Mode::softmax ? clear_softmax(input) : clear_wy(input, mode);
            const auto offset = h * reference.size();
            for (std::size_t i = 0; i < reference.size(); ++i)
                result.mismatches += reference.z[i] != result.output[offset + i];
            if (!source.path.empty()) {
                const int field = mode == Mode::serial ? 5 : mode == Mode::hybrid ? 6 : 7;
                const auto expected = source.load_array(field, h);
                for (std::size_t i = 0; i < expected.size(); ++i)
                    result.fixture_mismatches += expected[i] != result.output[offset + i];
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
              << ",\"total_s\":" << s.total_s << "}";
}

void print_run(const Source& source, Mode mode, const Run& run, const char* kind, int rep, int threads) {
    const auto& a = run.parties[0];
    const auto& b = run.parties[1];
    const W wire = a.tx_bytes + a.rx_bytes;
    const auto projection = [&](double mbps, double rtt_ms) {
        return static_cast<double>(wire) * 8 / (mbps * 1e6) + a.rounds * rtt_ms / 1000;
    };
    std::cout << "{\"kind\":\"" << kind << "\",\"transport\":\""
              << (run.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"T\":" << source.length
              << ",\"heads\":" << source.heads << ",\"mode\":\"" << name(mode) << "\",\"rep\":" << rep
              << ",\"threads_per_process\":" << threads
#ifdef _OPENMP
              << ",\"openmp\":true"
#else
              << ",\"openmp\":false"
#endif
              << ",\"layer\":" << source.layer << ",\"tx_bytes\":" << a.tx_bytes
              << ",\"rx_bytes\":" << a.rx_bytes << ",\"rounds\":" << a.rounds
              << ",\"ars_calls\":" << a.ars_calls << ",\"beaver_muls\":" << a.beaver_muls
              << ",\"logical_serialized_dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"dealer_bytes\":" << a.dealer_bytes + b.dealer_bytes
              << ",\"online_s\":" << std::max(a.online_s, b.online_s)
              << ",\"prep_s\":" << std::max(a.prep_s, b.prep_s)
              << ",\"total_s\":" << run.streaming_wall_s
              << ",\"dealer_generation_s\":" << run.dealer_generation_s
              << ",\"dealer_peak_rss_kb\":" << run.dealer_rss_kb
              << ",\"peak_rss_kb\":" << std::max({a.peak_rss_kb, b.peak_rss_kb, run.dealer_rss_kb})
              << ",\"mismatches\":" << run.mismatches << ",\"fixture_mismatches\":" << run.fixture_mismatches
              << ",\"network_model_s\":{\"LAN10\":" << projection(10000, 0.5)
              << ",\"WAN1\":" << projection(1000, 50) << ",\"WAN0.1\":" << projection(100, 40)
              << "},\"party0\":";
    print_party(a);
    std::cout << ",\"party1\":";
    print_party(b);
    std::cout << "}" << std::endl;
}

int thin_boundaries(int chunks) {
    // For b=d_k all non-leaf summaries are dense. Count leaf applies
    // from public tree structure, independently of the protocol counters.
    const auto merges = [](auto self, int n, bool summarize) -> int {
        if (n <= 1) return 0;
        return (summarize && n - n / 2 == 1) +
            self(self, n / 2, true) + self(self, n - n / 2, summarize);
    };
    const auto visits = [](auto self, int n, bool zero) -> int {
        if (n <= 1) return 0;
        return (n / 2 == 1 && !zero) +
            self(self, n / 2, zero) + self(self, n - n / 2, false);
    };
    int count = 0;
    for (int i = 0; i < chunks; i += 8) {
        const int n = std::min(8, chunks - i);
        const bool more = i + n < chunks;
        count += merges(merges, n, more) + visits(visits, n, i == 0) + (more && n == 1 && i != 0);
    }
    return count;
}

void compare_fused(const Source& source, const Run& unfused, const Run& fused) {
    const auto& a = unfused.parties[0];
    const auto& b = fused.parties[0];
    const W elements = static_cast<W>(thin_boundaries((source.length + B - 1) / B)) * D * D * source.heads;
    // Day 1b linked bilinear output (128 bits) plus 228 ARS bits at f=16.
    // Every thin output has D*D elements, so the bit batches are byte-aligned.
    constexpr W bits_per_output = 2 * (64 + 1 + (64 - F) + 1 + 64);
    const W actual = a.tx_bytes + a.rx_bytes - b.tx_bytes - b.rx_bytes;
    check(a.thin_elements == elements && b.thin_elements == elements &&
          a.ars_calls == b.ars_calls + elements && a.raw_open_elements == b.raw_open_elements + elements &&
          a.beaver_muls == b.beaver_muls && a.rounds == b.rounds &&
          actual == elements * bits_per_output / 8, "unexpected fusion wire/ARS delta");
    W max_diff = 0;
    for (std::size_t i = 0; i < fused.output.size(); ++i)
        max_diff = std::max(max_diff, distance(fused.output[i], unfused.output[i]));
    std::cout << "{\"kind\":\"fusion\",\"transport\":\""
              << (fused.tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair")
              << "\",\"T\":" << source.length << ",\"heads\":" << source.heads
              << ",\"thin_boundaries_per_head\":" << thin_boundaries((source.length + B - 1) / B)
              << ",\"saved_wire_bytes\":" << actual << ",\"expected_wire_bytes\":" << elements * bits_per_output / 8
              << ",\"saved_ars_calls\":" << elements << ",\"rounds_saved\":0,\"max_abs_output_diff_ring\":"
              << max_diff << ",\"max_abs_output_diff\":" << static_cast<double>(max_diff) / One << "}" << std::endl;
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
    run.output.resize(static_cast<std::size_t>(source.heads) * source.length * D);
    try {
        recv_object(ipc[0], run.parties);
        recv_object(ipc[0], run.streaming_wall_s);
        recv_object(ipc[0], run.dealer_generation_s);
        recv_object(ipc[0], run.dealer_rss_kb);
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
    check(nearest(One / 2) == 1 && nearest(W{0} - One / 2) == 0 &&
          nearest(W{0} - One / 2 - 1) == ~W{0} &&
          nearest((W{1} << 63) - One / 2) == W{0} - (W{1} << 47), "nearest-ring edges");
    for (const int length : {64, 192, 256, 385}) {
        const Source source{length, 1, -1, {}};
        if (length <= 256) {
            verify_one(source, Mode::sequential, threads, tcp);
            verify_one(source, Mode::serial, threads, tcp);
        }
        const auto unfused = verify_one(source, Mode::hybrid, threads, tcp);
        const auto fused = verify_one(source, Mode::fused, threads, tcp);
        compare_fused(source, unfused, fused);
    }
    verify_one({13, 1, -1, {}}, Mode::softmax, threads, tcp);
    std::cout << "{\"kind\":\"selftest\",\"transport\":\""
              << (tcp ? "TCP 127.0.0.1" : "AF_UNIX socketpair") << "\",\"passed\":true}" << std::endl;
}

Mode parse_mode(const std::string& text) {
    for (const auto mode : {Mode::sequential, Mode::serial, Mode::hybrid, Mode::fused, Mode::softmax})
        if (text == name(mode)) return mode;
    throw std::runtime_error("unknown --mode");
}
int integer(const std::string& s) {
    std::size_t n = 0;
    const int value = std::stoi(s, &n);
    check(n == s.size() && value > 0, "expected a positive integer");
    return value;
}

int entry(int argc, char** argv) {
    bool bench = false, test = false, unix_test = false;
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
        if (arg == "--selftest") test = true;
        else if (arg == "--selftest-unix") unix_test = true;
        else if (arg == "--bench") bench = true;
        else if (arg == "--verify-fixture") path = value();
        else if (arg == "--T") source.length = integer(value());
        else if (arg == "--heads") source.heads = integer(value());
        else if (arg == "--reps") reps = integer(value());
        else if (arg == "--threads") threads = integer(value());
        else if (arg == "--mode") mode = parse_mode(value());
        else throw std::runtime_error("unknown command-line argument " + arg);
    }
    check(test + unix_test + bench + !path.empty() == 1,
          "use --selftest, --selftest-unix, --verify-fixture FILE, or --bench");
    if (test || unix_test) {
        selftest(threads, test);
    } else if (!path.empty()) {
        source = fixture(path);
        verify_one(source, Mode::serial, threads);
        const auto unfused = verify_one(source, Mode::hybrid, threads);
        const auto fused = verify_one(source, Mode::fused, threads);
        compare_fused(source, unfused, fused);
    } else {
        check(source.length == 512 || source.length == 2048 || source.length == 8192,
              "benchmark T must be 512, 2048 or 8192");
        check(source.heads == 1 || source.heads == 16, "benchmark heads must be 1 or 16");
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
    std::cout << std::setprecision(12);
    try {
        return entry(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "day2_gdn_2pc: " << error.what() << std::endl;
        return 1;
    }
}
