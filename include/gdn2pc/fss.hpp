#pragma once
// Hardware-accelerated PRG (AES-NI / AVX-512 VAES / ARMv8 AES) and DCF/DPF primitives.

#include "gdn2pc/transport.hpp"

namespace gdn2pc {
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

} // namespace gdn2pc
