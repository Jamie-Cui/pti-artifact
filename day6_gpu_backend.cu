// Day 6 multi-GPU CUDA backend:
// - Shared-memory AES-128 T-tables (zero __constant__ warp serialization)
// - Bit-exact GPU DCF compare, register-only 256-thread DPF LUT eval, tiled mod-64 GEMM
// - GPU dealer DCF/DPF keygen (shift, sign_bit, lookup) with counter-based AES-128 PRG
#include "day6_gpu_backend.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace day6_gpu {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using W = std::uint64_t;

inline void cuda_check(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

constexpr u8 kSbox[256] = {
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

constexpr u8 kZeroAesKeys[11][16] = {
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

__constant__ u32 d_Te0[256];
__constant__ u32 d_Te1[256];
__constant__ u32 d_Te2[256];
__constant__ u32 d_Te3[256];
__constant__ u8 d_Sbox[256];
__constant__ u32 d_Rk[11][4];

inline u8 xtime(u8 x) { return static_cast<u8>((x << 1) ^ ((x & 0x80) ? 0x1b : 0x00)); }
inline u32 pack4(u8 b0, u8 b1, u8 b2, u8 b3) {
    return u32{b0} | (u32{b1} << 8) | (u32{b2} << 16) | (u32{b3} << 24);
}

struct DevSeed {
    W a, b;
};

__device__ __forceinline__ W dev_low(int width) {
    return width == 64 ? ~W{0} : (W{1} << width) - 1;
}

__device__ __forceinline__ W dev_get64(const u8* p) {
    return W{p[0]} | (W{p[1]} << 8) | (W{p[2]} << 16) | (W{p[3]} << 24) |
           (W{p[4]} << 32) | (W{p[5]} << 40) | (W{p[6]} << 48) | (W{p[7]} << 56);
}
__device__ __forceinline__ void dev_put64(u8* p, W x) {
    p[0] = static_cast<u8>(x);
    p[1] = static_cast<u8>(x >> 8);
    p[2] = static_cast<u8>(x >> 16);
    p[3] = static_cast<u8>(x >> 24);
    p[4] = static_cast<u8>(x >> 32);
    p[5] = static_cast<u8>(x >> 40);
    p[6] = static_cast<u8>(x >> 48);
    p[7] = static_cast<u8>(x >> 56);
}
__device__ __forceinline__ DevSeed dev_read_seed(const u8* p) {
    return {dev_get64(p), dev_get64(p + 8)};
}
__device__ __forceinline__ void dev_write_seed(u8* p, DevSeed s) {
    dev_put64(p, s.a);
    dev_put64(p + 8, s.b);
}

__device__ __forceinline__ DevSeed dev_expand_smem(DevSeed seed, u32 domain,
                                                   const u32* __restrict__ te0,
                                                   const u32* __restrict__ te1,
                                                   const u32* __restrict__ te2,
                                                   const u32* __restrict__ te3,
                                                   const u8* __restrict__ sbox) {
    seed.a |= domain;
    const u32 in0 = static_cast<u32>(seed.a);
    const u32 in1 = static_cast<u32>(seed.a >> 32);
    const u32 in2 = static_cast<u32>(seed.b);
    const u32 in3 = static_cast<u32>(seed.b >> 32);

    u32 s0 = in0, s1 = in1, s2 = in2, s3 = in3;
#pragma unroll
    for (int r = 1; r < 10; ++r) {
        const u32 t0 = te0[s0 & 0xff] ^ te1[(s1 >> 8) & 0xff] ^
                       te2[(s2 >> 16) & 0xff] ^ te3[(s3 >> 24) & 0xff] ^ d_Rk[r][0];
        const u32 t1 = te0[s1 & 0xff] ^ te1[(s2 >> 8) & 0xff] ^
                       te2[(s3 >> 16) & 0xff] ^ te3[(s0 >> 24) & 0xff] ^ d_Rk[r][1];
        const u32 t2 = te0[s2 & 0xff] ^ te1[(s3 >> 8) & 0xff] ^
                       te2[(s0 >> 16) & 0xff] ^ te3[(s1 >> 24) & 0xff] ^ d_Rk[r][2];
        const u32 t3 = te0[s3 & 0xff] ^ te1[(s0 >> 8) & 0xff] ^
                       te2[(s1 >> 16) & 0xff] ^ te3[(s2 >> 24) & 0xff] ^ d_Rk[r][3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    const u32 f0 = (u32{sbox[s0 & 0xff]} | (u32{sbox[(s1 >> 8) & 0xff]} << 8) |
                    (u32{sbox[(s2 >> 16) & 0xff]} << 16) | (u32{sbox[(s3 >> 24) & 0xff]} << 24)) ^
                   d_Rk[10][0] ^ in0;
    const u32 f1 = (u32{sbox[s1 & 0xff]} | (u32{sbox[(s2 >> 8) & 0xff]} << 8) |
                    (u32{sbox[(s3 >> 16) & 0xff]} << 16) | (u32{sbox[(s0 >> 24) & 0xff]} << 24)) ^
                   d_Rk[10][1] ^ in1;
    const u32 f2 = (u32{sbox[s2 & 0xff]} | (u32{sbox[(s3 >> 8) & 0xff]} << 8) |
                    (u32{sbox[(s0 >> 16) & 0xff]} << 16) | (u32{sbox[(s1 >> 24) & 0xff]} << 24)) ^
                   d_Rk[10][2] ^ in2;
    const u32 f3 = (u32{sbox[s3 & 0xff]} | (u32{sbox[(s0 >> 8) & 0xff]} << 8) |
                    (u32{sbox[(s1 >> 16) & 0xff]} << 16) | (u32{sbox[(s2 >> 24) & 0xff]} << 24)) ^
                   d_Rk[10][3] ^ in3;
    return {W{f0} | (W{f1} << 32), W{f2} | (W{f3} << 32)};
}

// Fast counter-based cryptographic PRG for GPU dealer keygen using fixed-key Davies-Meyer AES.
struct DevPrg {
    W k0, k1, ctr;
    __device__ __forceinline__ DevSeed next_pair(const u32* te0, const u32* te1, const u32* te2,
                                                 const u32* te3, const u8* sbox) {
        DevSeed s{k0 ^ (ctr++), k1};
        return dev_expand_smem(s, 0, te0, te1, te2, te3, sbox);
    }
};

__device__ __forceinline__ void dev_branch_smem(DevSeed& seed, u32& control, u32 bit,
                                                DevSeed corr, u32& out_val,
                                                const u32* __restrict__ te0,
                                                const u32* __restrict__ te1,
                                                const u32* __restrict__ te2,
                                                const u32* __restrict__ te3,
                                                const u8* __restrict__ sbox) {
    DevSeed raw = dev_expand_smem(seed, bit, te0, te1, te2, te3, sbox);
    const u32 ctl = static_cast<u32>(raw.a & 1ULL) ^ (control & static_cast<u32>(corr.a >> bit));
    out_val = static_cast<u32>((raw.a >> 1) & 1ULL) ^ (control & static_cast<u32>(corr.a >> (bit + 2)));
    raw.a &= ~15ULL;
    corr.a &= ~15ULL;
    if (control) {
        raw.a ^= corr.a;
        raw.b ^= corr.b;
    }
    seed = raw;
    control = ctl & 1U;
}

__device__ __forceinline__ void dev_generate_tree(u8* a, u8* b, DevPrg& rng, W target, int width,
                                                  bool compare, DevSeed& out_s0, u32& out_c0,
                                                  DevSeed& out_s1, u32& out_c1,
                                                  const u32* te0, const u32* te1, const u32* te2,
                                                  const u32* te3, const u8* sbox) {
    DevSeed s0 = rng.next_pair(te0, te1, te2, te3, sbox);
    DevSeed s1 = rng.next_pair(te0, te1, te2, te3, sbox);
    s0.a &= ~15ULL;
    s1.a &= ~15ULL;
    u32 c0 = 0, c1 = 1;
    dev_write_seed(a, s0);
    dev_write_seed(b, s1);

    for (int level = 0; level < width; ++level) {
        const u32 keep = static_cast<u32>(target >> (width - level - 1)) & 1U;
        const u32 lose = 1U ^ keep;
        const DevSeed lost0 = dev_expand_smem(s0, lose, te0, te1, te2, te3, sbox);
        const DevSeed lost1 = dev_expand_smem(s1, lose, te0, te1, te2, te3, sbox);
        const DevSeed kept0 = dev_expand_smem(s0, keep, te0, te1, te2, te3, sbox);
        const DevSeed kept1 = dev_expand_smem(s1, keep, te0, te1, te2, te3, sbox);

        DevSeed cw{lost0.a ^ lost1.a, lost0.b ^ lost1.b};
        cw.a &= ~15ULL;
        cw.a |= ((lost0.a ^ lost1.a) & 1ULL) << lose;
        cw.a |= (((kept0.a ^ kept1.a) & 1ULL) ^ 1ULL) << keep;
        if (compare) {
            cw.a |= ((((lost0.a ^ lost1.a) >> 1) & 1ULL) ^ keep) << (lose + 2);
            cw.a |= (((kept0.a ^ kept1.a) >> 1) & 1ULL) << (keep + 2);
        }
        dev_write_seed(a + 16 * (level + 1), cw);
        dev_write_seed(b + 16 * (level + 1), cw);

        const DevSeed cwm{cw.a & ~15ULL, cw.b};
        const u32 nc0 = static_cast<u32>((kept0.a ^ (c0 * (cw.a >> keep))) & 1ULL);
        DevSeed ns0{kept0.a & ~15ULL, kept0.b};
        if (c0) { ns0.a ^= cwm.a; ns0.b ^= cwm.b; }
        s0 = ns0; c0 = nc0;

        const u32 nc1 = static_cast<u32>((kept1.a ^ (c1 * (cw.a >> keep))) & 1ULL);
        DevSeed ns1{kept1.a & ~15ULL, kept1.b};
        if (c1) { ns1.a ^= cwm.a; ns1.b ^= cwm.b; }
        s1 = ns1; c1 = nc1;
    }
    out_s0 = s0; out_c0 = c0;
    out_s1 = s1; out_c1 = c1;
}

__global__ void kernel_selftest_expand(W* out_ab) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        DevSeed r = dev_expand_smem({0, 0}, 0, d_Te0, d_Te1, d_Te2, d_Te3, d_Sbox);
        out_ab[0] = r.a;
        out_ab[1] = r.b;
    }
}

__global__ void kernel_compare_batch(const u8* __restrict__ keys, std::size_t stride,
                                     std::size_t count, int party, const W* __restrict__ inputs,
                                     W public_offset, int width, u8* __restrict__ out_bits) {
    __shared__ u32 s_te0[256], s_te1[256], s_te2[256], s_te3[256];
    __shared__ u8 s_sbox[256];
    s_te0[threadIdx.x] = d_Te0[threadIdx.x];
    s_te1[threadIdx.x] = d_Te1[threadIdx.x];
    s_te2[threadIdx.x] = d_Te2[threadIdx.x];
    s_te3[threadIdx.x] = d_Te3[threadIdx.x];
    s_sbox[threadIdx.x] = d_Sbox[threadIdx.x];
    __syncthreads();

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u8* key = keys + i * stride;
    DevSeed seed = dev_read_seed(key);
    u32 control = static_cast<u32>(party);
    const W x = inputs[i] + public_offset;
    u32 acc = 0;
    for (int level = 0; level < width; ++level) {
        const u32 bit = static_cast<u32>(x >> (width - level - 1)) & 1U;
        u32 val = 0;
        dev_branch_smem(seed, control, bit, dev_read_seed(key + 16 * (level + 1)), val,
                        s_te0, s_te1, s_te2, s_te3, s_sbox);
        acc ^= val;
    }
    out_bits[i] = static_cast<u8>(acc & 1U);
}

__device__ __forceinline__ W eval_subtree4(DevSeed s0, u32 c0, int lvl, W base_idx, W open_val,
                                           W mask, W cw, const DevSeed* s_cws,
                                           const W* __restrict__ table,
                                           const u32* __restrict__ te0,
                                           const u32* __restrict__ te1,
                                           const u32* __restrict__ te2,
                                           const u32* __restrict__ te3,
                                           const u8* __restrict__ sbox) {
    W sum = 0;
    const DevSeed cw0 = s_cws[lvl];
    const DevSeed cw1 = s_cws[lvl + 1];
    const DevSeed cw2 = s_cws[lvl + 2];
    const DevSeed cw3 = s_cws[lvl + 3];
    for (u32 b0 = 0; b0 < 2; ++b0) {
        DevSeed s1 = s0; u32 c1 = c0, d1 = 0;
        dev_branch_smem(s1, c1, b0, cw0, d1, te0, te1, te2, te3, sbox);
        for (u32 b1 = 0; b1 < 2; ++b1) {
            DevSeed s2 = s1; u32 c2 = c1, d2 = 0;
            dev_branch_smem(s2, c2, b1, cw1, d2, te0, te1, te2, te3, sbox);
            for (u32 b2 = 0; b2 < 2; ++b2) {
                DevSeed s3 = s2; u32 c3 = c2, d3 = 0;
                dev_branch_smem(s3, c3, b2, cw2, d3, te0, te1, te2, te3, sbox);
                for (u32 b3 = 0; b3 < 2; ++b3) {
                    DevSeed s4 = s3; u32 c4 = c3, d4 = 0;
                    dev_branch_smem(s4, c4, b3, cw3, d4, te0, te1, te2, te3, sbox);
                    const W leaf = base_idx | (W{b0} << 3) | (W{b1} << 2) | (W{b2} << 1) | b3;
                    const W share = dev_expand_smem(s4, 2, te0, te1, te2, te3, sbox).b + c4 * cw;
                    sum += share * __ldg(&table[(open_val - leaf) & mask]);
                }
            }
        }
    }
    return sum;
}

__global__ void kernel_lut_eval_batch(const u8* __restrict__ keys, std::size_t stride,
                                      std::size_t count, int party, const W* __restrict__ opened,
                                      int width, const W* __restrict__ table, W mask,
                                      W* __restrict__ out_shares) {
    __shared__ u32 s_te0[256], s_te1[256], s_te2[256], s_te3[256];
    __shared__ u8 s_sbox[256];
    __shared__ DevSeed s_cws[24];
    __shared__ DevSeed s_root;

    const std::size_t idx = blockIdx.x;
    if (idx >= count) return;
    const u8* key = keys + idx * stride;
    const W open_val = opened[idx];
    const W cw = dev_get64(key + 16 * (width + 1));

    s_te0[threadIdx.x] = d_Te0[threadIdx.x];
    s_te1[threadIdx.x] = d_Te1[threadIdx.x];
    s_te2[threadIdx.x] = d_Te2[threadIdx.x];
    s_te3[threadIdx.x] = d_Te3[threadIdx.x];
    s_sbox[threadIdx.x] = d_Sbox[threadIdx.x];
    if (threadIdx.x == 0) s_root = dev_read_seed(key);
    if (threadIdx.x < static_cast<u32>(width)) s_cws[threadIdx.x] = dev_read_seed(key + 16 * (threadIdx.x + 1));
    __syncthreads();

    const int split = width >= 8 ? 8 : width;
    const u32 total_subtrees = 1U << split;
    const int rem = width - split;

    W local_sum = 0;
    if (threadIdx.x < total_subtrees) {
        DevSeed cur_seed = s_root;
        u32 cur_ctl = static_cast<u32>(party);
        for (int l = 0; l < split; ++l) {
            const u32 bit = (threadIdx.x >> (split - 1 - l)) & 1U;
            u32 dummy = 0;
            dev_branch_smem(cur_seed, cur_ctl, bit, s_cws[l], dummy, s_te0, s_te1, s_te2, s_te3, s_sbox);
        }
        const W base_index = W{threadIdx.x} << rem;
        if (rem == 0) {
            const W share = dev_expand_smem(cur_seed, 2, s_te0, s_te1, s_te2, s_te3, s_sbox).b + cur_ctl * cw;
            local_sum = share * __ldg(&table[(open_val - base_index) & mask]);
        } else if (rem == 4) {
            local_sum = eval_subtree4(cur_seed, cur_ctl, split, base_index, open_val, mask, cw, s_cws, table,
                                      s_te0, s_te1, s_te2, s_te3, s_sbox);
        } else if (rem > 4) {
            const int mid = rem - 4;
            const u32 mid_count = 1U << mid;
            for (u32 p = 0; p < mid_count; ++p) {
                DevSeed ms = cur_seed; u32 mc = cur_ctl;
                for (int l = 0; l < mid; ++l) {
                    const u32 bit = (p >> (mid - 1 - l)) & 1U;
                    u32 dummy = 0;
                    dev_branch_smem(ms, mc, bit, s_cws[split + l], dummy, s_te0, s_te1, s_te2, s_te3, s_sbox);
                }
                local_sum += eval_subtree4(ms, mc, split + mid, base_index | (W{p} << 4), open_val,
                                           mask, cw, s_cws, table, s_te0, s_te1, s_te2, s_te3, s_sbox);
            }
        } else {
            const u32 leaf_count = 1U << rem;
            for (u32 p = 0; p < leaf_count; ++p) {
                DevSeed ms = cur_seed; u32 mc = cur_ctl;
                for (int l = 0; l < rem; ++l) {
                    const u32 bit = (p >> (rem - 1 - l)) & 1U;
                    u32 dummy = 0;
                    dev_branch_smem(ms, mc, bit, s_cws[split + l], dummy, s_te0, s_te1, s_te2, s_te3, s_sbox);
                }
                const W share = dev_expand_smem(ms, 2, s_te0, s_te1, s_te2, s_te3, s_sbox).b + mc * cw;
                local_sum += share * __ldg(&table[(open_val - (base_index | p)) & mask]);
            }
        }
    }

    __shared__ W s_reduce[256];
    s_reduce[threadIdx.x] = local_sum;
    __syncthreads();
    for (u32 s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out_shares[idx] = s_reduce[0];
}

__global__ void kernel_gen_shift_batch(const W* __restrict__ src_z, std::size_t count,
                                       int n_bits, int f_bits, int kind, W seed_lo, W seed_hi,
                                       u8* __restrict__ out_a, u8* __restrict__ out_b,
                                       std::size_t stride, W* __restrict__ out_masks) {
    __shared__ u32 s_te0[256], s_te1[256], s_te2[256], s_te3[256];
    __shared__ u8 s_sbox[256];
    s_te0[threadIdx.x] = d_Te0[threadIdx.x];
    s_te1[threadIdx.x] = d_Te1[threadIdx.x];
    s_te2[threadIdx.x] = d_Te2[threadIdx.x];
    s_te3[threadIdx.x] = d_Te3[threadIdx.x];
    s_sbox[threadIdx.x] = d_Sbox[threadIdx.x];
    __syncthreads();

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const bool ext = (kind == 1);
    const bool gap = (kind == 2);
    const int width = ext ? n_bits : n_bits - f_bits;
    const int bits = ext ? n_bits : f_bits;
    const int outwidth = (gap || ext) ? 64 : width;
    const std::size_t ks = 16 * (static_cast<std::size_t>(bits) + 1);

    // Distinct per-element counter-based PRG state (8 blocks per element max).
    DevPrg rng{seed_lo ^ (W{i} * 0x9e3779b97f4a7c15ULL), seed_hi ^ (W{i} << 32), 0};
    const DevSeed r0 = rng.next_pair(s_te0, s_te1, s_te2, s_te3, s_sbox);
    const DevSeed r1 = rng.next_pair(s_te0, s_te1, s_te2, s_te3, s_sbox);
    const DevSeed r2 = rng.next_pair(s_te0, s_te1, s_te2, s_te3, s_sbox);

    const W r = src_z[i] & dev_low(n_bits);
    const W bit = r0.a & 1ULL;
    const W ps = r0.b;
    const W mask = r1.a & dev_low(outwidth);
    const W os = r1.b;
    const W ms = r2.a;
    const W ts = r2.b;

    u8* a = out_a + i * stride;
    u8* b = out_b + i * stride;
    DevSeed s0, s1; u32 c0, c1;
    dev_generate_tree(a, b, rng, r & dev_low(bits), bits, true, s0, c0, s1, c1,
                      s_te0, s_te1, s_te2, s_te3, s_sbox);

    dev_put64(a + ks, ps);
    dev_put64(b + ks, bit - ps);
    const W adjust = ext ? r + (W{1} << (n_bits - 1)) : r >> f_bits;
    dev_put64(a + ks + 8, os);
    dev_put64(b + ks + 8, mask - adjust - os);
    dev_put64(a + ks + 16, ms);
    dev_put64(b + ks + 16, mask - ms);
    if (gap) {
        dev_put64(a + ks + 24, ts);
        dev_put64(b + ks + 24, ((r >> 63) << width) - ts);
    }
    out_masks[i] = mask;
}

__global__ void kernel_gen_sign_batch(const W* __restrict__ src_z, std::size_t count,
                                      W seed_lo, W seed_hi,
                                      u8* __restrict__ out_a, u8* __restrict__ out_b,
                                      std::size_t stride, W* __restrict__ out_masks) {
    __shared__ u32 s_te0[256], s_te1[256], s_te2[256], s_te3[256];
    __shared__ u8 s_sbox[256];
    s_te0[threadIdx.x] = d_Te0[threadIdx.x];
    s_te1[threadIdx.x] = d_Te1[threadIdx.x];
    s_te2[threadIdx.x] = d_Te2[threadIdx.x];
    s_te3[threadIdx.x] = d_Te3[threadIdx.x];
    s_sbox[threadIdx.x] = d_Sbox[threadIdx.x];
    __syncthreads();

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr std::size_t ks = 16 * 64; // tree_bytes(63)
    DevPrg rng{seed_lo ^ (W{i} * 0x9e3779b97f4a7c15ULL), seed_hi ^ (W{i} << 32), 0};
    const DevSeed r0 = rng.next_pair(s_te0, s_te1, s_te2, s_te3, s_sbox);
    const W mask_bit = r0.a & 1ULL;
    const u8 a_bit = static_cast<u8>(r0.b & 1ULL);
    out_masks[i] = mask_bit;
    u8* a = out_a + i * stride;
    u8* b = out_b + i * stride;
    DevSeed s0, s1; u32 c0, c1;
    dev_generate_tree(a, b, rng, src_z[i] & dev_low(63), 63, true, s0, c0, s1, c1,
                      s_te0, s_te1, s_te2, s_te3, s_sbox);
    a[ks] = a_bit;
    b[ks] = static_cast<u8>(a_bit ^ mask_bit ^ (src_z[i] >> 63));
}

__global__ void kernel_gen_lookup_batch(const W* __restrict__ src_z, std::size_t count, int width,
                                        W seed_lo, W seed_hi,
                                        u8* __restrict__ out_a, u8* __restrict__ out_b,
                                        std::size_t stride, W* __restrict__ out_masks) {
    __shared__ u32 s_te0[256], s_te1[256], s_te2[256], s_te3[256];
    __shared__ u8 s_sbox[256];
    s_te0[threadIdx.x] = d_Te0[threadIdx.x];
    s_te1[threadIdx.x] = d_Te1[threadIdx.x];
    s_te2[threadIdx.x] = d_Te2[threadIdx.x];
    s_te3[threadIdx.x] = d_Te3[threadIdx.x];
    s_sbox[threadIdx.x] = d_Sbox[threadIdx.x];
    __syncthreads();

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::size_t ks = 16 * (static_cast<std::size_t>(width) + 1);
    DevPrg rng{seed_lo ^ (W{i} * 0x9e3779b97f4a7c15ULL), seed_hi ^ (W{i} << 32), 0};
    const DevSeed r0 = rng.next_pair(s_te0, s_te1, s_te2, s_te3, s_sbox);
    const W mask = r0.a;
    const W ms = r0.b;
    out_masks[i] = mask;
    u8* a = out_a + i * stride;
    u8* b = out_b + i * stride;
    DevSeed s0, s1; u32 c0, c1;
    dev_generate_tree(a, b, rng, src_z[i] & dev_low(width), width, false, s0, c0, s1, c1,
                      s_te0, s_te1, s_te2, s_te3, s_sbox);
    const W cw = 1ULL - dev_expand_smem(s0, 2, s_te0, s_te1, s_te2, s_te3, s_sbox).b +
                 dev_expand_smem(s1, 2, s_te0, s_te1, s_te2, s_te3, s_sbox).b;
    const W signed_cw = c1 ? (0ULL - cw) : cw;
    dev_put64(a + ks, signed_cw);
    dev_put64(b + ks, signed_cw);
    dev_put64(a + ks + 8, ms);
    dev_put64(b + ks + 8, mask - ms);
}

constexpr int kTile = 16;

__global__ void kernel_matmul_mod64(W* __restrict__ out, const W* __restrict__ a,
                                    const W* __restrict__ b, int rows, int inner, int cols,
                                    int causal_start, W sign) {
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    __shared__ W sa[kTile][kTile];
    __shared__ W sb[kTile][kTile];
    W acc = 0;
    const int tiles = (inner + kTile - 1) / kTile;
    for (int t = 0; t < tiles; ++t) {
        const int a_col = t * kTile + threadIdx.x;
        const int b_row = t * kTile + threadIdx.y;
        sa[threadIdx.y][threadIdx.x] =
            (row < rows && a_col < inner) ? a[static_cast<std::size_t>(row) * inner + a_col] : 0ULL;
        sb[threadIdx.y][threadIdx.x] =
            (b_row < inner && col < cols) ? b[static_cast<std::size_t>(b_row) * cols + col] : 0ULL;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k)
            acc += sa[threadIdx.y][k] * sb[k][threadIdx.x];
        __syncthreads();
    }
    if (row < rows && col < cols) {
        if (causal_start < 0) {
            out[static_cast<std::size_t>(row) * cols + col] += sign * acc;
        } else {
            const int valid = causal_start + row + 1;
            if (col < valid) {
                const std::size_t start = static_cast<std::size_t>(row) * (causal_start + 1) +
                                          static_cast<std::size_t>(row) * (row - 1) / 2;
                out[start + col] += sign * acc;
            }
        }
    }
}

struct DeviceWorkspace {
    bool initialized = false;
    int device = 0;
    std::string name;
    cudaStream_t stream = nullptr;

    u8* d_keys = nullptr; std::size_t cap_keys = 0;
    u8* d_keys_b = nullptr; std::size_t cap_keys_b = 0;
    W* d_in = nullptr; std::size_t cap_in = 0;
    W* d_out_w = nullptr; std::size_t cap_out_w = 0;
    u8* d_out_b = nullptr; std::size_t cap_out_b = 0;
    W* d_table = nullptr; std::size_t cap_table = 0;
    const W* last_table_host = nullptr;
    std::size_t last_table_size = 0;
    W* d_a = nullptr; std::size_t cap_a = 0;
    W* d_b = nullptr; std::size_t cap_b = 0;

    template <class T>
    void ensure(T*& ptr, std::size_t& cap, std::size_t need) {
        if (need <= cap) return;
        if (ptr) cudaFree(ptr);
        const std::size_t alloc = (need > cap * 2) ? need : (cap * 2);
        cuda_check(cudaMalloc(&ptr, alloc * sizeof(T)), "cudaMalloc");
        cap = alloc;
    }
};

DeviceWorkspace& ws() {
    static DeviceWorkspace instance;
    return instance;
}

} // namespace

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return 0;
    return n;
}

bool init(int device_id) {
    auto& state = ws();
    if (state.initialized)
        return true;
    const int count = device_count();
    if (count <= 0)
        return false;
    device_id = device_id % count;
    cuda_check(cudaSetDevice(device_id), "cudaSetDevice");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
    cuda_check(cudaStreamCreate(&state.stream), "cudaStreamCreate");

    u32 h_Te0[256], h_Te1[256], h_Te2[256], h_Te3[256];
    for (int i = 0; i < 256; ++i) {
        const u8 s = kSbox[i];
        const u8 s2 = xtime(s);
        const u8 s3 = static_cast<u8>(s2 ^ s);
        h_Te0[i] = pack4(s2, s, s, s3);
        h_Te1[i] = pack4(s3, s2, s, s);
        h_Te2[i] = pack4(s, s3, s2, s);
        h_Te3[i] = pack4(s, s, s3, s2);
    }
    u32 h_Rk[11][4];
    for (int r = 0; r < 11; ++r)
        for (int c = 0; c < 4; ++c)
            h_Rk[r][c] = pack4(kZeroAesKeys[r][4 * c], kZeroAesKeys[r][4 * c + 1],
                               kZeroAesKeys[r][4 * c + 2], kZeroAesKeys[r][4 * c + 3]);

    cuda_check(cudaMemcpyToSymbol(d_Te0, h_Te0, sizeof(h_Te0)), "Te0");
    cuda_check(cudaMemcpyToSymbol(d_Te1, h_Te1, sizeof(h_Te1)), "Te1");
    cuda_check(cudaMemcpyToSymbol(d_Te2, h_Te2, sizeof(h_Te2)), "Te2");
    cuda_check(cudaMemcpyToSymbol(d_Te3, h_Te3, sizeof(h_Te3)), "Te3");
    cuda_check(cudaMemcpyToSymbol(d_Sbox, kSbox, sizeof(kSbox)), "Sbox");
    cuda_check(cudaMemcpyToSymbol(d_Rk, h_Rk, sizeof(h_Rk)), "Rk");

    state.device = device_id;
    state.name = prop.name;
    state.initialized = true;
    selftest_expand_nist();
    return true;
}

bool enabled() { return ws().initialized; }
std::string device_name() { return ws().name; }

u8* alloc_pinned(std::size_t bytes) {
    u8* ptr = nullptr;
    cuda_check(cudaMallocHost(&ptr, bytes), "cudaMallocHost");
    return ptr;
}
void free_pinned(u8* ptr) {
    if (ptr) cudaFreeHost(ptr);
}
bool register_host(void* ptr, std::size_t bytes) {
    if (!ptr || bytes == 0) return false;
    cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
void unregister_host(void* ptr) {
    if (!ptr) return;
    cudaHostUnregister(ptr);
    cudaGetLastError();
}

void selftest_expand_nist() {
    W* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, 16), "selftest malloc");
    kernel_selftest_expand<<<1, 1>>>(d_out);
    cuda_check(cudaGetLastError(), "selftest launch");
    W got[2] = {0, 0};
    cuda_check(cudaMemcpy(got, d_out, 16, cudaMemcpyDeviceToHost), "selftest D2H");
    cudaFree(d_out);
    if (got[0] != 0x3b2c8aefd44be966ULL || got[1] != 0x2e2b34ca59fa4c88ULL)
        throw std::runtime_error("GPU AES-128 NIST vector mismatch");
}

void compare_batch(const u8* keys, std::size_t stride, std::size_t count, int party,
                   const W* inputs, W public_offset, int width, u8* out_bits) {
    if (count == 0) return;
    auto& state = ws();
    state.ensure(state.d_keys, state.cap_keys, count * stride);
    state.ensure(state.d_in, state.cap_in, count);
    state.ensure(state.d_out_b, state.cap_out_b, count);
    cuda_check(cudaMemcpyAsync(state.d_keys, keys, count * stride, cudaMemcpyHostToDevice, state.stream), "H2D cmp keys");
    cuda_check(cudaMemcpyAsync(state.d_in, inputs, count * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D cmp in");
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    kernel_compare_batch<<<blocks, threads, 0, state.stream>>>(
        state.d_keys, stride, count, party, state.d_in, public_offset, width, state.d_out_b);
    cuda_check(cudaGetLastError(), "compare_batch");
    cuda_check(cudaMemcpyAsync(out_bits, state.d_out_b, count, cudaMemcpyDeviceToHost, state.stream), "D2H cmp bits");
    cuda_check(cudaStreamSynchronize(state.stream), "sync compare_batch");
}

void lut_eval_batch(const u8* keys, std::size_t stride, std::size_t count, int party,
                    const W* opened, int width, const W* table, std::size_t table_size, W* out_shares) {
    if (count == 0) return;
    auto& state = ws();
    state.ensure(state.d_keys, state.cap_keys, count * stride);
    state.ensure(state.d_in, state.cap_in, count);
    state.ensure(state.d_out_w, state.cap_out_w, count);
    if (state.last_table_host != table || state.last_table_size != table_size) {
        state.ensure(state.d_table, state.cap_table, table_size);
        cuda_check(cudaMemcpyAsync(state.d_table, table, table_size * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D table");
        state.last_table_host = table;
        state.last_table_size = table_size;
    }
    cuda_check(cudaMemcpyAsync(state.d_keys, keys, count * stride, cudaMemcpyHostToDevice, state.stream), "H2D lut keys");
    cuda_check(cudaMemcpyAsync(state.d_in, opened, count * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D lut in");
    const W mask = width == 64 ? ~W{0} : (W{1} << width) - 1;
    kernel_lut_eval_batch<<<static_cast<unsigned>(count), 256, 0, state.stream>>>(
        state.d_keys, stride, count, party, state.d_in, width, state.d_table, mask, state.d_out_w);
    cuda_check(cudaGetLastError(), "lut_eval_batch");
    cuda_check(cudaMemcpyAsync(out_shares, state.d_out_w, count * sizeof(W), cudaMemcpyDeviceToHost, state.stream), "D2H lut shares");
    cuda_check(cudaStreamSynchronize(state.stream), "sync lut_eval_batch");
}

void gen_shift_batch(const W* src_z, std::size_t count, int n_bits, int f_bits, int kind,
                     W seed_lo, W seed_hi, u8* out_a, u8* out_b, std::size_t stride, W* out_masks) {
    if (count == 0) return;
    auto& state = ws();
    const std::size_t total_bytes = count * stride;
    state.ensure(state.d_in, state.cap_in, count);
    state.ensure(state.d_keys, state.cap_keys, total_bytes);
    state.ensure(state.d_keys_b, state.cap_keys_b, total_bytes);
    state.ensure(state.d_out_w, state.cap_out_w, count);
    cuda_check(cudaMemcpyAsync(state.d_in, src_z, count * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D gen_shift");
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    kernel_gen_shift_batch<<<blocks, threads, 0, state.stream>>>(
        state.d_in, count, n_bits, f_bits, kind, seed_lo, seed_hi, state.d_keys, state.d_keys_b,
        stride, state.d_out_w);
    cuda_check(cudaGetLastError(), "gen_shift_batch");
    cuda_check(cudaMemcpyAsync(out_a, state.d_keys, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_shift a");
    cuda_check(cudaMemcpyAsync(out_b, state.d_keys_b, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_shift b");
    cuda_check(cudaMemcpyAsync(out_masks, state.d_out_w, count * sizeof(W), cudaMemcpyDeviceToHost, state.stream), "D2H gen_shift m");
    cuda_check(cudaStreamSynchronize(state.stream), "sync gen_shift");
}

void gen_sign_batch(const W* src_z, std::size_t count, W seed_lo, W seed_hi,
                    u8* out_a, u8* out_b, std::size_t stride, W* out_masks) {
    if (count == 0) return;
    auto& state = ws();
    const std::size_t total_bytes = count * stride;
    state.ensure(state.d_in, state.cap_in, count);
    state.ensure(state.d_keys, state.cap_keys, total_bytes);
    state.ensure(state.d_keys_b, state.cap_keys_b, total_bytes);
    state.ensure(state.d_out_w, state.cap_out_w, count);
    cuda_check(cudaMemcpyAsync(state.d_in, src_z, count * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D gen_sign");
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    kernel_gen_sign_batch<<<blocks, threads, 0, state.stream>>>(
        state.d_in, count, seed_lo, seed_hi, state.d_keys, state.d_keys_b, stride, state.d_out_w);
    cuda_check(cudaGetLastError(), "gen_sign_batch");
    cuda_check(cudaMemcpyAsync(out_a, state.d_keys, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_sign a");
    cuda_check(cudaMemcpyAsync(out_b, state.d_keys_b, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_sign b");
    cuda_check(cudaMemcpyAsync(out_masks, state.d_out_w, count * sizeof(W), cudaMemcpyDeviceToHost, state.stream), "D2H gen_sign m");
    cuda_check(cudaStreamSynchronize(state.stream), "sync gen_sign");
}

void gen_lookup_batch(const W* src_z, std::size_t count, int width, W seed_lo, W seed_hi,
                      u8* out_a, u8* out_b, std::size_t stride, W* out_masks) {
    if (count == 0) return;
    auto& state = ws();
    const std::size_t total_bytes = count * stride;
    state.ensure(state.d_in, state.cap_in, count);
    state.ensure(state.d_keys, state.cap_keys, total_bytes);
    state.ensure(state.d_keys_b, state.cap_keys_b, total_bytes);
    state.ensure(state.d_out_w, state.cap_out_w, count);
    cuda_check(cudaMemcpyAsync(state.d_in, src_z, count * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D gen_lookup");
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    kernel_gen_lookup_batch<<<blocks, threads, 0, state.stream>>>(
        state.d_in, count, width, seed_lo, seed_hi, state.d_keys, state.d_keys_b, stride, state.d_out_w);
    cuda_check(cudaGetLastError(), "gen_lookup_batch");
    cuda_check(cudaMemcpyAsync(out_a, state.d_keys, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_lookup a");
    cuda_check(cudaMemcpyAsync(out_b, state.d_keys_b, total_bytes, cudaMemcpyDeviceToHost, state.stream), "D2H gen_lookup b");
    cuda_check(cudaMemcpyAsync(out_masks, state.d_out_w, count * sizeof(W), cudaMemcpyDeviceToHost, state.stream), "D2H gen_lookup m");
    cuda_check(cudaStreamSynchronize(state.stream), "sync gen_lookup");
}

void matmul_mod64(W* out, std::size_t out_size, const W* a, const W* b, int rows, int inner,
                  int cols, int causal_start, W sign) {
    if (out_size == 0) return;
    auto& state = ws();
    const std::size_t a_size = static_cast<std::size_t>(rows) * inner;
    const std::size_t b_size = static_cast<std::size_t>(inner) * cols;
    state.ensure(state.d_a, state.cap_a, a_size);
    state.ensure(state.d_b, state.cap_b, b_size);
    state.ensure(state.d_out_w, state.cap_out_w, out_size);
    cuda_check(cudaMemcpyAsync(state.d_a, a, a_size * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D A");
    cuda_check(cudaMemcpyAsync(state.d_b, b, b_size * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D B");
    cuda_check(cudaMemcpyAsync(state.d_out_w, out, out_size * sizeof(W), cudaMemcpyHostToDevice, state.stream), "H2D out");
    const dim3 block(kTile, kTile);
    const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile);
    kernel_matmul_mod64<<<grid, block, 0, state.stream>>>(
        state.d_out_w, state.d_a, state.d_b, rows, inner, cols, causal_start, sign);
    cuda_check(cudaGetLastError(), "matmul_mod64");
    cuda_check(cudaMemcpyAsync(out, state.d_out_w, out_size * sizeof(W), cudaMemcpyDeviceToHost, state.stream), "D2H out");
    cuda_check(cudaStreamSynchronize(state.stream), "sync matmul");
}

} // namespace day6_gpu
