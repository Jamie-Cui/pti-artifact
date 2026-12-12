// Day 6 multi-GPU CUDA acceleration backend (nvcc native, compute_86+ / Blackwell sm_120 JIT).
// Supports per-process GPU selection (Party 0 -> GPU 0, Party 1 -> GPU 1), pinned host memory,
// shared-memory AES-128 T-tables, GPU DCF/DPF evaluation AND GPU dealer DCF/DPF key generation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace day6_gpu {

// Must be called ONLY after fork() inside each worker process that uses GPU.
bool init(int device_id = 0);
bool enabled();
int device_count();
std::string device_name();

// Allocate/free page-locked host memory for fast DMA transfers.
std::uint8_t* alloc_pinned(std::size_t bytes);
void free_pinned(std::uint8_t* ptr);
bool register_host(void* ptr, std::size_t bytes);
void unregister_host(void* ptr);

// Party-side batched DCF comparison (shared-memory AES-128).
void compare_batch(const std::uint8_t* keys, std::size_t stride, std::size_t count, int party,
                   const std::uint64_t* inputs, std::uint64_t public_offset, int width,
                   std::uint8_t* out_bits);

// Party-side batched full-domain DPF LUT evaluation (256 threads/key, register-only, shared-memory AES).
void lut_eval_batch(const std::uint8_t* keys, std::size_t stride, std::size_t count, int party,
                    const std::uint64_t* opened, int width, const std::uint64_t* table,
                    std::size_t table_size, std::uint64_t* out_shares);

// Dealer-side batched DCF key generation for shift() (trunc / extend / gap).
// Writes serialized per-party records directly into out_a and out_b (each count * stride bytes),
// and stores output masks into out_masks[0..count-1].
// kind: 0 = trunc, 1 = extend, 2 = gap.
void gen_shift_batch(const std::uint64_t* src_z, std::size_t count, int n_bits, int f_bits,
                     int kind, std::uint64_t seed_lo, std::uint64_t seed_hi,
                     std::uint8_t* out_a, std::uint8_t* out_b, std::size_t stride,
                     std::uint64_t* out_masks);

// Dealer-side batched DCF key generation for sign_bit() (width = 63, stride = tree_bytes(63) + 1).
void gen_sign_batch(const std::uint64_t* src_z, std::size_t count,
                    std::uint64_t seed_lo, std::uint64_t seed_hi,
                    std::uint8_t* out_a, std::uint8_t* out_b, std::size_t stride,
                    std::uint64_t* out_masks);

// Dealer-side batched DPF key generation for lookup() (stride = tree_bytes(width) + 16).
void gen_lookup_batch(const std::uint64_t* src_z, std::size_t count, int width,
                      std::uint64_t seed_lo, std::uint64_t seed_hi,
                      std::uint8_t* out_a, std::uint8_t* out_b, std::size_t stride,
                      std::uint64_t* out_masks);

// Modular 64-bit GEMM: out[...] += sign * A * B (mod 2^64).
void matmul_mod64(std::uint64_t* out, std::size_t out_size, const std::uint64_t* a,
                  const std::uint64_t* b, int rows, int inner, int cols, int causal_start,
                  std::uint64_t sign);

void selftest_expand_nist();

} // namespace day6_gpu
