#pragma once
// Core types, ring/fixed-point constants, geometry parameters, and parallel utilities.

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
#include "cuda/gpu_backend.h"
#endif


namespace gdn2pc {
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
} // namespace gdn2pc
