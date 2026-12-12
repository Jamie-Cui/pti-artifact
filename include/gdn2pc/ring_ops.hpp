#pragma once
// Ring matrices, modular GEMM, correlated bilinear triples, streaming context, and LRU cache.

#include "gdn2pc/fss.hpp"

namespace gdn2pc {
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

} // namespace gdn2pc
