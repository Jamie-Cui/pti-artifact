#pragma once
// Linked-wire DAG scheduler, batched openings, signed ARS / gap-bit ARS, and DPF LUTs.

#include "gdn2pc/ring_ops.hpp"

namespace gdn2pc {
// Public, synthetic-only ablations. Defaults retain the original benchmark circuit.
inline bool local_sum = false, compact_tree = false, log_intervals = false;
inline int group_size = 8;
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
            auto parts = ctx.raw({{p.get(), u.get(), true}, {gamma.get(), state.get(), false}}, !local_sum);
            if (local_sum)
                return ctx.add(std::move(parts[0]), parts[1]);
            return std::move(parts[0]);
        });
        return ars(open(x, 64));
    }
};

} // namespace gdn2pc
