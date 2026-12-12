#pragma once
// Cleartext integer reference oracles, FP64 diagnostics, and synthetic/fixture loaders.

#include "gdn2pc/wy_protocol.hpp"

namespace gdn2pc {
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
    // Deliberately use a direct running sum per start, independent of the circuit's prefixes.
    if (log_intervals) {
        for (int lo = 0; lo < B; ++lo) {
            W sum = 0;
            for (int hi = lo + 1; hi <= B; ++hi) {
                const W a = alpha(hi - 1);
                sum += a ? static_cast<W>(std::llround(-double(One) * std::log(double(a) / One))) : 16 * One;
                if (hi == lo + 1)
                    continue;
                const W d = std::min(sum, 16 * One - 1);
                const W high = static_cast<W>(One * std::exp(-double(d & ~W{255}) / One));
                const W low_part = static_cast<W>(One * std::exp(-double(d & 255) / One));
                decay(hi, lo) = nearest(high * low_part);
            }
        }
    }
    for (int span = 2; !log_intervals && span <= B; ++span)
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
    for (int base = 0; base < count; base += serial ? 1 : group_size) {
        const int n = std::min(serial ? 1 : group_size, count - base);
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
} // namespace gdn2pc
