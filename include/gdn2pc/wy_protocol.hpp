#pragma once
// Zero-Decay WY chunk preparation, block inverse, Fused Thin-Carry, Hybrid-3, and Softmax.

#include "gdn2pc/circuit.hpp"

namespace gdn2pc {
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
Wire log_decay(Circuit& g, Wire alpha);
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
    if (log_intervals) {
        auto vals = log_decay(g, alpha);
        decay = g.local(B + 1, B + 1, vals.depth, [=] {
            auto out = decay.get();
            int index = 0;
            for (int hi = 2; hi <= B; ++hi)
                for (int lo = 0; lo + 1 < hi; ++lo)
                    copy_cell(out, hi * (B + 1) + lo, vals.get(), index++);
            return out;
        });
    }
    for (int span = 1; !log_intervals && span < B; span *= 2) {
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
Wire apply(Circuit& g, const Op& op, Wire state, bool fused, Wire* save = nullptr) {
    if (!op.w.cell)
        return g.add(g.mat(op.p, state), op.bias);
    auto u = g.mat(op.w, state);
    if (save)
        *save = u;
    return g.add(g.thin(op.p, u, op.gamma, state, fused), op.bias);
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
                           bool fused, std::vector<Wire>& projected) {
    auto node = std::make_unique<Tree>(lo, hi);
    if (lo + 1 == hi) {
        const auto& b = blocks[lo];
        node->op = {b.p, b.w, b.gamma, b.bias};
    } else {
        int mid = (lo + hi) / 2;
        node->left = tree(g, blocks, lo, mid, true, fused, projected);
        node->right = tree(g, blocks, mid, hi, keep, fused, projected);
        if (keep) {
            const auto& a = node->left->op;
            const auto& b = node->right->op;
            // Every subtree starting at zero is entered on the public zero state.
            // Its parent, if present, lies on the same leftmost path.
            const bool bias_only = compact_tree && lo == 0;
            Wire mat{};
            if (!bias_only)
                mat = g.mat(dense(g, b), dense(g, a));
            auto* save = bias_only && b.w.cell ? &projected[mid] : nullptr;
            node->op = {mat, {}, {}, apply(g, b, a.bias, fused, save)};
        }
    }
    return node;
}
void descend(Circuit& g, const Tree& node, Wire state, bool zero, bool fused,
             std::vector<Wire>& states, std::vector<Wire>& projected) {
    if (!node.left) {
        states[node.lo] = state;
        return;
    }
    const auto& left = node.left->op;
    // This projection has exactly the same operands as the left leaf readout.
    auto* save = compact_tree && left.w.cell ? &projected[node.lo] : nullptr;
    auto right = zero ? left.bias : apply(g, left, state, fused, save);
    right.depth = std::max(state.depth, right.depth);
    descend(g, *node.left, state, zero, fused, states, projected);
    descend(g, *node.right, right, false, fused, states, projected);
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
        for (int i = 0; i < c; i += group_size) {
            auto root = tree(g, blocks, i, std::min(c, i + group_size), i + group_size < c, fused, projected);
            incoming.push_back(state);
            if (i + group_size < c)
                state = i ? apply(g, root->op, state, fused) : root->op.bias;
            depth = std::max(depth, state.depth);
            roots.push_back(std::move(root));
        }
        for (std::size_t i = 0; i < roots.size(); ++i) {
            incoming[i].depth = depth;
            descend(g, *roots[i], incoming[i], i == 0, fused, states, projected);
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
enum class Table { neg_log, exp_hi, exp_lo, inverse, silu_delta, softplus_delta, sigmoid_pos, inv_sqrt };
W eval_table(Table kind, std::size_t j) {
    switch (kind) {
    case Table::neg_log:
        if (!j)
            return 16 * One;
        return j >= One ? 0 : static_cast<W>(std::llround(-double(One) * std::log(double(j) / One)));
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
// Q16 inputs in [0, One]. A zero contributes the saturation sentinel.
Wire log_decay(Circuit& g, Wire alpha) {
    auto logs = lookup(g, alpha, F + 1, Table::neg_log);
    constexpr int count = B * (B - 1) / 2, width = F + 4, cut = 8;
    auto diff = g.local(1, count, logs.depth, [=, &g] {
        auto out = g.ctx.make(1, count);
        const auto& a = logs.get();
        auto fill = [](Words& dst, const Words& src) {
            std::array<W, B + 1> prefix{};
            for (int i = 0; i < B; ++i)
                prefix[i + 1] = prefix[i] + src[i];
            int k = 0;
            for (int hi = 2; hi <= B; ++hi)
                for (int lo = 0; lo + 1 < hi; ++lo)
                    dst[k++] = prefix[hi] - prefix[lo];
        };
        fill(out.z, a.z);
        if (g.ctx.party())
            fill(out.mask, a.mask);
        return out;
    });
    auto inside = sign(g, public_add(g, diff, W{0} - (W{1} << width)));
    auto clipped = public_add(g, choose(g, inside, public_add(g, diff, W{0} - low(width)), width), low(width));
    auto hi = g.shift(clipped, width, cut, Circuit::Shift::trunc);
    return g.prod(lookup(g, hi, width - cut, Table::exp_hi), lookup(g, clipped, cut, Table::exp_lo),
                  false, -1, true);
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
} // namespace gdn2pc
