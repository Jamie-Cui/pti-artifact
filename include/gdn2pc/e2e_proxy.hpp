#pragma once
// 24-layer Qwen3.5-shaped synthetic architectural proxy (Hybrid vs All-Attention) and oracle.

#include "gdn2pc/oracle.hpp"

namespace gdn2pc {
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
} // namespace gdn2pc
