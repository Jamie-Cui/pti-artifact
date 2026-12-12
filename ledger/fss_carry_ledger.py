"""Logical two-direction FSS prefill costs under the Phase 3b dealer contract."""

import argparse
from dataclasses import dataclass

N = 64
DIM = 128
HEADS = 16
HIDDEN = 1024
FFN = 3584
GDN_LAYERS, ATTN_LAYERS = 18, 6
LENGTHS = (512, 2048, 8192)
BLOCKS = (16, 32, 64, 128)
PLANS = ("serial", "hybrid-2", "hybrid-3", "tree")
PROFILES = {"LAN10": (10, 0.2), "WAN1": (1, 50), "WAN0.1": (0.1, 50)}


@dataclass(frozen=True)
class Cost:
    online: int = 0       # Sum of the online sends in bits.
    keys: int = 0         # FSS gate keys sent to both computing parties in bits.
    correlation: int = 0  # Linked Beaver correction sent by the dealer in bits.
    rounds: int = 0

    def __add__(self, other):
        return Cost(self.online + other.online, self.keys + other.keys,
                    self.correlation + other.correlation, self.rounds + other.rounds)

    def batch(self, count):
        return Cost(self.online * count, self.keys * count, self.correlation * count,
                    self.rounds if count else 0)

    def serial(self, count):
        return self.batch(count).with_rounds(self.rounds * count)

    def with_rounds(self, rounds):
        return Cost(self.online, self.keys, self.correlation, rounds)

    @property
    def dealer(self):
        return self.keys + self.correlation


def total(items):
    return sum(items, Cost())


def parallel(*items):
    return total(items).with_rounds(max((x.rounds for x in items), default=0))


def dpf(width):
    return (1 << width) if width <= 7 else 129 * (width - 7) + 254


def opening(bits, keys_per_party=0):
    return Cost(2 * bits, 2 * keys_per_party, 0, 1)


def tr(width, shift):
    reduced = width - shift
    return (opening(1, dpf(shift) + 2 * reduced)
            + opening(reduced)) if shift else Cost()


def ars(frac):
    reduced = N - frac
    sign_extend = opening(1, dpf(reduced) + 2 * N + 1)
    return tr(N, frac) + sign_extend + opening(N)


def gap_ars(frac):
    return opening(1, dpf(frac) + 3 * N) + opening(N)


def lut(index, bits=N):
    return opening(bits, dpf(index) + index + 2 * bits)


def select(bits=N):
    return opening(bits, 4 * bits)


def sign_bit(bits=N):
    return opening(1, dpf(bits - 1) + 1)


def clamp_abs(frac, index):
    reduced = N - (frac - 6)
    return tr(N, frac - 6) + opening(2, dpf(reduced - 1) + 2) + opening(index, 8 * index)


def silu(frac):
    # Phase 3b / SIGMA Fig. 7 and Appendix F. Combine the last two openings.
    cost = lut(10) + select()
    return clamp_abs(frac, 10) + Cost(2 * N, cost.keys, 0, 1)


def softplus(frac):
    # x_+ + log1p(exp(-|x|)), using the same clip/LUT schedule as SiLU.
    return silu(frac)


def sigmoid(frac):
    # u=table(|x|); output 1-u + select(x>=0, 2*u-1).
    return clamp_abs(frac, 10) + lut(10) + select()


def bilinear(count):
    return Cost(2 * N, 0, N, 1).batch(count)


def scaled(count, frac):
    return ars(frac).batch(count)


def product(count, frac):
    return bilinear(count) + scaled(count, frac)


def neg_exp(frac):
    clip = frac + 4
    return (sign_bit() + select(clip) + tr(clip, 8)
            + parallel(lut(8), lut(clip - 8)) + bilinear(1) + gap_ars(frac))


def inv_sqrt():
    # SIGMA Appendix H.1/H.2. Budget Theorem 7's one round and 4*l
    # bits for interval lookup, including reconstruction of masked u.
    ell = 13 + N
    intervals = Cost(4 * ell, 2 * (dpf(N) + 3 * ell), 0, 1)
    return intervals + bilinear(1) + opening(1, dpf(N - 8) + 16) + opening(13) + lut(13)


def reciprocal(row_bound, frac):
    bits = row_bound.bit_length()
    return tr(frac + bits, frac - 6) + lut(bits + 6)


def normalized(vectors, dim, frac, learned_gain):
    # Square at raw precision and sum locally. SIGMA Appendix H.3 folds
    # the public sum/mean scale into RecSqrt's input fractional bit count.
    elements = vectors * dim
    cost = bilinear(elements) + inv_sqrt().batch(vectors) + product(elements, frac)
    return cost + product(elements, frac) if learned_gain else cost


def gdn_front(t, frac):
    channels = t * HEADS * DIM
    heads = t * HEADS
    projections = product(4 * channels + 2 * heads, frac)
    conv_norm = (product(3 * channels, frac) + silu(frac).batch(3 * channels)
                 + normalized(2 * heads, DIM, frac, False) + scaled(channels, frac))
    decay = softplus(frac).batch(heads) + product(heads, frac) + neg_exp(frac).batch(heads)
    return projections + parallel(conv_norm, decay, sigmoid(frac).batch(heads))


def gdn_output(t, frac):
    channels = t * HEADS * DIM
    norm = normalized(t * HEADS, DIM, frac, True)
    return parallel(norm, silu(frac).batch(channels)) + product(channels, frac) + product(t * HIDDEN, frac)


def sequential(t, frac):
    state = DIM * DIM
    step = product(state, frac) + product(DIM, frac).serial(2) + product(state, frac)
    # The incoming state is public zero at the first token.
    init = product(DIM, frac) + product(state, frac)
    path = init + step.serial(t - 1)
    read = product(DIM, frac).batch(t)
    return (path + read).batch(HEADS)


def coefficient_cost(b, frac):
    strict = b * (b - 1) // 2
    # All intervals of lengths >1, including prefixes from the start.
    windows = b * (b - 1) // 2
    interval = product(1, frac).batch(windows).with_rounds(product(1, frac).rounds * (b - 1).bit_length())
    grams = product(2 * strict + b, frac)
    l_cost = product(strict, frac).serial(2)
    r_cost = product((b - 1) * DIM, frac)
    bk_cost = product(b * DIM, frac).serial(2)
    qp_and_read = product(b * DIM + strict, frac)
    bv = product(b * DIM, frac)
    depth = max(max(interval.rounds, grams.rounds) + l_cost.rounds,
                interval.rounds + bk_cost.rounds)
    return (interval + grams + l_cost + r_cost + bk_cost + qp_and_read + bv).with_rounds(depth)


def triangular(b, frac):
    # Two products for each off-diagonal block of the recursive inverse.
    stages = (product(size * size, frac).serial(2).batch(b // (2 * size))
              for size in (1 << i for i in range(b.bit_length() - 1)))
    return total(stages) + product(2 * b * DIM, frac)


@dataclass(frozen=True)
class Summary:
    rank: int
    dense: bool
    ready: int


def apply_cost(summary, frac, fused=False):
    if summary.dense:
        return product(DIM * DIM, frac)
    projection = product(summary.rank * DIM, frac)
    state_product = product(DIM * DIM, frac)
    return (projection if fused else parallel(projection, state_product)) + state_product


def merge_cost(left, right, frac, fused):
    bias = apply_cost(right, frac, fused)
    rank = left.rank + right.rank
    if left.dense or right.dense or rank >= DIM:
        materialize = [product(DIM * DIM, frac) for node in (left, right) if not node.dense]
        operator = parallel(*materialize) + product(DIM * DIM, frac)
        return DIM, True, parallel(operator, bias)
    cross = product(right.rank * left.rank, frac) + product(DIM * left.rank, frac)
    scaled_factors = product(DIM * rank + 1, frac)
    return rank, False, parallel(cross, scaled_factors, bias)


def carry(chunks, b, plan, frac, fused=False):
    """Exclusive prefix and W*S on nonzero public-position boundaries."""
    leaf_cost = product(DIM * DIM, frac)
    work = [leaf_cost.batch(chunks - 1)]
    if plan == "serial":
        proj = product(b * DIM, frac)
        update = apply_cost(Summary(b, False, 0), frac, fused)
        return work[0] + update.serial(chunks - 2) + proj

    def build(start, end, summarize):
        if end - start == 1:
            return Summary(b, False, leaf_cost.rounds if start < chunks - 1 else 0), None, None
        mid = (start + end) // 2
        left, right = build(start, mid, True), build(mid, end, summarize)
        if not summarize:
            return None, left, right
        a, c = left[0], right[0]
        rank, dense, cost = merge_cost(a, c, frac, fused)
        work.append(cost)
        return Summary(rank, dense, max(a.ready, c.ready) + cost.rounds), left, right

    def advance(summary, time, zero):
        if zero:
            return summary.ready
        current = apply_cost(summary, frac, fused)
        work.append(current)
        return max(time, summary.ready) + current.rounds

    def descend(node, time, zero):
        _, left, right = node
        if left is None:
            return time
        return max(descend(left, time, zero),
                   descend(right, advance(left[0], time, zero), False))

    size = chunks if plan == "tree" else min(chunks, 1 << int(plan[-1]))
    boundary, ready = 0, 0
    for start in range(0, chunks, size):
        end = min(start + size, chunks)
        root = build(start, end, end < chunks)
        ready = max(ready, descend(root, boundary, start == 0))
        if end < chunks:
            boundary = advance(root[0], boundary, start == 0)
    projections = product(b * DIM, frac).batch(chunks - 1)
    return (total(work) + projections).with_rounds(ready + projections.rounds)


def gdn(t, frac, b=None, plan=None):
    parts = {"frontend": gdn_front(t, frac)}
    if b is None:
        parts["recurrence"] = sequential(t, frac)
    else:
        chunks = t // b
        parts.update(coefficients=coefficient_cost(b, frac).batch(chunks * HEADS),
                     solve=triangular(b, frac).batch(chunks * HEADS),
                     carry=carry(chunks, b, plan, frac).batch(HEADS),
                     readout=product(b * DIM, frac).batch((2 * chunks - 1) * HEADS))
    return {**parts, "output": gdn_output(t, frac)}


def attention(t, frac, heads, kv_heads, dim, rotary):
    pairs = t * (t + 1) // 2
    q, kv = t * heads * dim, t * kv_heads * dim
    score = (product(2 * q + 2 * kv, frac)
             + normalized(t * (heads + kv_heads), dim, frac, True)
             + scaled(t * (heads + kv_heads) * rotary, frac)
             + product(pairs * heads, frac) + scaled(pairs * heads, frac))
    # max(x,y) = y + Select(DReLU(x-y),x-y). Batch all rows per tree level.
    level = (sign_bit() + select())
    maxima = level.batch((pairs - t) * heads).with_rounds(level.rounds * (t - 1).bit_length())
    inverse = parallel(*(reciprocal(k, frac).batch(heads) for k in range(1, t + 1)))
    core = (maxima + neg_exp(frac).batch(pairs * heads) + inverse
            + (bilinear(pairs * heads) + gap_ars(frac).batch(pairs * heads))
            + product(q, frac))
    out = sigmoid(frac).batch(q) + product(q, frac) + product(t * HIDDEN, frac)
    return {"attention_scores": score, "attention_softmax_value": core, "attention_output": out}


def full_model(t, frac, mixer):
    # The baseline copies the existing full-attention layer 24 times.
    att = attention(t, frac, 8, 2, 256, 64)
    fixed = (normalized(t, HIDDEN, frac, True).serial(2)
             + product(2 * t * FFN, frac) + silu(frac).batch(t * FFN)
             + product(t * FFN, frac) + product(t * HIDDEN, frac))
    if mixer is None:
        parts = {k: v.serial(GDN_LAYERS + ATTN_LAYERS) for k, v in att.items()}
    else:
        parts = {k: v.serial(GDN_LAYERS) for k, v in mixer.items()}
        parts.update({k: v.serial(ATTN_LAYERS) for k, v in att.items()})
    return {**parts, "norm_and_ffn": fixed.serial(GDN_LAYERS + ATTN_LAYERS),
            "last_token_norm_and_logits": normalized(1, HIDDEN, frac, True) + product(248320, frac)}


def seconds(cost, profile):
    gbps, rtt_ms = PROFILES[profile]
    return cost.online / (gbps * 1e9) + cost.rounds * rtt_ms / 1000


def parts_pct(part, cost):
    return [100 * x / y for x, y in zip((part.rounds, part.online, part.keys, part.dealer),
                                       (cost.rounds, cost.online, cost.keys, cost.dealer))]


def print_table(t, scope, measured, profiles):
    print(f"\n{scope} T={t}")
    print("variant                rounds    online GB  FSS keys GB  dealer GB  carry % (r/o/k/d)      solve % (r/o/k/d)")
    for name, stages in measured.items():
        cost = total(stages.values())

        def share(stage):
            return "/".join(f"{x:.1f}" for x in parts_pct(stages.get(stage, Cost()), cost))

        print(f"{name:<20} {cost.rounds:>8} {cost.online/8e9:>12.3f} {cost.keys/8e9:>12.3f} "
              f"{cost.dealer/8e9:>10.3f}  {share('carry'):<22} {share('solve')}")
    chunks = {k: total(v.values()) for k, v in measured.items() if k.startswith("b=")}
    min_bytes = min(chunks, key=lambda k: chunks[k].online)
    min_rounds = min(chunks, key=lambda k: chunks[k].rounds)
    print(f"Chunked minimum bytes: {min_bytes}. Chunked minimum rounds: {min_rounds}.")
    for profile in profiles:
        winner = min(chunks, key=lambda k: seconds(chunks[k], profile))
        best = seconds(chunks[winner], profile)
        seq = seconds(total(measured["sequential"].values()), profile)
        att = seconds(total(measured["attention"].values()), profile)
        print(f"{profile}: {winner} {best:.3f}s vs sequential {seq:.3f}s and attention {att:.3f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frac", type=int, choices=(12, 14, 16), default=12)
    args = parser.parse_args()
    f = args.frac
    assert (ars(12).online, ars(12).keys, ars(12).rounds) == (236, 14382, 4)
    assert (silu(12).online, silu(12).keys, silu(12).rounds) == (270, 16002, 5)
    assert (product(1, 12).online, product(1, 12).dealer, product(1, 12).rounds) == (364, 14446, 5)
    assert carry(2, 128, "serial", f) == carry(2, 128, "tree", f)
    print(f"64-bit ring, f={f}. Logical sum of both parties. Decimal GB. Dealer = FSS keys + correlations.")
    print("Primitive | packed online bits | FSS key bits (two parties) | extra correlation bits | online rounds")
    for name, cost in (("ARS", ars(f)), ("GapARS", gap_ars(f)), ("SiLU", silu(f)),
                       ("Softplus (Day 1b)", softplus(f)), ("Sigmoid (Day 1b)", sigmoid(f)),
                       ("nExp", neg_exp(f)), ("InvSqrt (H.2 schedule)", inv_sqrt()),
                       ("Linked multiply + ARS", product(1, f))):
        print(f"{name:26} {cost.online:>6} {cost.keys:>8} {cost.correlation:>4} {cost.rounds:>2}")

    for t in LENGTHS:
        front = gdn_front(t, f)
        print(f"\nGDN frontend T={t}: {front.rounds} rounds, {front.online/8e9:.3f} online GB, "
              f"{front.dealer/8e9:.3f} dealer GB")
        one = {"sequential": gdn(t, f), "attention": attention(t, f, 16, 16, DIM, 32)}
        for b in BLOCKS:
            for plan in PLANS:
                one[f"b={b}/{plan}"] = gdn(t, f, b, plan)
        full = {key: full_model(t, f, val) for key, val in one.items() if key != "attention"}
        full["attention"] = full_model(t, f, None)
        print_table(t, "16-head mixer", one, PROFILES)
        print_table(t, "24-layer text model", full, PROFILES)
        if t == LENGTHS[-1]:
            before = carry(t // 128, 128, "hybrid-3", f).batch(HEADS)
            after = carry(t // 128, 128, "hybrid-3", f, fused=True).batch(HEADS)
            assert before.rounds == after.rounds
            assert before.online - after.online == 62 * HEADS * DIM**2 * product(1, f).online
            print(f"One-rescale thin carry sensitivity (b=128/hybrid-3, mixer only): "
                  f"save {(before.online-after.online)/8e9:.3f} online GB, "
                  f"{(before.keys-after.keys)/8e9:.3f} FSS key GB at the same depth")


if __name__ == "__main__":
    main()
