"""Day 1a verifier. Requires NumPy. Default execution writes only to stdout."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import ceil
from random import Random

import numpy as np

LENGTHS = (64, 512, 2048)
DIM = 128
SEEDS = (5301, 5302, 5303)
LINKS = ((10, 0.5), (1, 10), (1, 50), (0.1, 40))
CARRIES = ("serial", "tree", "hybrid2", "hybrid3")


def exact_checks():
    """Cross-check nonzero incoming state and every reset pattern in a chunk."""
    checks = 0
    for block, frac in product((4, 8, 16, 32), (8, 10, 12, 16)):
        scale = 1 << frac
        near = Fraction(scale - 1, scale)
        keys = [(Fraction((-1) ** (i // 2) * 3, 5), Fraction(4, 5))
                for i in range(block)]
        queries = [(q, -p) for p, q in keys]
        beta = [Fraction(1 + (i * 73) % (scale - 1), scale) for i in range(block)]
        values = [Fraction((-1) ** i * (i + 3), 16) for i in range(block)]
        initial = [Fraction(-2, 3), Fraction(5, 7)]
        patterns = [(), tuple(range(block)), tuple(range(0, block, 3))]
        patterns.extend((i,) for i in range(block))
        for resets in patterns:
            alpha = [0 if i in resets else near for i in range(block)]
            state, ref = initial[:], []
            for i, (a, h, v, k, q) in enumerate(zip(alpha, beta, values, keys, queries)):
                state = [a * x for x in state]
                change = h * (v - sum(x * y for x, y in zip(state, k)))
                state = [x + change * y for x, y in zip(state, k)]
                ref.append(sum(x * y for x, y in zip(state, q)))

            prefix, interval = 1, [[Fraction(0)] * block for _ in range(block)]
            innovations, out = [], []
            for i in range(block):
                prefix *= alpha[i]
                decay = 1
                for j in range(i, -1, -1):
                    interval[i][j] = decay
                    decay *= alpha[j]
                k, q = keys[i], queries[i]
                rhs = beta[i] * (values[i] - prefix * sum(x * y for x, y in zip(initial, k)))
                for j in range(i):
                    rhs -= beta[i] * interval[i][j] * innovations[j] * sum(
                        x * y for x, y in zip(keys[j], k))
                innovations.append(rhs)
                new_state = [prefix * initial[l] + sum(
                    interval[i][j] * keys[j][l] * innovations[j] for j in range(i + 1))
                    for l in range(2)]
                out.append(sum(x * y for x, y in zip(new_state, q)))
            assert out == ref and new_state == state
            fixture = tuple(np.asarray(x, dtype=float) for x in
                            (alpha, beta, keys, queries, np.asarray(values)[:, None]))
            assert np.allclose(floating(fixture, np.asarray(initial)[:, None]).ravel(),
                               np.asarray(ref, dtype=float), atol=2e-14, rtol=2e-14)
            checks += 1
    return checks


def signed(residue, modulus):
    if isinstance(residue, np.ndarray):
        residue = residue.astype(object, copy=False)
    return (residue + modulus // 2) % modulus - modulus // 2


def rounded(numerator, denominator):
    """Nearest integer with ties toward positive infinity, also for negatives."""
    return (numerator + denominator // 2) // denominator


def lifted_matrix(lower, frac):
    block = lower.shape[-1]
    lifted = np.broadcast_to(np.eye(block, dtype=object), lower.shape).copy()
    for i in range(1, block):
        lifted[..., i, :i] = lower[..., i, :i] * np.asarray(
            [1 << (frac * (i - j - 1)) for j in range(i)], dtype=object)
    return lifted


def lifted_rhs(rhs, frac):
    return rhs.astype(object) * np.asarray(
        [1 << (frac * i) for i in range(rhs.shape[-2])], dtype=object)[:, None]


def solve_unit(matrix, rhs, modulus=None):
    out = rhs.copy()
    for i in range(1, matrix.shape[-1]):
        out[..., i, :] -= (matrix[..., i:i+1, :i] @ out[..., :i, :])[..., 0, :]
        if modulus is not None:
            out[..., i, :] %= modulus
    return out


def mask_protocol(matrix, rhs, modulus, rng):
    """Two online rounds. Sample the joint preprocessed shares in clear."""
    block, columns = rhs.shape
    lower = np.tril(np.ones((block, block), dtype=bool), -1)
    eye = np.eye(block, dtype=object)

    def uniform(shape):
        return np.asarray([rng.randrange(modulus) for _ in range(np.prod(shape))],
                          dtype=object).reshape(shape)

    def split(secret):
        first = uniform(secret.shape)
        return first, (secret - first) % modulus

    mask = uniform((block, block)) * lower  # Strict part of M.
    mask_a = uniform((block, block)) * lower
    mask_b = uniform((block, columns))
    m, a, b = split(mask), split(matrix - eye), split(rhs)
    r_a, r_b = split(mask_a), split(mask_b)
    c_a, c_b = split(mask @ mask_a % modulus), split(mask @ mask_b % modulus)
    # Round 1 opens the input minus the right masks. M stays secret.
    d_a = (a[0] - r_a[0] + a[1] - r_a[1]) % modulus
    d_b = (b[0] - r_b[0] + b[1] - r_b[1]) % modulus
    # Round 2 opens U. The masked RHS stays shared.
    u_parts = [(m[i] + a[i] + c_a[i] + m[i] @ d_a) % modulus for i in range(2)]
    b_parts = [(b[i] + c_b[i] + m[i] @ d_b) % modulus for i in range(2)]
    u = (eye + u_parts[0] + u_parts[1]) % modulus
    out = sum(solve_unit(u, part, modulus) for part in b_parts) % modulus
    assert np.array_equal(u, ((eye + mask) @ matrix) % modulus)
    assert np.array_equal(out, solve_unit(matrix, rhs, modulus) % modulus)
    return out


def privacy_checks():
    """Exhaustive b=2, ring sizes 2/4, either corruption, fixed local input."""
    checked = 0
    for modulus in (2, 4):
        entries = range(modulus)
        for party in (0, 1):
            # At b=2, N*A_strict=0. Open the optional dummy-masked A as in
            # the general protocol. Only the first RHS row enters N*B.
            for lower, top, bottom in product(entries, repeat=3):
                real = Counter()
                own_a, own_top, own_bottom = (1 + party) % modulus, 1, party
                # Fix local preprocessing shares m,r_A,r_B,c to arbitrary
                # constants. Their joint law is uniform before conditioning.
                own_m, own_ra, own_rb, own_c = party, 1, party, 1
                for mask, ra, rb, rb_unused in product(entries, repeat=4):
                    da, db, unused = ((lower - ra) % modulus, (top - rb) % modulus,
                                      (bottom - rb_unused) % modulus)
                    u = (lower + mask) % modulus
                    own_u = (own_a + own_m) % modulus
                    # Conditioned on the corrupt party's local shares and
                    # input, its sent shares and output are deterministic.
                    peer_u = (u - own_u) % modulus
                    out = (own_bottom + own_c + own_m * db - u * own_top) % modulus
                    real[da, db, unused, peer_u, own_top, out] += 1
                ideal = Counter()
                for da, db, unused, peer_u in product(entries, repeat=4):
                    u = (peer_u + own_a + own_m) % modulus
                    out = (own_bottom + own_c + own_m * db - u * own_top) % modulus
                    ideal[da, db, unused, peer_u, own_top, out] += 1
                assert real == ideal
                checked += 1
    return checked


def ring_checks():
    rng = Random(820949)
    checked = 0
    for block, frac in product((4, 8, 16, 32), (8, 10, 12, 16)):
        scale = 1 << frac
        lower = np.zeros((block, block), dtype=object)
        for i in range(block):
            lower[i, :i] = [rng.randint(-scale, scale) for _ in range(i)]
        rhs = np.asarray([[rng.randint(-2 * scale, 2 * scale) for _ in range(3)]
                          for _ in range(block)], dtype=object)
        matrix, rhs_scaled = lifted_matrix(lower, frac), lifted_rhs(rhs, frac)
        reference = solve_unit(matrix, rhs_scaled)
        width = block * frac + block + 3
        modular = mask_protocol(matrix, rhs_scaled, 1 << width, rng)
        assert np.array_equal(signed(modular, 1 << width), reference)
        exact = []
        for i in range(block):
            exact.append([Fraction(int(rhs[i, j]), scale) - sum(
                Fraction(int(lower[i, k]), scale) * exact[k][j] for k in range(i))
                for j in range(rhs.shape[-1])])
            assert all(Fraction(int(reference[i, j]), scale ** (i + 1)) == exact[i][j]
                       for j in range(rhs.shape[-1]))
        prime = (1 << 61) - 1
        inverse_scale = pow(scale, -1, prime)
        field_matrix = np.eye(block, dtype=object) + lower * inverse_scale % prime
        field_residue = mask_protocol(field_matrix, rhs * inverse_scale, prime, rng)
        for i in range(block):
            assert np.array_equal(field_residue[i] * pow(scale, i + 1, prime) % prime,
                                  reference[i] % prime)
        # A realizable normalized-key chain. Adjacent dot=1/2, other dots=0,
        # beta=alpha=1-1/Q. The quantized subdiagonal is odd.
        chain = np.zeros_like(lower)
        chain[np.arange(1, block), np.arange(block - 1)] = scale // 2 - 1
        chain_rhs = np.zeros_like(rhs)
        chain_rhs[0, 0] = scale - 1
        last = int(solve_unit(lifted_matrix(chain, frac), lifted_rhs(chain_rhs, frac))[-1, 0])
        assert last % 2 and Fraction(last, scale ** block).denominator == scale ** block
        # Full denominator plus a large numerator: repeated equal (unit)
        # keys, beta=(Q-1)/Q, alpha=1, constant v=1. x_i=beta/Q**i.
        # Adding an integer component at the last input yields a z near Q**b.
        dense = np.tril(np.full_like(lower, scale - 1), -1)
        dense_rhs = np.full_like(rhs, scale - 1)
        dense_rhs[-1, 0] += scale - 1
        big = int(solve_unit(lifted_matrix(dense, frac), lifted_rhs(dense_rhs, frac))[-1, 0])
        assert big % 2 and big.bit_length() + 1 == block * frac + 1
        checked += 1

    prime = (1 << 61) - 1
    residue = pow(1 << 16, -1, prime)
    assert signed(residue, prime) != 1
    # For a 4-row f=16 solve, even the same denominator has ambiguous
    # centered decoding: distinct bounded dyadics differ by p/Q**4.
    scale = 1 << 16
    chain = np.diag(np.asarray([-1, -1, -1], dtype=object), -1)
    digits = np.asarray([[(prime // scale**i) % scale] for i in range(4)], dtype=object)
    solution = solve_unit(lifted_matrix(chain, 16), lifted_rhs(digits, 16))
    assert solution[-1, 0] == prime and solution[-1, 0] % prime == 0
    assert rounded(solution[-1, 0], scale**3) != 0
    return checked


class Fixed:
    """Signed ring semantics with exact fallback and observed wrap counts."""

    def __init__(self, frac):
        self.frac = frac
        self.scale = 1 << frac
        self.modulus = 1 << 64
        self.limit = (1 << 63) - 1
        self.total = 0
        self.wraps = 0

    def encode(self, array):
        return np.floor(array * self.scale + 0.5).astype(np.int64)

    @staticmethod
    def magnitude(array):
        return max(abs(int(array.min())), abs(int(array.max()))) if array.size else 0

    def narrow(self, array, safe):
        array = np.asarray(array)
        self.total += array.size
        if safe:
            return array.astype(np.int64, copy=False)
        self.wraps += int(np.count_nonzero((array < -self.limit - 1) | (array > self.limit)))
        return np.asarray(signed(array, self.modulus), dtype=np.int64)

    def rescale(self, array, bound):
        half = self.scale // 2
        safe = bound + half <= self.limit
        numerator = self.narrow(array, bound <= self.limit)
        if not safe:
            numerator = numerator.astype(object)
        return self.narrow(numerator + half, safe) // self.scale

    def mul(self, left, right):
        bound = self.magnitude(left) * self.magnitude(right)
        if bound > self.limit:
            left = int(left) if np.ndim(left) == 0 else left.astype(object)
            right = int(right) if np.ndim(right) == 0 else right.astype(object)
        return self.rescale(left * right, bound)

    def mat(self, left, right):
        bound = self.magnitude(left) * self.magnitude(right) * left.shape[-1]
        if bound > self.limit:
            left, right = left.astype(object), right.astype(object)
        return self.rescale(left @ right, bound)

    def add(self, left, right, sign=1):
        safe = self.magnitude(left) + self.magnitude(right) <= self.limit
        if not safe:
            left, right = left.astype(object), right.astype(object)
        return self.narrow(left + sign * right, safe)


def floating(sequence, initial=None):
    alpha, beta, key, query, value = sequence
    state = np.zeros((key.shape[-1], value.shape[-1])) if initial is None else initial.copy()
    output = np.empty_like(value)
    for i in range(len(alpha)):
        state *= alpha[i]
        prediction = np.einsum("i,ij->j", key[i], state)
        state += np.outer(key[i], beta[i] * (value[i] - prediction))
        output[i] = np.einsum("i,ij->j", query[i], state)
    return output


def sequential(sequence, fx):
    alpha, beta, key, query, value = sequence
    state = np.zeros((key.shape[-1], value.shape[-1]), dtype=np.int64)
    output = np.empty_like(value)
    for i in range(len(alpha)):
        state = fx.mul(state, alpha[i])
        change = fx.mul(beta[i], fx.add(value[i], fx.mat(key[i], state), -1))
        state = fx.add(state, fx.mul(key[i, :, None], change[None, :]))
        output[i] = fx.mat(query[i], state)
    return output


def intervals(alpha, fx):
    """All local intervals by balanced binary splitting, including empty."""
    chunks, block = alpha.shape
    products = [np.full((chunks, block + 1), fx.scale, dtype=np.int64), alpha]
    for length in range(2, block + 1):
        half = length // 2
        count = block - length + 1
        products.append(fx.mul(products[half][:, :count],
                               products[length - half][:, half:half+count]))
    return np.stack([np.column_stack([products[i-j][:, j] if j <= i else
                                      np.zeros(chunks, dtype=np.int64)
                                      for j in range(1, block+1)])
                     for i in range(1, block+1)], axis=1), np.column_stack(
                         [products[i][:, 0] for i in range(1, block+1)])


def prepare(sequence, block, fx):
    alpha, beta, key, query, value = sequence
    key, query, value = (x.reshape(-1, block, x.shape[-1]) for x in (key, query, value))
    decay, prefix = intervals(alpha.reshape(-1, block), fx)
    beta = beta.reshape(-1, block, 1)
    kt = key.swapaxes(-1, -2)
    lower = np.tril(fx.mul(fx.mul(fx.mat(key, kt), decay), beta), -1)
    rhs = np.concatenate((fx.mul(beta, value), fx.mul(fx.mul(beta, prefix[..., None]), key)),
                         axis=-1)
    right = fx.mul(kt, decay[:, -1:, :])
    left_query = fx.mul(prefix[..., None], query)
    readout = fx.mul(decay, fx.mat(query, kt))
    return lower, rhs, right, left_query, readout, prefix[:, -1]


def inverse_rounded(lower, fx):
    """Recursive 2x2 block inverse: off-diagonal block is -D^-1 C A^-1."""
    n = lower.shape[-1]
    if n == 1:
        return np.full_like(lower, fx.scale)
    m = n // 2
    a = inverse_rounded(lower[..., :m, :m], fx)
    d = inverse_rounded(lower[..., m:, m:], fx)
    c = -fx.mat(d, fx.mat(lower[..., m:, :m], a))
    return np.concatenate((np.concatenate((a, np.zeros_like(c)), axis=-1),
                           np.concatenate((c, d), axis=-1)), axis=-2)


def solve_rounded(lower, rhs, fx):
    """One rounded dot product per row, a second strong 64-bit baseline."""
    out = rhs.copy()
    for i in range(1, lower.shape[-1]):
        out[..., i, :] = fx.add(rhs[..., i, :],
                               fx.mat(lower[..., i:i+1, :i], out[..., :i, :])[..., 0, :], -1)
    return out


@dataclass
class Affine:
    gamma: np.ndarray
    left: np.ndarray
    right: np.ndarray
    bias: np.ndarray

    def apply(self, state, fx):
        if self.right is None:
            return fx.add(fx.mat(self.left, state), self.bias)
        return fx.add(fx.add(fx.mul(self.gamma, state),
                             fx.mat(self.left, fx.mat(self.right, state))), self.bias)

    def dense(self, fx):
        if self.right is None:
            return self.left
        identity = np.eye(self.left.shape[0], dtype=np.int64) * self.gamma
        return fx.add(identity, fx.mat(self.left, self.right))


def compose(left, right, fx):
    """Chronological composition: right(left(S))."""
    dimension = left.left.shape[0]
    bias = right.apply(left.bias, fx)
    if (left.right is None or right.right is None
            or left.left.shape[-1] + right.left.shape[-1] >= dimension):
        return Affine(None, fx.mat(right.dense(fx), left.dense(fx)), None, bias)
    left_factor = fx.add(fx.mul(right.gamma, left.left),
                         fx.mat(right.left, fx.mat(right.right, left.left)))
    return Affine(fx.mul(left.gamma, right.gamma),
                  np.concatenate((left_factor, fx.mul(left.gamma, right.left)), axis=-1),
                  np.concatenate((left.right, right.right), axis=0), bias)


def carry_inputs(leaves, initial, plan, fx):
    if plan == "serial":
        states = []
        for leaf in leaves:
            states.append(initial)
            initial = leaf.apply(initial, fx)
        return np.stack(states)

    def build(group):
        if len(group) == 1:
            return (group[0],)
        mid = len(group) // 2
        left, right = build(group[:mid]), build(group[mid:])
        return compose(left[0], right[0], fx), left, right

    def descend(node, state):
        if len(node) == 1:
            states.append(state)
        else:
            descend(node[1], state)
            descend(node[2], node[1][0].apply(state, fx))

    groups = len(leaves) if plan == "tree" else 1 << int(plan[-1])
    states = []
    for i in range(0, len(leaves), groups):
        root = build(leaves[i:i+groups])
        descend(root, initial)
        if i + groups < len(leaves):
            initial = root[0].apply(initial, fx)
    return np.stack(states)


def read_wy(prepared, solved, fx, plan):
    _, _, right, left_query, readout, gamma = prepared
    dim, values = right.shape[-2], solved.shape[-1] - right.shape[-2]
    y, w = solved[..., :values], solved[..., values:]
    biases = fx.mat(right, y)
    leaves = [Affine(g, -r, m, p) for g, r, m, p in zip(gamma, right, w, biases)]
    initial = np.zeros((dim, values), dtype=np.int64)
    state = carry_inputs(leaves, initial, plan, fx)
    innovation = fx.add(y, fx.mat(w, state), -1)
    result = fx.add(fx.mat(left_query, state), fx.mat(readout, innovation))
    return result.reshape(-1, values)


def stress_input(length, seed, mode):
    rng = np.random.default_rng(seed + 100 * length)
    key, query, value = (rng.standard_normal((length, DIM)) for _ in range(3))
    if mode == 1:
        key[1::4] = key[::4]            # Exact repeat.
        key[2::4] = -key[::4]           # Antipodal key.
    if mode == 2:
        key = key * 0.06 + rng.standard_normal(DIM)
        key[1::2] = key[::2]            # Correlated directions, harder L.
    key /= np.linalg.norm(key, axis=1, keepdims=True)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    alpha = rng.uniform(0.95, 0.999, length)
    if mode:
        alpha[[0, 7, 8, 15, 16, 31, 32, -1]] = 0
        alpha[47::97] = 0
        alpha[9::11] = 1 - 2 ** -12
    beta = rng.uniform(0.01, 0.99, length)
    if mode == 2:
        beta[::4] = 0.995
    return alpha, beta, key, query, value


def exact_diagnostics(lower, rhs, frac, rng):
    matrix, scaled = lifted_matrix(lower, frac), lifted_rhs(rhs, frac)
    integer = solve_unit(matrix, scaled)
    report = {}
    widths = {61, 64, 128, lower.shape[-1] * frac + lower.shape[-1] + 3}
    if lower.shape[-1] == 16 and frac == 16:
        widths.add(264)
    for width in sorted(widths):
        modulus = (1 << 61) - 1 if width == 61 else 1 << width
        decoded = signed(integer % modulus, modulus)
        report[width] = (int(np.count_nonzero(decoded != integer)), integer.size)
    # A complete two-party masked replay on one public shape per run.
    width = lower.shape[-1] * frac + lower.shape[-1] + 3
    chunk = rng.randrange(len(rhs))
    masked = mask_protocol(matrix[chunk], scaled[chunk], 1 << width, rng)
    assert np.array_equal(signed(masked, 1 << width), integer[chunk])
    assert report[width][0] == 0
    divisors = np.asarray([1 << (frac * i) for i in range(lower.shape[-1])],
                          dtype=object)[:, None]
    solution = np.asarray(rounded(integer, divisors), dtype=np.int64)
    maximum_bits = max(int(abs(x)).bit_length() + 1 for x in integer.flat)
    return solution, report, maximum_bits


def stress():
    samples, wraps, widths = defaultdict(list), defaultdict(lambda: [0, 0]), {}
    rng = Random(212345)

    def record(key, out, reference, counters):
        errors = np.linalg.norm(out - reference, axis=1) / np.linalg.norm(reference, axis=1)
        assert np.isfinite(errors).all()
        samples[key].append(errors)
        wraps[key][0] += counters[0]
        wraps[key][1] += counters[1]

    for length, (mode, seed) in product(LENGTHS, enumerate(SEEDS)):
        data = stress_input(length, seed, mode)
        reference = floating(data)
        for frac in (8, 10, 12, 14, 16):
            fx = Fixed(frac)
            encoded = tuple(fx.encode(x) for x in data)
            out = sequential(encoded, fx) / fx.scale
            record((length, 0, frac, "seq"), out, reference, (fx.wraps, fx.total))
            for block in ((4, 8, 16, 32) if frac in (12, 16) else (4, 8, 16)):
                fx = Fixed(frac)
                prepared = prepare(encoded, block, fx)
                lower, rhs = prepared[:2]
                prep_counts = fx.wraps, fx.total
                exact, overflow, bits = exact_diagnostics(lower, rhs, frac, rng)
                width_key = length, block, frac
                if width_key not in widths:
                    widths[width_key] = [0, defaultdict(lambda: [0, 0])]
                summaries = widths[width_key]
                summaries[0] = max(summaries[0], bits)
                for width, (num, den) in overflow.items():
                    summaries[1][width][0] += num
                    summaries[1][width][1] += den

                def evaluate(solution, name, plan, solve_counts):
                    runner = Fixed(frac)
                    result = read_wy(prepared, solution, runner, plan) / runner.scale
                    stats = (solve_counts[0] + runner.wraps, solve_counts[1] + runner.total)
                    record((length, block, frac, name), result, reference, stats)

                rounded_fx = Fixed(frac)
                inverse = inverse_rounded(lower, rounded_fx)
                recursive = rounded_fx.mat(inverse, rhs)
                recursive_counts = (prep_counts[0] + rounded_fx.wraps,
                                    prep_counts[1] + rounded_fx.total)
                evaluate(recursive, "recursive", "serial", recursive_counts)
                for plan in CARRIES[1:]:
                    evaluate(recursive, "recursive-" + plan, plan, recursive_counts)
                substitution = Fixed(frac)
                triangular = solve_rounded(lower, rhs, substitution)
                evaluate(triangular, "backsub", "serial",
                         (prep_counts[0] + substitution.wraps,
                          prep_counts[1] + substitution.total))
                series = Fixed(frac)
                term, approximate = rhs, rhs
                for _ in range(min(3, block - 1)):
                    term = -series.mat(lower, term)
                    approximate = series.add(approximate, term)
                evaluate(approximate, "neumann4", "serial",
                         (prep_counts[0] + series.wraps, prep_counts[1] + series.total))
                for plan in CARRIES:
                    evaluate(exact, plan, plan, (prep_counts[0], prep_counts[1] + rhs.size))
    return samples, wraps, widths


@dataclass(frozen=True)
class Cost:
    online: int = 0       # Packed bits, sum of sends by the two parties.
    offline: int = 0      # Dealer-free OT-based generation, both parties.
    tape: int = 0         # Logical bit size of both additive-share tapes.
    rounds: int = 0

    def __add__(self, other):
        return Cost(self.online + other.online, self.offline + other.offline,
                    self.tape + other.tape, self.rounds + other.rounds)

    def repeat(self, n):
        return Cost(self.online * n, self.offline * n, self.tape * n, self.rounds * n)


def parallel(*items):
    return Cost(sum(x.online for x in items), sum(x.offline for x in items),
                sum(x.tape for x in items), max((x.rounds for x in items), default=0))


def batched(cost, count):
    if not count:
        return Cost()
    return Cost(cost.online * count, cost.offline * count, cost.tape * count, cost.rounds)


def aproduct(left, right, outputs, terms, width=64):
    """One Beaver bilinear evaluation with vector-OT preprocessing."""
    return Cost(2 * width * (left + right),
                2 * width * (128 * min(left, right) + 2 * width * terms),
                2 * width * (left + right + outputs), int(bool(terms)))


def bool_ands(count, depth):
    return Cost(4 * count, 2 * (128 + 2) * count, 6 * count, depth)


def conversion(count, source, target, shift=0):
    """Exact signed ring conversion (with an optional half-up right shift)."""
    if count == 0 or (shift == 0 and target <= source):
        return Cost()
    stride = 1
    gates, depth = source, 1
    while stride < source:
        gates += 2 * (source - stride)
        depth += 1
        stride *= 2
    bits = min(source - shift, target) * count
    # Distinct daBits from local random bit shares and one chosen OT each.
    dabits = Cost(2 * bits, (128 + 2 * target) * bits, 2 * (target + 1) * bits, 1)
    return bool_ands(count * gates, depth) + dabits


def fixed_product(left, right, outputs, terms, frac=16):
    return aproduct(left, right, outputs, terms) + conversion(outputs, 64, 64, frac)


def mm(rows, dim, cols, frac=16):
    return fixed_product(rows * dim, dim * cols, rows * cols, rows * dim * cols, frac)


def element(count, frac=16, left=None, right=None):
    return fixed_product(count if left is None else left, count if right is None else right,
                         count, count, frac)


def public_scale(count, frac):
    return conversion(count, 64, 64, frac)


def polynomial(count, frac, degree=7):
    # Horner: a public scale on the degree-1 term, then degree-1 products.
    return public_scale(count, frac) + element(count, frac).repeat(degree - 1)


def squares(count, groups, frac):
    # One cross term between the two shares, doubled locally.
    k = 64
    cost = Cost(2 * k * count, k * count * (128 + 2 * k),
                2 * k * (count + groups), 1)
    return cost + conversion(groups, 64, 64, frac)


def inverse_root(count, frac, steps=4):
    # Newton y <- y*(3-x*y*y)/2, including the division by two.
    return (squares(count, count, frac) + element(count, frac).repeat(2)
            + conversion(count, 64, 64, 1)).repeat(steps)


def projected(T, h, model_dim, frac, softmax=False):
    qkv = 3 * h * DIM
    columns = qkv if softmax else qkv + h * DIM + 2 * h
    project = mm(T, model_dim, columns, frac)
    if softmax:
        return project
    active_taps = (4 * T - 6) * qkv
    conv = fixed_product(T * qkv, 4 * qkv, T * qkv, active_taps, frac)
    silu = polynomial(T * qkv, frac) + element(T * qkv, frac)
    normalize = (squares(2 * T * h * DIM, 2 * T * h, frac)
                 + inverse_root(2 * T * h, frac)
                 + element(2 * T * h * DIM, frac, 2 * T * h, 2 * T * h * DIM))
    # beta = sigmoid; alpha = exp(-exp(A_log)*softplus(a+dt_bias)).
    # exp(A_log) is precomputed by the model owner.
    decay = polynomial(T * h, frac) + element(T * h, frac, h, T * h) + polynomial(T * h, frac)
    return project + parallel(conv + silu + normalize + public_scale(T * h * DIM, frac),
                              decay, polynomial(T * h, frac))


def output_projection(T, h, model_dim, frac, softmax=False):
    channels = T * h * DIM
    output = mm(T, h * DIM, model_dim, frac)
    if softmax:
        return output
    norm = (squares(channels, T * h, frac)
            + public_scale(T * h, frac) + inverse_root(T * h, frac)
            + element(channels, frac, channels, T * h))
    gate = polynomial(channels, frac) + element(channels, frac)
    gain = element(channels, frac, h * DIM, channels)
    return parallel(norm + gain, gate) + element(channels, frac) + output


def softmax_core(T, h, frac):
    pairs = T * (T + 1) // 2
    scores = fixed_product(T * DIM, T * DIM, pairs, pairs * DIM, frac)
    scores += public_scale(pairs, frac)  # 1/sqrt(DIM)
    normalize = (polynomial(pairs, frac) + element(T, frac).repeat(12)
                 + element(pairs, frac, pairs, T))
    weighted = fixed_product(pairs, T * DIM, T * DIM, pairs * DIM, frac)
    return batched(scores + normalize + weighted, h)


def sequential_core(T, h, frac):
    decay = element(DIM * DIM, frac, 1, DIM * DIM)
    predict = mm(1, DIM, DIM, frac)
    update = element(DIM, frac, 1, DIM) + mm(DIM, 1, DIM, frac)
    # S_0=0. Its beta*v and outer product can be prepared in parallel.
    recurrent = decay + predict + update
    readout = mm(1, DIM, DIM, frac)
    state = batched(recurrent.repeat(T - 1) + update, h)
    observe = batched(readout, T * h)
    return Cost(state.online + observe.online, state.offline + observe.offline,
                state.tape + observe.tape, state.rounds + observe.rounds)


def chunk_construction(block, frac):
    d = DIM
    strict = block * (block - 1) // 2
    causal = strict + block
    intervals_cost = Cost()
    for level in range(1, block.bit_length()):
        lengths = range(2 ** (level - 1) + 1, min(block, 2 ** level) + 1)
        count = sum(block - k + 1 for k in lengths)
        intervals_cost += element(count, frac)
    kg = fixed_product(block * d, block * d, strict, strict * d, frac)
    qg = fixed_product(block * d, block * d, causal, causal * d, frac)
    lower = parallel(kg, intervals_cost) + element(strict, frac) + element(
        strict, frac, strict, block - 1)
    right = element((block - 1) * d, frac, (block - 1) * d, block - 1)
    left_query = element(block * d, frac, block, block * d)
    ungated = element(block * d, frac, block, block * d)
    key_rhs = element(block, frac) + element(block * d, frac, block, block * d)
    rhs = parallel(ungated, intervals_cost + key_rhs)
    # Interval products computed once, their causal depth appears on all paths.
    extra = parallel(lower, rhs, parallel(qg, intervals_cost) + element(strict, frac),
                     intervals_cost + right, intervals_cost + left_query)
    return Cost(extra.online - 4 * intervals_cost.online,
                extra.offline - 4 * intervals_cost.offline,
                extra.tape - 4 * intervals_cost.tape, extra.rounds)


def narrow_triangular(block, frac):
    inverse = Cost()
    size = 1
    while size < block:
        inverse += batched(mm(size, size, size, frac).repeat(2), block // (2 * size))
        size *= 2
    return inverse + mm(block, block, 2 * DIM, frac)


def wide_triangular(block, frac, width):
    strict, columns = block * (block - 1) // 2, 2 * DIM
    right_size = strict + block * columns
    c_size = (block - 1) * (block - 2) // 2 + (block - 1) * columns
    terms = block * (block - 1) * (block - 2) // 6 + strict * columns
    lift = conversion(right_size, 64, width)
    # The preprocessing left matrix N=M-I is also the secret group mask.
    offline = aproduct(strict, right_size, c_size, terms, width)
    mask = Cost(2 * width * (right_size + strict), offline.offline, offline.tape, 2)
    truncate = parallel(*(conversion(columns, width, 64, i * frac) for i in range(block)))
    return lift, mask, truncate


def apply_cost(rank, frac):
    d = DIM
    if rank == d:
        return mm(d, d, d, frac)
    scalar = element(d * d, frac, 1, d * d)
    return parallel(mm(rank, d, d, frac), scalar) + mm(d, rank, d, frac)


def merge_cost(left, right, frac):
    d = DIM
    bias = apply_cost(right, frac)
    rank = min(left + right, d)
    if rank == d:
        materialize = parallel(*(mm(d, r, d, frac) for r in (left, right) if r < d))
        return rank, parallel(bias, materialize + mm(d, d, d, frac))
    factor = mm(right, d, left, frac) + mm(d, right, left, frac)
    scalar = parallel(element(d * left, frac, 1, d * left),
                      element(d * right, frac, 1, d * right), element(1, frac))
    return rank, parallel(bias, scalar, factor)


def carry_cost(chunks, block, frac, plan):
    """Compute work and critical path for affine prefix states."""
    leaf_bias = batched(mm(DIM, block, DIM, frac), chunks - 1)
    if plan == "serial":
        # First chunk takes zero, second receives the first bias. Last
        # boundary state has no consumer. W*S from carry feeds readout.
        update = apply_cost(block, frac).repeat(chunks - 2)
        remaining_ws = mm(block, DIM, DIM, frac)  # Last chunk readout.
        chain = update + remaining_ws
        return Cost(leaf_bias.online + chain.online, leaf_bias.offline + chain.offline,
                    leaf_bias.tape + chain.tape, leaf_bias.rounds + chain.rounds)

    groupsize = chunks if plan == "tree" else min(chunks, 1 << int(plan[-1]))
    groups = chunks // groupsize
    up, down, rank = Cost(), Cost(), block
    at_level = chunks
    while at_level > groups:
        # All nodes have a public rank cap. Build one summary per segment.
        new_rank, merge = merge_cost(rank, rank, frac)
        up += batched(merge, at_level // 2)
        down += batched(apply_cost(rank, frac), at_level // 2)
        rank, at_level = new_rank, at_level // 2
    boundary = apply_cost(rank, frac).repeat(max(0, groups - 2))
    ws = batched(mm(block, DIM, DIM, frac), chunks - 1)
    # Cost the fixed, conservative breadth-first up/down schedule.
    return batched(mm(DIM, block, DIM, frac), chunks) + up + boundary + down + ws


def readout_cost(chunks, block, frac):
    local = mm(block, block, DIM, frac)
    cross = mm(block, DIM, DIM, frac)
    return batched(local, chunks) + Cost(
        cross.online * (chunks - 1), cross.offline * (chunks - 1),
        cross.tape * (chunks - 1), 0)  # Parallel with local readout.


def mixer(T, method, block, frac, width, plan, heads=16, model_dim=1024):
    stages = {"投影/卷积/门/L2": projected(T, heads, model_dim, frac, method == "softmax")}
    if method == "softmax":
        stages["因果点积/softmax/值聚合"] = softmax_core(T, heads, frac)
    elif method == "seq":
        stages["逐步更新/读出"] = sequential_core(T, heads, frac)
    else:
        chunks = T // block
        stages["区间积/L/B/读出因子"] = batched(chunk_construction(block, frac), heads * chunks)
        if method == "rounded":
            stages["递归逆/RHS乘积"] = batched(narrow_triangular(block, frac), chunks * heads)
        else:
            lifted = wide_triangular(block, frac, width)
            for label, cost in zip(("有符号提升", "群掩码求解", "求解舍入/降环"), lifted):
                stages[label] = batched(cost, heads * chunks)
        stages["跨块传播"] = batched(carry_cost(chunks, block, frac, plan), heads)
        stages["块内读出"] = batched(readout_cost(chunks, block, frac), heads)
    stages["输出归一化/门/投影"] = output_projection(T, heads, model_dim, frac, method == "softmax")
    return stages, sum(stages.values(), Cost())


def latency(cost, gbps, rtt_ms, offline=False):
    bits = cost.online + (cost.offline if offline else 0)
    return cost.rounds * rtt_ms / 1000 + bits / (gbps * 1e9)


def quantiles(series):
    return 100 * np.percentile(np.concatenate(series), [50, 95, 99, 100])


def cost_rows():
    for T in (2048, 8192):
        for f in (8, 10, 12, 14, 16):
            yield T, "seq", 0, f, 64, "-", mixer(T, "seq", 0, f, 64, "-")
        yield T, "softmax", 0, 16, 64, "-", mixer(T, "softmax", 0, 16, 64, "-")
        for block, f in product((4, 8, 16, 32), (8, 10, 12, 14, 16)):
            if block == 32 and f not in (12, 16):
                continue
            for plan in CARRIES:
                yield (T, "rounded", block, f, 64, plan,
                       mixer(T, "rounded", block, f, 64, plan))
            if block == 32 or (block in (4, 8) and f == 16):
                continue
            width = {4: 64, 8: 128, 16: 280}[block]
            assert block * f + block + 3 <= width
            for plan in CARRIES:
                yield T, "wide", block, f, width, plan, mixer(T, "wide", block, f, width, plan)
            # Smaller transport when the generic coefficient bound already fits.
            tight = (264 if block == 16 and f == 16 else
                     8 * ceil((block * f + block + 3) / 8))
            if tight < width:
                for plan in CARRIES:
                    yield T, "wide", block, f, tight, plan, mixer(T, "wide", block, f, tight, plan)


def error_key(row, length):
    _, name, block, frac, _, plan, _ = row
    metric = "seq" if name == "seq" else (plan if name == "wide" else
             {"serial": "recursive", "tree": "recursive-tree",
              "hybrid2": "recursive-hybrid2", "hybrid3": "recursive-hybrid3"}[plan])
    return length, block, frac, metric


def accuracy(row, samples):
    if row[1] == "softmax":
        return None
    keys = [error_key(row, length) for length in LENGTHS]
    if any(key not in samples for key in keys):
        return None
    return max(quantiles(samples[key])[2] for key in keys)


def show_details(samples, wraps, widths, rows):
    print("T,b,f,path,p50%,p95%,p99%,max%,wraps,residues")
    for key in sorted(samples):
        error = quantiles(samples[key])
        print(",".join(map(str, (*key, *(f"{x:.6f}" for x in error), *wraps[key]))))
    print("T,b,f,max signed bits,modulus bits,wrapped numerators,numerators")
    for key, (bits, table) in sorted(widths.items()):
        for width, counts in sorted(table.items()):
            print(",".join(map(str, (*key, bits, width, *counts))))
    print("T,method,b,f,ring,carry,rounds,online_B,offline_OT_B,tape_B,"
          "LAN10_s,LAN1_s,WAN50_s,WAN40_s,worst_T_P99%")
    for row in rows:
        T, method, block, frac, width, plan, (_, total) = row
        print(",".join(map(str, (T, method, block, frac, width, plan, total.rounds,
                                (total.online + 7) // 8, (total.offline + 7) // 8,
                                (total.tape + 7) // 8,
                                *(f"{latency(total, *link):.6f}" for link in LINKS),
                                accuracy(row, samples)))))
    print("T,method,b,f,ring,carry,stage,rounds,online_bits,offline_OT_bits,tape_bits")
    for row in rows:
        for name, cost in row[-1][0].items():
            print(",".join(map(str, (*row[:6], name, cost.rounds, cost.online,
                                    cost.offline, cost.tape))))


def summary(samples, wraps, widths, rows, check_counts):
    rational, rings, sim = check_counts
    print(f"精确检查通过，Fraction 重置等价 {rational} 例，宽环/素域 {rings} 组，"
          f"单腐化分布 {sim} 组。")
    for frac in (12, 16):
        for path in ("seq", "recursive", "backsub", "tree", "neumann4"):
            keys = [key for key in samples if key[2] == frac and key[3] == path]
            p99 = max(quantiles(samples[key])[2] for key in keys)
            overflow = sum(wraps[key][0] for key in keys)
            print(f"f={frac:2d} {path:9s} 最差分组 P99={p99:.4f}%，窄环回绕 {overflow}。")
    for block in (4, 8, 16, 32):
        key = (2048, block, 16)
        peak, stats = widths[key]
        print(f"T=2048, b={block:2d}, f=16，最大精确分子 {peak} bit，"
              f"64/128 bit 回绕 {stats[64][0]/stats[64][1]:.2%}/"
              f"{stats[128][0]/stats[128][1]:.2%}。")
    for T in (2048, 8192):
        chosen = [r for r in rows if r[0] == T]
        bases = [r for r in chosen if r[1] == "softmax" or
                 (r[1] != "wide" and accuracy(r, samples) is not None and accuracy(r, samples) <= 1)]
        candidates = [r for r in chosen if r[1] == "wide" and accuracy(r, samples) <= 1]
        quickest = min(bases, key=lambda r: latency(r[-1][1], *LINKS[2]))
        leanest = min(bases, key=lambda r: r[-1][1].online + r[-1][1].offline)
        pick = min(candidates, key=lambda r: latency(r[-1][1], *LINKS[2]))
        base_time = latency(quickest[-1][1], *LINKS[2])
        base_bytes = leanest[-1][1].online + leanest[-1][1].offline
        feasible = [r for r in candidates if latency(r[-1][1], *LINKS[2]) * 2 <= base_time
                    and (r[-1][1].online + r[-1][1].offline) * 4 <= base_bytes * 5]
        print(f"T={T}，最快基线 {quickest[1:6]} {base_time:.3f}s，"
              f"最快达精度的宽环 {pick[2:6]} {latency(pick[-1][1], *LINKS[2]):.3f}s。")
        print(f"T={T}，满足误差的宽环参数 {len(candidates)} 组，三项门槛同时达标 {len(feasible)} 组。")
    print("延迟为预处理已就绪的通信投影，误差来自合成的单头序列核心。")


def checkpoint_smoke(snapshot):
    """Optional offline test for a previously downloaded Qwen snapshot."""
    from importlib.util import find_spec
    from pathlib import Path

    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    path = Path(snapshot)
    if not (path / "config.json").is_file():
        raise ValueError("Supply the path to an existing Qwen3.5 checkpoint snapshot.")
    if find_spec("fla") is not None or find_spec("causal_conv1d") is not None:
        raise ValueError("Use a CPU environment without the two fast-kernel packages.")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.float32, local_files_only=True, attn_implementation="eager",
    ).eval()
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    tokens = torch.tensor([[32, 41, 6, 100, 51, 87]], dtype=torch.long)
    with torch.inference_mode():
        prefix = model(input_ids=tokens[:, :-1], use_cache=True)
        decoded = model(input_ids=tokens[:, -1:], past_key_values=prefix.past_key_values,
                        use_cache=True)
        full = model(input_ids=tokens, use_cache=False)
    assert torch.isfinite(prefix.logits).all() and torch.isfinite(decoded.logits).all()
    torch.testing.assert_close(decoded.logits[:, -1], full.logits[:, -1],
                               atol=2e-3, rtol=2e-3)
    print(f"CPU prefill/decode finite and consistent, logits {tuple(full.logits.shape)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="print all numerical and ledger rows")
    parser.add_argument("--checkpoint-cpu", metavar="SNAPSHOT",
                        help="test an existing local Qwen snapshot without downloading")
    args = parser.parse_args()
    if args.checkpoint_cpu:
        checkpoint_smoke(args.checkpoint_cpu)
        return
    arithmetic = Fixed(16)
    assert arithmetic.mul(np.int64(arithmetic.limit), np.asarray([2]))[0] == 0
    assert arithmetic.wraps == 1
    counts = exact_checks(), ring_checks(), privacy_checks()
    samples, wraps, widths = stress()
    rows = list(cost_rows())
    if args.details:
        show_details(samples, wraps, widths, rows)
    else:
        summary(samples, wraps, widths, rows, counts)


if __name__ == "__main__":
    main()
