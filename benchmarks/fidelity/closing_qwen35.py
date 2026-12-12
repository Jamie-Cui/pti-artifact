#!/usr/bin/env python3
"""Offline Qwen3.5 closing replay. Use the staged Day 2 --model-dir and --text-cache,
or give --text-file for local UTF-8 prose. --self-test needs only NumPy.
The real backbone and fast integer path use CPU PyTorch. Python integers handle
exceptional ranges. No Transformers, custom kernels, downloads or model caches.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
import probe_qwen35 as day1

torch = day1.torch
MODES = ("wy_serial", "wy_fused_serial", "wy_hybrid3", "wy_fused_hybrid3")
BLOCK, FRAC = 128, 16
ONE = 1 << FRAC
LIMIT = 1 << 63
LENGTHS = (512, 2048, 8192)


def size(x):
    return math.prod(x.shape)


def magnitude(x):
    return max(abs(int(x.min())), abs(int(x.max())))


def wide(x):
    return np.asarray(x).astype(object, copy=False)


def iswide(x):
    return isinstance(x, np.ndarray) and x.dtype == object


class Peaks:
    def __init__(self):
        self.nodes = {}
        self.decay_counts = {}

    def count_decays(self, alpha, intervals, length):
        # Restrict all denominators to live positions. Exclude span one in the
        # interval count, where zeros would simply duplicate input gate zeros.
        a, d = np.asarray(alpha), np.asarray(intervals)
        b = a.shape[-1]
        for i in range(a.shape[1]):
            n = min(b, length-i*b)
            hi, lo = np.tril_indices(n+1, -2)
            gates = a[:, i, :n] == 0
            prefixes = np.cumsum(gates, axis=1)
            crosses = np.pad(prefixes, ((0,0),(1,0)))
            zero = d[:, i, hi, lo] == 0
            reset = crosses[:, hi] != crosses[:, lo]
            if np.any(reset & ~zero):
                raise ArithmeticError("nonzero interval across an encoded reset")
            for key, value in (("gates", gates.size), ("zero_gates", gates.sum()),
                               ("prefixes", gates.size), ("zero_prefixes", (d[:,i,1:n+1,0] == 0).sum()),
                               ("long_intervals", zero.size), ("zero_long_intervals", zero.sum()),
                               ("zero_with_positive_inputs", (zero & ~reset).sum())):
                self.decay_counts[key] = self.decay_counts.get(key, 0) + int(value)

    def add(self, name, peak, count, wraps=0):
        row = self.nodes.setdefault(name, [0, 0, 0])
        row[0] = max(row[0], int(peak))
        row[1] += int(count)
        row[2] += int(wraps)

    def observe(self, name, x):
        peak = magnitude(x)
        wraps = 0
        if iswide(x) and peak >= LIMIT:
            wraps = np.count_nonzero((x < -LIMIT) | (x >= LIMIT))
        self.add(name, peak, size(x), wraps)
        return x

    def merge(self, other):
        for key, count in other.decay_counts.items():
            self.decay_counts[key] = self.decay_counts.get(key, 0) + count
        for name, counts in other.nodes.items():
            self.add(name, *counts)

    def report(self):
        def describe(row):
            peak, count, wraps = row
            # Preserve the sign even one integer above/below the signed limit.
            bits = None
            if peak:
                bits = (math.log1p((LIMIT - peak) / peak) / math.log(2) if LIMIT//2 <= peak <= 2*LIMIT
                        else 63 - math.log2(peak))
            return dict(max_abs_int=peak, min_bit_headroom=bits,
                        total_checked_elements=count, total_wraps=wraps)

        rows = list(self.nodes.values())
        return {"global": describe((max(x[0] for x in rows), sum(x[1] for x in rows),
                                    sum(x[2] for x in rows))),
                "decay_counts": dict(self.decay_counts),
                "nodes": {k: describe(v) for k, v in sorted(self.nodes.items())}}


class Ring:
    """Each gate sees signed representatives. Track mathematical values before narrowing.
    Dot term/prefix nodes include the last term/prefix. Raw, biased and ARS output
    are separate observed tensors. Counts are observations across these named nodes.
    """
    def __init__(self, peaks, use_torch):
        self.peaks = peaks
        self.xp = torch if use_torch else np
        self.torch = use_torch
        self.note = peaks.observe

    def i64(self, x):
        if self.torch:
            return torch.as_tensor(x, dtype=torch.int64)
        return np.asarray(x, dtype=np.int64)

    def narrow(self, x):
        if iswide(x):
            x = np.asarray((x + LIMIT) % (2 * LIMIT) - LIMIT, dtype=np.int64)
            return self.i64(x)
        return x

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.xp.int64)

    def cat(self, xs, axis):
        return torch.cat(xs, axis) if self.torch else np.concatenate(xs, axis)

    def encode(self, name, x):
        d = x.double() if self.torch else np.asarray(x, dtype=np.float64)
        v = self.xp.floor(d * ONE + 0.5)
        if not self.xp.isfinite(v).all():
            raise ValueError("Nonfinite input to " + name)
        if float(v.min()) < -LIMIT or float(v.max()) >= LIMIT:
            return self.narrow(self.note(name, np.frompyfunc(int, 1, 1)(np.asarray(v))))
        return self.note(name, self.i64(v))

    def add(self, name, a, b, subtract=False):
        if iswide(a) or iswide(b) or magnitude(a) + magnitude(b) >= LIMIT:
            a, b = wide(a), wide(b)
        return self.narrow(self.note(name, a - b if subtract else a + b))

    def rescale(self, name, raw):
        x = self.narrow(raw)
        if int(x.max()) >= LIMIT - ONE // 2:
            x = wide(x)
        biased = self.narrow(self.note(name + ".biased", x + ONE // 2))
        return self.note(name, biased // ONE)

    def raw_mul(self, name, a, b):
        if magnitude(a) * magnitude(b) >= LIMIT:
            a, b = wide(a), wide(b)
        return self.note(name + ".raw", a * b)

    def mul(self, name, a, b):
        return self.rescale(name, self.raw_mul(name, a, b))

    def raw_dot(self, name, a, b):
        """Exact maxima of individual terms and increasing-k prefixes, including cancellation.
        For a certified binary64-exact dot, (sum |term| + |sum term|)/2 bounds
        every absolute prefix by the larger of the positive and negative masses.
        Only coordinates still capable of exceeding an observed peak need scanning.
        """
        rows, k = a.shape[-2:]
        cols = b.shape[-1]
        shape = (*a.shape[:-1], cols)
        a, b = a.reshape(-1, rows, k), b.reshape(-1, k, cols)
        n = a.shape[0] * rows * cols
        bound = magnitude(a) * magnitude(b) * k
        prefix_key = name + ".prefix"
        if not bound:
            self.peaks.add(name + ".term", 0, n * k)
            self.peaks.add(prefix_key, 0, n * k)
            return self.note(name + ".raw", self.zeros(shape))
        if bound <= 2**53:
            xp = self.xp
            aa, bb = xp.abs(a), xp.abs(b)
            term_peak = int((xp.amax(aa, -2) * xp.amax(bb, -1)).max())
            self.peaks.add(name + ".term", term_peak, n * k)
            def exact_mm(x, y):
                if self.torch:
                    return (x.double() @ y.double()).to(torch.int64)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    z = x.astype(np.float64) @ y.astype(np.float64)
                return z.astype(np.int64)

            raw = exact_mm(a, b)
            peak = magnitude(raw)
            previous = self.peaks.nodes.get(prefix_key, (0,))[0]
            threshold = max(peak, previous)
            if bound > threshold and k > 1:
                envelope = (exact_mm(aa, bb) + xp.abs(raw)) // 2
                candidates = xp.nonzero(envelope > threshold)
                ix = candidates.T if self.torch else np.asarray(candidates)
                for s in range(0, ix.shape[1], max(1, 262144 // k)):
                    h, i, j = ix[:, s:s + max(1, 262144 // k)]
                    partial = xp.cumsum(a[h, i, :] * b[h, :, j], -1)
                    peak = max(peak, magnitude(partial))
            self.peaks.add(prefix_key, peak, n * k)
        else:
            # Unbounded Python integers for every prefix if int64 cannot certify it.
            # Even with several successive wraps, retain the true mathematical peak.
            obj = bound >= LIMIT
            aa = wide(a) if obj else np.asarray(a)
            bb = wide(b) if obj else np.asarray(b)
            raw = np.empty(n, dtype=object if obj else np.int64)
            tile = max(1, 65536 // k)
            for s in range(0, n, tile):
                loc = np.arange(s, min(s + tile, n))
                h, rem = np.divmod(loc, rows * cols)
                i, j = np.divmod(rem, cols)
                terms = self.note(name + ".term", aa[h, i, :] * bb[h, :, j])
                partial = self.note(prefix_key, np.cumsum(terms, axis=-1))
                raw[s:s + len(loc)] = partial[:, -1]
            if not obj:
                raw = self.i64(raw)
        return self.note(name + ".raw", raw.reshape(shape))

    def mat(self, name, a, b):
        return self.rescale(name, self.raw_dot(name, a, b))

    def carry(self, tag, p, u, gamma, state, fused):
        d = self.raw_dot(tag + ".P_U", p, u)
        g = self.raw_mul(tag + ".gamma_S", gamma, state)
        if fused:
            if iswide(d) or iswide(g) or magnitude(d) + magnitude(g) >= LIMIT:
                d, g = wide(d), wide(g)
            name = tag + ".fused_P_U_plus_gamma_S"
            return self.rescale(name, self.note(name + ".raw", d + g))
        return self.add(tag + ".separate_sum", self.rescale(tag + ".P_U", d),
                        self.rescale(tag + ".gamma_S", g))


def inverse(r, lower):
    b = lower.shape[-1]
    tag = f"T_inv.width_{b}"
    if b == 1:
        return r.note(tag, r.xp.full_like(lower, ONE))
    m = b // 2
    a, d = inverse(r, r.xp.stack((lower[..., :m, :m], lower[..., m:, m:])))
    inner = r.mat(tag + ".K_A", lower[..., m:, :m], a)
    cross = r.mat(tag + ".D_KA", d, inner)
    zero = r.xp.zeros_like(cross)
    c = r.add(tag + ".negate", zero, cross, subtract=True)
    return r.note(tag, r.cat((r.cat((a, zero), -1), r.cat((c, d), -1)), -2))


@dataclass
class Affine:
    p: object
    w: object
    gamma: object
    bias: object


def prepare(r, arrays, b, length=None):
    q, k, v, alpha, beta = arrays
    interval = r.zeros((*alpha.shape[:-1], b + 1, b + 1))
    idx = r.i64(np.arange(b + 1))
    interval[..., idx, idx] = ONE
    interval[..., idx[1:], idx[:-1]] = alpha
    span = 1
    while span < b:
        lo, hi = zip(*((i, i + w) for w in range(span + 1, 2 * span + 1)
                       for i in range(b + 1 - w)))
        lo, hi = r.i64(lo), r.i64(hi)
        mid = (lo + hi) // 2
        interval[..., hi, lo] = r.mul(f"interval.span_{span}", interval[..., hi, mid],
                                      interval[..., mid, lo])
        span *= 2
    if length is not None:
        r.peaks.count_decays(alpha, interval, length)
    decay = r.note("interval.D", interval[..., 1:, 1:])
    prefix = r.note("alpha_bar", interval[..., 1:, 0:1])
    beta = beta[..., None]
    kt = k.swapaxes(-2, -1)
    gram = r.mul("decayed_KK", decay, r.mat("KK", k, kt))
    lower = r.note("L_ij", r.xp.tril(r.mul("beta_decayed_KK", beta, gram), -1))
    bv = r.mul("rhs.value", beta, v)
    bk = r.mul("rhs.key", beta, r.mul("alpha_bar_K", prefix, k))
    inv = inverse(r, lower)
    # Column split of the same solve; independent dot products, identical ARS sites.
    y, w = r.mat("Y", inv, bv), r.mat("W", inv, bk)
    keys = r.mul("decayed_keys", decay[..., -1, :, None], k).swapaxes(-2, -1)
    p = r.add("P_thin", r.xp.zeros_like(keys), keys, subtract=True)
    qp = r.mul("Q_p", prefix, q)
    read = r.mul("M", decay, r.mat("QK", q, kt))
    n = w.shape[1]
    bias = r.mat("J", keys[:, :-1], y[:, :-1]) if n > 1 else None
    gamma = r.note("gamma", prefix[..., -1:, :])
    leaves = [Affine(p[:, i], w[:, i], gamma[:, i], bias[:, i] if i + 1 < n else None)
              for i in range(n)]
    return leaves, y, w, qp, read


def apply(r, tag, op, state, fused, projected=None):
    if op.w is None:
        update = r.mat(tag + ".A_S", op.p, state)
    else:
        if projected is None:
            projected = r.mat(tag + ".U", op.w, state)
        update = r.carry(tag, op.p, projected, op.gamma, state, fused)
    return r.add(tag + ".plus_B", update, op.bias)


def dense(r, tag, op):
    if op.w is None:
        return op.p
    a = r.mat(tag + ".P_W", op.p, op.w)
    idx = r.i64(np.arange(a.shape[-1]))
    a[..., idx, idx] = r.add(tag + ".diagonal", a[..., idx, idx], op.gamma[..., 0])
    return r.note(tag + ".A", a)


def hybrid(r, leaves, initial, fused):
    def build(lo, hi, keep):
        if hi - lo == 1:
            return leaves[lo], None, None
        mid = (lo + hi) // 2
        left, right = build(lo, mid, True), build(mid, hi, keep)
        op = None
        if keep:
            tag = f"tree.{lo}_{hi}"
            a, b = left[0], right[0]
            matrix = r.mat(tag + ".A_hi_A_lo", dense(r, tag + ".hi", b), dense(r, tag + ".lo", a))
            bias = apply(r, tag + ".A_hi_B_lo_plus_B_hi", b, a.bias, fused)
            op = Affine(matrix, None, None, bias)
        return op, left, right

    states = []
    def descend(tree, state, zero):
        _, left, right = tree
        if left is None:
            states.append(state)
            return
        descend(left, state, zero)
        tag = f"tree.incoming_{len(states)}"
        after = left[0].bias if zero else apply(r, tag, left[0], state, fused)
        descend(right, after, False)

    state = initial
    for lo in range(0, len(leaves), 8):
        hi = min(lo + 8, len(leaves))
        more = hi < len(leaves)
        tree = build(lo, hi, more)
        descend(tree, state, lo == 0)
        if more:
            state = tree[0].bias if lo == 0 else apply(r, f"tree.exit_{hi}", tree[0], state, fused)
    return states


def fixed(r, inputs, mode, b=BLOCK):
    """Prepared tensors have [heads, time, (channel)] layout; batch size one."""
    h, t, dk = inputs[0].shape
    dv = inputs[2].shape[-1]
    pad = -t % b
    chunks = (t + pad) // b
    arrays = []
    for name, x in zip(("q", "k", "v", "alpha", "beta"), inputs):
        x = r.encode("input." + name, x)
        if pad:
            tail = r.zeros((h, pad, *x.shape[2:]))
            if name == "alpha":
                tail[...] = ONE
            x = r.cat((x, tail), 1)
        arrays.append(x.reshape(h, chunks, b, *x.shape[2:]))
    leaves, y, w, qp, read = prepare(r, arrays, b, t)
    fused = "fused" in mode
    state = r.note("S_initial", r.zeros((h, dk, dv)))
    ws = r.xp.zeros_like(y)
    if mode.endswith("serial"):
        states = [state]
        for i in range(1, chunks):
            leaf = leaves[i - 1]
            state = leaf.bias if i == 1 else apply(r, f"serial.{i-1}", leaf, state, fused, ws[:, i-1])
            states.append(state)
            ws[:, i] = r.mat(f"serial.U_{i}", w[:, i], state)
    else:
        states = hybrid(r, leaves, state, fused)
    states = r.note("S_c", r.xp.stack(states, 1))
    if not mode.endswith("serial") and chunks > 1:
        ws[:, 1:] = r.mat("readout.U", w[:, 1:], states[:, 1:])
    innovation = r.add("U_c_innovation", y, ws, subtract=True)
    out = r.mat("M_U_c", read, innovation)
    if chunks > 1:
        qs = r.mat("Q_S_c", qp[:, 1:], states[:, 1:])
        out[:, 1:] = r.add("readout.sum", out[:, 1:], qs)
    return out.reshape(h, -1, dv)[:, :t]


class Scores:
    """Stream metrics across positions. Natural logs, one equally weighted target per row."""
    def __init__(self):
        self.n = self.n1 = self.n5 = self.elements = 0
        self.diff = self.maxdiff = self.cos = self.base_loss = self.loss = 0.

    def merge(self, other):
        for field in ("n", "n1", "n5", "elements", "diff", "cos", "base_loss", "loss"):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.maxdiff = max(self.maxdiff, other.maxdiff)

    def update(self, ref, actual, target):
        ref, actual = (np.asarray(z, dtype=np.float64) for z in (ref, actual))
        if not (np.isfinite(ref).all() and np.isfinite(actual).all()):
            raise ArithmeticError("Nonfinite logits")
        n = len(target)
        row = np.arange(n)
        def score(z):
            best = z.max(axis=1)
            loss = np.log(np.exp(z - best[:, None]).sum(axis=1)) + (best - z[row, target])
            # Stable token-ID tie break, including ties at the top-five cutoff.
            cut = np.partition(z, -5, axis=1)[:, -5]
            top = []
            for v, threshold in zip(z, cut):
                high = np.flatnonzero(v > threshold)
                top.append(np.concatenate((high, np.flatnonzero(v == threshold)[:5 - high.size])))
            return loss.sum(), z.argmax(axis=1), np.stack(top)

        baseline, a, aa = score(ref)
        tested, b, bb = score(actual)
        self.base_loss += baseline
        self.loss += tested
        self.n1 += int(np.count_nonzero(a == b))
        self.n5 += int((aa[:, :, None] == bb[:, None, :]).any(axis=-1).sum())
        diffs = np.abs(ref - actual)
        self.maxdiff = max(self.maxdiff, float(diffs.max()))
        self.diff += diffs.sum()
        self.elements += diffs.size
        norms = np.linalg.norm(ref, axis=1) * np.linalg.norm(actual, axis=1)
        dots = np.einsum("ij,ij->i", ref, actual)
        cosine = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 0)
        cosine[(norms == 0) & (ref == actual).all(axis=1)] = 1.
        self.cos += np.clip(cosine, -1., 1.).sum()
        self.n += n

    def report(self):
        base, tested = self.base_loss / self.n, self.loss / self.n
        return dict(scored_tokens=self.n, top1_agreement=self.n1 / self.n,
                    top5_overlap_fraction=self.n5 / (5 * self.n),
                    mean_abs_logit_diff=self.diff / self.elements, max_abs_logit_diff=self.maxdiff,
                    mean_logit_cosine=self.cos / self.n, fp32_mean_nll=base, fixed_mean_nll=tested,
                    mean_nll_delta=tested - base, fp32_total_nll=float(self.base_loss),
                    fixed_total_nll=float(self.loss), fp32_ppl=math.exp(base),
                    fixed_ppl=math.exp(tested), ppl_delta=math.exp(tested) - math.exp(base))


def documents(args):
    if args.text_file:
        for path in args.text_file:
            yield path.name, path.read_text(encoding="utf-8")
        return
    from itertools import islice, zip_longest
    rng = random.Random(args.seed)
    pools = []
    for dataset in day1.DATASETS:
        docs = list(islice(day1.cached_text(args.text_cache, dataset), 8192))
        rng.shuffle(docs)
        pools.append(docs)
    for group in zip_longest(*pools):
        for source, doc in zip(day1.DATASETS, group):
            if doc and doc.strip():
                yield source, doc


def passages(args, tokenizer, eos, corpus=None):
    """Disjoint windows of authentic documents, no cycling or filler. Hold out token T+1.
    -1 in the provenance vector marks inserted EOS. Never score an artificial boundary.
    """
    tokens, origins = [], []
    seen, sources = set(), []
    it = iter(documents(args) if corpus is None else corpus)
    for t in args.lengths:
        for seq in range(args.sequences):
            while True:
                while len(tokens) < t + 1:
                    try:
                        source, doc = next(it)
                    except StopIteration as exc:
                        raise ValueError(f"Insufficient distinct local text for T={t}, sequence {seq}") from exc
                    digest = hashlib.sha256(doc.strip().encode()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    ids = tokenizer.encode(doc, add_special_tokens=False).ids
                    if len(ids) < 2:
                        continue
                    origins.extend([len(sources)] * len(ids) + [-1])
                    sources.append((source, digest))
                    tokens.extend([*ids, eos])
                if origins[t - 1] == origins[t] and origins[t] >= 0:
                    break
                tokens, origins = tokens[1:], origins[1:]
            ids = np.array(tokens[:t + 1], dtype="<i8")
            doc_ids = np.array(origins[:t + 1])
            mask = (doc_ids[:-1] == doc_ids[1:]) & (doc_ids[1:] >= 0)
            yield t, seq, ids, mask, [sources[i] for i in np.unique(doc_ids) if i >= 0]
            tokens, origins = tokens[t + 1:], origins[t + 1:]


def hidden_replay(model, cfg, tokens, mode, head_batch, overall, block=BLOCK):
    expected = [i for i, kind in enumerate(cfg.layer_types) if kind == "linear_attention"]
    layers = {}

    def kernel(idx, *args):
        if idx in layers:
            raise RuntimeError(f"Duplicate GDN layer {idx}")
        q, k, v, g, beta = day1.kernel_layout(*args)
        if q.shape[0] != 1:
            raise ValueError("Expected a single prefill")
        data = (q[0], k[0], v[0], g[0].exp(), beta[0])
        peaks = Peaks()
        ring = Ring(peaks, True)
        results = [fixed(ring, [x[start:start + head_batch] for x in data], mode, block)
                   for start in range(0, q.shape[1], head_batch)]
        layers[idx] = peaks.report()
        overall.merge(peaks)
        return torch.cat(results).float().div_(ONE).transpose(0, 1).unsqueeze(0).contiguous()

    hidden = model.hidden(tokens, kernel)[0]
    if list(layers) != expected:
        raise RuntimeError(f"Expected GDN layers {expected}, saw {list(layers)}")
    return hidden, layers


def score_hidden(weight, hidden, ids, mask, tile, pooled=None):
    per_mode = {mode: (Scores(), Scores()) for mode in hidden if mode != "fp32"}
    for s in range(0, len(mask), tile):
        ix = np.flatnonzero(mask[s:s + tile]) + s
        if not ix.size:
            continue
        targets = ids[ix + 1]
        def project(name):
            if isinstance(weight, np.ndarray):
                return np.einsum("ij,vj->iv", hidden[name][ix], weight)
            return day1.F.linear(hidden[name][ix], weight).numpy()
        ref = project("fp32")
        for mode, (seq, last) in per_mode.items():
            logits = project(mode)
            seq.update(ref, logits, targets)
            if ix[-1] == len(mask) - 1:
                last.update(ref[-1:], logits[-1:], targets[-1:])
    if pooled is not None:
        for mode, (seq, last) in per_mode.items():
            seq_total, last_total = pooled.setdefault(mode, (Scores(), Scores()))
            seq_total.merge(seq)
            last_total.merge(last)
    return {mode: dict(sequence=seq.report(), next_token=last.report())
            for mode, (seq, last) in per_mode.items()}


def run(args):
    if torch is None:
        raise RuntimeError("The staged CPU model requires PyTorch")
    from tokenizers import Tokenizer
    from stage_qwen35_08b import LFS, Pin, verify_stream
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output file: {args.out}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    for name, (length, digest) in LFS.items():
        with (args.model_dir / name).open("rb") as source:
            verify_stream(source, Pin(length, digest))
    model, cfg, count = day1.load_model(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    overall, pooled = Peaks(), {}
    data = dict(schema="day4-clear-fidelity-v1", checkpoint=day1.REVISION, text_tensors=count,
                verified_sha256={name: pin[1] for name, pin in LFS.items()},
                torch=torch.__version__, numpy=np.__version__, block=BLOCK, frac=FRAC,
                reference=args.fp32_reference, seed=args.seed, threads=args.threads,
                head_batch=args.head_batch, lengths=args.lengths, modes=MODES,
                corpus=("UTF-8 files in CLI order" if args.text_file else "Day 2 offline Yelp/AG News train"),
                scoring="T inputs, T+1st held out. Score only natural within-document targets. "
                        "Sequence PPL = exp(mean token NLL), deltas fixed minus FP32; next_token is final target.",
                peak_scope="Clear signed integer circuit. Dot terms and all increasing-index prefixes "
                           "from signed gate inputs; raw result, half-up bias in the ring, ARS and named "
                           "local results observed separately. total_wraps counts out-of-range observations "
                           "including overlapping node categories. Zero peak has null (unbounded) headroom. "
                           "Layer/node aggregation across head tiles. No party mask arithmetic.",
                sequences=[])
    with torch.inference_mode():
        for t, i, ids, mask, docs in passages(args, tokenizer, cfg.eos_token_id):
            tokens = torch.from_numpy(ids[:-1].copy())[None]
            ref = None
            if args.fp32_reference == "sequential":
                def ref(_, *inputs):
                    return day1.torch_recurrent_gated_delta_rule(*inputs)
            hidden = {"fp32": model.hidden(tokens, ref)[0]}
            row = dict(T=t, sequence=i, token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                       documents=docs, last_target_token_id=int(ids[-1]),
                       excluded_boundary_targets=t - int(mask.sum()), headroom={})
            for mode in MODES:
                start = time.monotonic()
                mode_peaks = Peaks()
                hidden[mode], layers = hidden_replay(model, cfg, tokens, mode, args.head_batch, mode_peaks)
                overall.merge(mode_peaks)
                row["headroom"][mode] = {**mode_peaks.report(), "layers": layers}
                print(f"T={t} seq={i} {mode} audited all 18 GDN layers in {time.monotonic()-start:.1f}s",
                      flush=True)
            row["fidelity"] = score_hidden(model.embed_tokens.weight, hidden, ids, mask, args.logit_tile,
                                           pooled.setdefault(t, {}))
            data["sequences"].append(row)
    data["fidelity_by_T"] = {
        t: {mode: dict(sequence=seq.report(), next_token=last.report())
            for mode, (seq, last) in scores.items()} for t, scores in pooled.items()}
    data["headroom"] = overall.report()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {args.out}. Global headroom {data['headroom']['global']}")
    return int(data["headroom"]["global"]["total_wraps"] != 0)


def self_test(out_path=None):
    sample = Peaks()
    a = np.array([[[0, ONE, ONE, ONE], [ONE, ONE, ONE, ONE]]])
    d = np.full((1, 2, 5, 5), ONE)
    d[0,0,1:,0] = 0
    d[0,0,3,1] = 0
    sample.count_decays(a, d, 5)
    assert sample.decay_counts == dict(gates=5, zero_gates=1, prefixes=5, zero_prefixes=4,
                                       long_intervals=6, zero_long_intervals=4, zero_with_positive_inputs=1)
    import closure_qwen35 as day2
    rng = np.random.default_rng(194)
    backends = [False, True] if torch is not None else [False]
    if torch is not None:
        torch.set_num_threads(1)
    report = {"schema": "day4-synthetic-self-test-v1", "backends": {}}
    for use_torch in backends:
        p = Peaks()
        r = Ring(p, use_torch)
        # Cancelling wide dot: individual terms fit, interior prefix overflows, final dot fits.
        a = r.i64([[1, 1, -1]])
        b = r.i64([[LIMIT - 1], [LIMIT - 1], [LIMIT - 1]])
        assert int(r.raw_dot("cancel", a, b).item()) == LIMIT - 1
        assert p.nodes["cancel.prefix"] == [2 * (LIMIT - 1), 3, 1]
        assert int(r.rescale("bias_overflow", r.i64([LIMIT - 1])).item()) == -(1 << 47)
        huge = r.i64([[-LIMIT]])
        assert r.raw_dot("large", huge, huge).item() == LIMIT**2
        assert p.nodes["large.term"] == [LIMIT**2, 1, 1]
        assert r.add("negate", r.zeros((1, 1)), huge, True).item() == -LIMIT
        assert r.carry("fused_overflow", a[:, :1], r.i64([[LIMIT//2]]), a[:, :1],
                       r.i64([[LIMIT//2]]), True).item() == -(1 << 47)
        assert p.nodes["fused_overflow.fused_P_U_plus_gamma_S.raw"] == [LIMIT, 1, 1]
        # Exercise prefix candidate pruning and safe int64/bigint paths against independent integers.
        for width in (11, 26, 60):
            left, right = (rng.integers(-(1 << width), 1 << width, s, dtype=np.int64)
                           for s in ((2, 3, 9), (2, 9, 4)))
            t = left.astype(object)[:, :, :, None] * right.astype(object)[:, None, :, :]
            prefix = t.cumsum(axis=2)
            tag = str(width)
            out = r.raw_dot(tag, r.i64(left), r.i64(right))
            assert np.array_equal(np.asarray(out), prefix[:, :, -1])
            for suffix, actual in ((".term", t), (".prefix", prefix)):
                wraps = int(np.count_nonzero((actual < -LIMIT) | (actual >= LIMIT)))
                assert p.nodes[tag + suffix] == [magnitude(actual), actual.size, wraps]

        rng2 = np.random.default_rng(789)
        length = 1153  # ten b=128 chunks, group transition and partial final chunk
        q, k, v = (rng2.normal(0, .13, (1, length, 8)) for _ in range(3))
        alpha = rng2.uniform(.995, 1., (1, length))
        alpha[:, 47] = 0
        args = (q, k, v, alpha, rng2.uniform(.25, .85, alpha.shape))
        legacy = day2.fixed_wy(*args)
        truth = day1.fp64_reference(*args)[0]
        overall = Peaks()
        results = {}
        for mode in MODES:
            peaks = Peaks()
            ring = Ring(peaks, use_torch)
            inputs = [torch.from_numpy(x) for x in args] if use_torch else args
            y = np.asarray(fixed(ring, inputs, mode))
            results[mode] = y
            if mode in legacy:
                assert np.array_equal(y, legacy[mode][0]), mode
            assert np.max(np.abs(y / ONE - truth)) < 1e-3
            assert peaks.report()["global"]["total_wraps"] == 0
            if mode.endswith("hybrid3"):
                assert any("A_hi_A_lo.prefix" in key for key in peaks.nodes)
            overall.merge(peaks)
        assert np.any(results[MODES[0]] != results[MODES[1]])
        assert np.any(results[MODES[2]] != results[MODES[3]])
        # Separate serial oracle using Day 2's independently implemented fused primitive.
        old_apply = day2.apply
        try:
            def force_fusion(leaf, state, ring, fused, projected=None):
                return old_apply(leaf, state, ring, True, projected)
            day2.apply = force_fusion
            expected = day2.fixed_wy(*args, modes=("wy_serial",))["wy_serial"][0]
        finally:
            day2.apply = old_apply
        assert np.array_equal(expected, results["wy_fused_serial"])
        # Use the same shifted-target and tiled scoring entry point as the real model.
        # This synthetic linear readout tests the metric pipeline only.
        weight = rng2.normal(0, .5, (31, 8)).astype(np.float32)
        ids = rng2.integers(0, 31, length + 1)
        mask = np.ones(length, dtype=bool)
        mask[10:12] = False
        hidden = {"fp32": truth[0].astype(np.float32),
                  **{m: (y[0] / ONE).astype(np.float32) for m, y in results.items()}}
        metrics = score_hidden(weight, hidden, ids, mask, 32)
        for score in metrics.values():
            assert score["sequence"]["scored_tokens"] == length - 2
            assert score["next_token"]["scored_tokens"] == 1
        backend = "PyTorch" if use_torch else "NumPy"
        report["backends"][backend] = dict(headroom=overall.report(), synthetic_readout=metrics,
                                           deliberate_range_tests=p.report())
        print("Synthetic circuit", backend, overall.report()["global"])

    # Check alignment, token weighting, overlap, signs and single-token PPL without a model.
    x = np.log([[5., 3., 2., 1., 1., .5], [1., 1., 2., 3., 4., 5.]])
    z = x[:, ::-1]
    target = np.array([0, 5])
    m = Scores()
    m.update(x[:1], z[:1], target[:1])
    m.update(x[1:], z[1:], target[1:])
    sc = m.report()
    assert np.isclose(sc["fp32_ppl"], math.sqrt(12.5 * 16) / 5)
    assert np.isclose(sc["fixed_ppl"], math.sqrt(12.5 * 16 / .5))
    assert sc["top1_agreement"] == 0 and sc["top5_overlap_fraction"] == .8
    from types import SimpleNamespace
    args = SimpleNamespace(lengths=[5], sequences=2)
    class WordIds:
        def encode(self, doc, add_special_tokens):
            return SimpleNamespace(ids=[ord(char) for char in doc])
    docs = [("a", "abcd"), ("b", "abcd"), ("c", "efghijk"), ("d", "lmnopqrst")]
    samples = list(passages(args, WordIds(), 0, docs))
    for _, _, ids, mask, sources in samples:
        assert np.array_equal(mask, (ids[:-1] != 0) & (ids[1:] != 0))
        assert mask[-1] and sources and len(ids) == 6
    assert len(samples) == 2
    report["known_logit_fixture"] = sc
    if torch is not None:
        torch.manual_seed(319)
        cfg = day1.tiny_config()
        cfg.layer_types = day1.LAYOUT * 6
        model = day1.TextBackbone(cfg).eval()
        ids = np.arange(72) % cfg.vocab_size
        tokens = torch.from_numpy(ids[:-1])[None]
        with torch.inference_mode():
            hidden = {"fp32": model.hidden(tokens)[0]}
            for mode in MODES:
                hidden[mode], layers = hidden_replay(model, cfg, tokens, mode, 1, Peaks(), block=8)
                assert len(layers) == 18
            metrics = score_hidden(model.embed_tokens.weight, hidden, ids, np.ones(71, bool), 7)
            for modescore in metrics.values():
                assert modescore["sequence"]["scored_tokens"] == 71
                assert modescore["next_token"]["scored_tokens"] == 1
        print("Synthetic 24-layer PyTorch model passed")
        report["tiny_24_layer_fidelity"] = metrics
    if out_path:
        with out_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Offline self-test passed. Synthetic scoring fixture PPL {sc['fp32_ppl']:.6f} -> "
          f"{sc['fixed_ppl']:.6f} (delta {sc['ppl_delta']:+.6f}).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model-dir", type=Path, help="Day 2 staged config, tokenizer and single text/vision shard")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--text-cache", type=Path, help="Day 2 offline Yelp/AG News cache (PyArrow)")
    source.add_argument("--text-file", type=Path, nargs="+", help="local UTF-8 passages in given order")
    p.add_argument("--out", type=Path, help="fresh JSON file; model default: day4_qwen35_closing.json")
    p.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    p.add_argument("--sequences", type=int, default=4, help="disjoint real-text windows per length")
    p.add_argument("--seed", type=int, default=20260305)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--head-batch", type=int, default=1, help="head tile for bounded audit memory")
    p.add_argument("--logit-tile", type=int, default=16, help="maximum rows projected over the vocabulary at once")
    p.add_argument("--fp32-reference", choices=("sequential", "day2-chunk"), default="sequential")
    args = p.parse_args()
    if args.self_test:
        self_test(args.out)
        return 0
    if not args.model_dir or not (args.text_cache or args.text_file):
        p.error("Supply --model-dir and either --text-cache or --text-file")
    if min(args.sequences, args.threads, args.logit_tile, args.head_batch) < 1:
        p.error("Counts and tile sizes must be positive")
    if args.out is None:
        args.out = Path("day4_qwen35_closing.json")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
