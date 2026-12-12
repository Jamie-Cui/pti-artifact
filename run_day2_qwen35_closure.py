#!/usr/bin/env python3
"""Measure Day 2 Qwen fidelity from the pinned Day 1b checkpoint and text caches."""

import argparse
import io
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np

# A local smoke test and importing the immutable Day 1b probe need no cache files.
sys.dont_write_bytecode = True
import run_day1b_qwen35_probe as day1

BLOCK = 128
FRAC = 16
MODES = ("wy_serial", "wy_hybrid3", "wy_fused_hybrid3")
LAYERS = (0, 12, 22)
LENGTHS = (512, 2048, 8192)
COUNTS = (16, 8, 2)
QUANTILES = (0, 5, 50, 95, 99, 100)
THRESHOLD = 1e-2
MAGIC = b"GDN2FX01"


class Ring(day1.Ring64):
    def fused(self, left, projected, gamma, state):
        """Add the two raw ring products and round once, with per-operation wrap checks."""
        dot_bound = self.magnitude(left) * self.magnitude(projected) * left.shape[-1]
        scale_bound = self.magnitude(gamma) * self.magnitude(state)
        bound = dot_bound + scale_bound
        if bound >= 1 << 63:
            raw = left.astype(object) @ projected.astype(object)
            raw += gamma.astype(object) * state.astype(object)
        elif dot_bound <= 1 << 53 and left.shape[-1] >= 8:
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                dot = left.astype(np.float64) @ projected.astype(np.float64)
            if not np.isfinite(dot).all():
                raise ArithmeticError("Non-finite result in bounded fused BLAS dot")
            raw = dot.astype(np.int64) + gamma * state
        else:
            raw = left @ projected + gamma * state
        return self.rescale(raw, bound)


def apply(leaf, state, ring, fused, projected=None):
    if leaf.right is None:
        return ring.add(ring.mat(leaf.left, state), leaf.bias)
    if projected is None:
        projected = ring.mat(leaf.right, state)
    if fused:
        update = ring.fused(leaf.left, projected, leaf.gamma, state)
    else:
        update = ring.add(ring.mat(leaf.left, projected), ring.mul(leaf.gamma, state))
    return ring.add(update, leaf.bias)


def compose(left, right, ring, fused):
    bias = apply(right, left.bias, ring, fused)
    if (left.right is None or right.right is None
            or left.left.shape[-1] + right.left.shape[-1] >= left.left.shape[-2]):
        return day1.Affine(None, ring.mat(right.dense(ring), left.dense(ring)), None, bias)
    cross = ring.mat(right.right, left.left)
    if fused:
        first = ring.fused(right.left, cross, right.gamma, left.left)
    else:
        first = ring.add(ring.mat(right.left, cross), ring.mul(right.gamma, left.left))
    last = ring.mul(left.gamma, right.left)
    return day1.Affine(ring.mul(left.gamma, right.gamma),
                       np.concatenate((first, last), axis=-1),
                       np.concatenate((left.right, right.right), axis=-2), bias)


def hybrid_states(leaves, initial, ring, fused):
    states = []

    def build(start, end, summarize):
        if end - start == 1:
            return leaves[start], None, None
        mid = (start + end) // 2
        left, right = build(start, mid, True), build(mid, end, summarize)
        summary = compose(left[0], right[0], ring, fused) if summarize else None
        return summary, left, right

    def descend(node, state, zero):
        _, left, right = node
        if left is None:
            states.append(state)
            return
        descend(left, state, zero)
        descend(right, left[0].bias if zero else apply(left[0], state, ring, fused), False)

    state = initial
    for start in range(0, len(leaves), 8):
        end = min(start + 8, len(leaves))
        has_next = end < len(leaves)
        root = build(start, end, has_next)
        descend(root, state, start == 0)
        if has_next:
            state = root[0].bias if start == 0 else apply(root[0], state, ring, fused)
    return np.stack(states, axis=1)


def fixed_wy(q, k, v, alpha, beta, modes=MODES, encoded=False):
    """Return int64 ring outputs and exact wrap counters for [head, token, channel] arrays."""
    ring = Ring(FRAC)
    heads, length, dk = q.shape
    dv = v.shape[-1]
    pad = (-length) % BLOCK

    def split(x, fill=0):
        axis_padding = [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2)
        if encoded:
            ring.checked += x.size
            values = np.pad(x, axis_padding, constant_values=fill * ring.scale)
        else:
            values = ring.encode(np.pad(x, axis_padding, constant_values=fill))
        return values.reshape(heads, -1, BLOCK, *x.shape[2:])

    lower, rhs, r, qp, read, gamma = day1.wy_coefficients(
        split(q), split(k), split(v), split(alpha, 1), split(beta), ring.mat, ring.mul, ring.scale)
    solved = ring.mat(day1.inverse_unit(lower, ring), rhs)
    y, w = solved[..., :dv], solved[..., dv:]
    bias = np.zeros((heads, w.shape[1], dk, dv), dtype=np.int64)
    if w.shape[1] > 1:
        bias[:, :-1] = ring.mat(r[:, :-1], y[:, :-1])
    leaves = day1.affines_by_chunk(gamma, -r, w, bias)
    initial = np.zeros((heads, dk, dv), dtype=np.int64)
    shared = ring.wraps, ring.checked
    results = {}
    for mode in modes:
        ring.wraps, ring.checked = shared
        ws = np.zeros_like(y)
        if mode == "wy_serial":
            state = initial
            states = [state]
            for i, leaf in enumerate(leaves[:-1]):
                state = leaf.bias if i == 0 else apply(leaf, state, ring, False, ws[:, i])
                states.append(state)
                ws[:, i + 1] = ring.mat(w[:, i + 1], state)
            state = np.stack(states, axis=1)
        else:
            state = hybrid_states(leaves, initial, ring, mode == "wy_fused_hybrid3")
            if w.shape[1] > 1:
                ws[:, 1:] = ring.mat(w[:, 1:], state[:, 1:])
        output = ring.mat(read, ring.add(y, ws, subtract=True))
        if w.shape[1] > 1:
            output[:, 1:] = ring.add(output[:, 1:], ring.mat(qp[:, 1:], state[:, 1:]))
        results[mode] = (output.reshape(heads, -1, dv)[:, :length], ring.wraps, ring.checked)
    return results


def summarize(values):
    return day1.quantiles(values, QUANTILES) if values.size else None


def error_vectors(reference, actual):
    return np.linalg.norm(reference, axis=-1), np.linalg.norm(actual - reference, axis=-1)


def layer_report(norm, error, extinguished):
    nonzero = norm > 0
    small = norm < THRESHOLD

    def stratum(mask):
        valid = mask & nonzero
        return {"count": int(mask.sum()), "relative_count": int(valid.sum()),
                "relative_l2": summarize(error[valid] / norm[valid]),
                "absolute_l2": summarize(error[mask]),
                "reference_l2": summarize(norm[mask])}

    output = {"reference_l2": summarize(norm), "absolute_l2": summarize(error),
              "relative_l2": summarize(error[nonzero] / norm[nonzero]),
              "reference_zero_count": int((~nonzero).sum()),
              "reference_zero_abs_l2": summarize(error[~nonzero]),
              "norm_lt_1e-2": stratum(small), "norm_ge_1e-2": stratum(~small)}
    output["zero_actual_for_nonzero_reference_count"] = int(extinguished.sum())
    output["norm_lt_1e-2"]["zero_actual_for_nonzero_reference_count"] = int(
        np.count_nonzero(extinguished & (norm < THRESHOLD)))
    output["norm_ge_1e-2"]["zero_actual_for_nonzero_reference_count"] = int(
        np.count_nonzero(extinguished & (norm >= THRESHOLD)))
    return output


def write_fixture(stream, layer, inputs, results):
    """Little-endian GDN2FX01: T,H,dk,dv,f,layer (u32), then Q,K,V,alpha,beta
    and three mode outputs (i64); all tensors C-order and head-major.
    """
    heads, length, dk = inputs[0].shape
    dv = inputs[2].shape[-1]
    stream.write(struct.pack("<8s6I", MAGIC, length, heads, dk, dv, FRAC, layer))
    arrays = (*inputs, *(results[mode][0] for mode in MODES))
    for array in arrays:
        stream.write(np.ascontiguousarray(array, dtype="<i8").tobytes())


def input_arrays(args):
    q, k, v, g, beta = day1.kernel_layout(*args)
    batch, heads, length, _ = v.shape
    arrays = tuple(x.reshape(batch * heads, length, *x.shape[3:]).numpy()
                   for x in (q, k, v, g.exp(), beta))
    return v, arrays


def model_kernel(mode, totals):
    def execute(_, *args):
        layout, arrays = input_arrays(args)
        out, wraps, checked = fixed_wy(*arrays, modes=(mode,))[mode]
        totals["wraps"] += wraps
        totals["checked_ring_values"] += checked
        totals["replaced_gdn_layers"] += 1
        return (day1.torch.from_numpy(out).reshape(layout.shape).to(layout)
                .div_(1 << FRAC).transpose(1, 2).contiguous())
    return execute


def fidelity_summary(rows):
    cosines = [item["logit_cosine"] for item in rows]
    return {"sequences": len(rows), "mean_logit_cosine": float(np.mean(cosines)),
            "min_logit_cosine": min(cosines), "p05_logit_cosine": float(np.percentile(cosines, 5)),
            "max_abs_logit_diff": max(item["max_abs_logit_diff"] for item in rows),
            **{key: float(np.mean([item[key] for item in rows]))
               for key in ("top1_agreement", "top5_set_agreement", "top5_overlap_fraction")}}


def run(args):
    torch = day1.torch
    if torch is None:
        raise RuntimeError("The real closure requires PyTorch")
    from tokenizers import Tokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model, cfg, tensors = day1.load_model(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    args.fixture_dir.mkdir(parents=True, exist_ok=True)
    destinations = {idx: args.fixture_dir / f"qwen35_l{idx}_t512.bin" for idx in LAYERS[1:]}
    if args.out.exists() or any(path.exists() for path in destinations.values()):
        raise FileExistsError("Use a fresh --out and --fixture-dir for this run")
    records, pooled_layers = [], {}
    start = time.monotonic()
    with torch.inference_mode():
        for length, index, ids, digest in day1.sequences(args.text_cache, tokenizer, cfg.eos_token_id,
                                                        LENGTHS, COUNTS, args.seed):
            before = time.monotonic()
            row = {"T": length, "index": index, "token_sha256": digest, "layers": {}, "fidelity": {}}
            records.append(row)
            tokens = torch.from_numpy(ids)[None]

            def instrument(layer, *inputs):
                native = day1.torch_chunk_gated_delta_rule(*inputs)
                if length == 512 and index == 0 and layer in destinations:
                    _, arrays = input_arrays(inputs)
                    ring = Ring(FRAC)
                    encoded = tuple(ring.encode(x) for x in arrays)
                    fixed = fixed_wy(*encoded, encoded=True)
                    with destinations[layer].open("xb") as stream:
                        write_fixture(stream, layer, encoded, fixed)
                    row.setdefault("fixtures", {})[str(layer)] = {
                        "path": str(destinations[layer]),
                        "mode_wraps": {mode: fixed[mode][1] for mode in MODES},
                    }
                if layer in LAYERS and ((length == 2048 and index < 4) or length == 8192):
                    _, arrays = input_arrays(inputs)
                    reference, _, _ = day1.fp64_reference(*arrays)
                    row["layers"][str(layer)] = {}
                    for mode, (fixed, wraps, checked) in fixed_wy(*arrays).items():
                        norm, error = error_vectors(reference, fixed / (1 << FRAC))
                        extinguished = (norm > 0) & ~np.any(fixed, axis=-1)
                        pooled_layers.setdefault((length, layer, mode), []).append(
                            (norm.ravel(), error.ravel(), extinguished.ravel()))
                        row["layers"][str(layer)][mode] = {
                            **layer_report(norm, error, extinguished),
                            "wraps": wraps, "checked_ring_values": checked}
                return native

            native = model(tokens, instrument)
            if not torch.isfinite(native).all():
                raise ArithmeticError("Non-finite native logits")
            if length != 8192:
                logits = {}
                for mode in MODES:
                    totals = {"wraps": 0, "checked_ring_values": 0, "replaced_gdn_layers": 0}
                    logits[mode] = model(tokens, model_kernel(mode, totals))
                    if totals["replaced_gdn_layers"] != 18 or not torch.isfinite(logits[mode]).all():
                        raise ArithmeticError("Expected finite logits and 18 replaced GDN layers")
                    row["fidelity"][mode] = {**day1.logits_scores(native, logits[mode]), **totals}
                delta = (logits[MODES[-1]].double() - logits[MODES[1]].double()).abs()
                row["fused_vs_unfused"] = {
                    **day1.logits_scores(logits[MODES[1]], logits[MODES[-1]]),
                    "mean_abs_logit_diff": float(delta.mean()),
                    "unequal_logit_count": int(torch.count_nonzero(delta)),
                }
            row["wall_s"] = time.monotonic() - before
            print(f"T={length} sequence={index} done in {row['wall_s']:.1f}s", flush=True)

    fidelity = {}
    for length in LENGTHS[:2]:
        relevant = [row for row in records if row["T"] == length]
        fidelity[str(length)] = {}
        for mode in MODES:
            rows = [row["fidelity"][mode] for row in relevant]
            fidelity[str(length)][mode] = {
                **fidelity_summary(rows), "wraps": sum(row["wraps"] for row in rows),
                "checked_ring_values": sum(row["checked_ring_values"] for row in rows)}
        comparison = [row["fused_vs_unfused"] for row in relevant]
        fidelity[str(length)]["fused_vs_unfused"] = {
            **fidelity_summary(comparison),
            "mean_abs_logit_diff": float(np.mean([row["mean_abs_logit_diff"] for row in comparison])),
            "unequal_logit_count": sum(row["unequal_logit_count"] for row in comparison)}

    layer_summary = {}
    for (length, layer, mode), values in pooled_layers.items():
        stratified = layer_report(*(np.concatenate(column) for column in zip(*values)))
        layer_summary.setdefault(str(length), {}).setdefault(str(layer), {})[mode] = stratified
    wrap_total = sum(metrics["wraps"] for row in records
                     for table in (row["fidelity"], *row["layers"].values())
                     for metrics in table.values())
    wrap_total += sum(sum(fixture["mode_wraps"].values()) for row in records
                      for fixture in row.get("fixtures", {}).values())
    result = {"revision": day1.REVISION, "torch": torch.__version__, "numpy": np.__version__,
              "threads": args.threads, "seed": args.seed, "T": LENGTHS, "sequence_counts": COUNTS,
              "loaded_text_tensors": tensors, "block": BLOCK, "frac": FRAC,
              "logit_scope": "last token", "layer_error_unit": "head-token",
              "layer_reference": "FP64 sequential recurrence on native FP32 kernel inputs",
              "layer_reference_l2_threshold": THRESHOLD, "fixed_point_wrap_count": wrap_total,
              "fidelity": fidelity, "diagnosis": layer_summary, "sequences": records,
              "wall_s": time.monotonic() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Closure written to {args.out}, observed wraps={wrap_total}", flush=True)
    return int(wrap_total != 0)


def selftest():
    rng = np.random.default_rng(20260305)
    for length in (64, 193, 256, 1153):
        q, k, v = (rng.normal(0, .10, (2, length, 8)) for _ in range(3))
        alpha = rng.uniform(.995, 1., (2, length))
        alpha[:, 13] = 0
        beta = rng.uniform(.25, .85, alpha.shape)
        inputs = (q, k, v, alpha, beta)
        got = fixed_wy(*inputs)
        truth, *_ = day1.fp64_reference(*inputs)
        baseline = day1.fixed_wy(*inputs, BLOCK, FRAC, ("serial", "hybrid-3"))
        for mode, (out, wraps, _) in got.items():
            assert wraps == 0
            assert np.max(np.abs(out / (1 << FRAC) - truth)) < 1e-3
            if mode != MODES[-1]:
                plan = "serial" if mode == "wy_serial" else "hybrid-3"
                assert np.array_equal(out / (1 << FRAC), baseline[plan][0])
        if length == 1153:
            assert np.any(got[MODES[-1]][0] != got[MODES[1]][0])
        if length == 64:
            fixture = io.BytesIO()
            encoded = tuple(Ring(FRAC).encode(x) for x in inputs)
            assert all(np.array_equal(out[0], got[mode][0])
                       for mode, out in fixed_wy(*encoded, encoded=True).items())
            write_fixture(fixture, 12, encoded, got)
            data = fixture.getvalue()
            assert struct.unpack_from("<8s6I", data) == (MAGIC, length, 2, 8, 8, FRAC, 12)
            payload = np.frombuffer(data, dtype="<i8", offset=32)
            assert np.array_equal(payload, np.concatenate(
                [x.ravel() for x in (*encoded, *(got[mode][0] for mode in MODES))]))
    ring = Ring(FRAC)
    half = np.array([[1 << (FRAC - 2)]], dtype=np.int64)
    unit = np.ones((1, 1), dtype=np.int64)
    assert ring.fused(unit, half, half, unit).item() == 1
    assert ring.add(ring.mat(unit, half), ring.mul(half, unit)).item() == 0
    wrapped = np.array([[1 << 62]], dtype=np.int64)
    assert ring.fused(unit, wrapped, wrapped, unit).item() == -(1 << 47)
    assert ring.wraps == 1
    assert ring.fused(unit, -half, -half, unit).item() == 0
    norms = np.array([0.0, 0.001, THRESHOLD, 1.0])
    stats = layer_report(norms, norms.copy(), norms != 0)
    assert stats["reference_zero_count"] == 1
    assert stats["norm_lt_1e-2"]["relative_count"] == 1
    assert stats["norm_ge_1e-2"]["relative_count"] == 2
    assert stats["relative_l2"]["p99"] == 1.0
    row = {"logit_cosine": .99, "max_abs_logit_diff": 1.0,
           "top1_agreement": 1, "top5_set_agreement": 0, "top5_overlap_fraction": .8}
    fidelity = fidelity_summary([row, {**row, "logit_cosine": 1., "top1_agreement": 0}])
    assert fidelity["min_logit_cosine"] == .99 and fidelity["top1_agreement"] == .5
    assert np.isclose(fidelity["p05_logit_cosine"], .9905)
    print("Day 2 Python selftest passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260305)
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not all((args.model_dir, args.text_cache, args.out, args.fixture_dir)) or args.threads < 1:
        parser.error("Supply --model-dir, --text-cache, --out, --fixture-dir and positive --threads")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
