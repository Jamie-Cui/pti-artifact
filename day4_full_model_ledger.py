"""Count per-prefill online payload and offline dealer records, checking Day 3 TCP anchors."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import median
import sys

sys.dont_write_bytecode = True

import day1b_fss_carry_ledger as fss

F = 16
B = D = 128
LENGTHS = (512, 2048, 8192, 16384)
TITLES = {"wy_serial": "WY serial", "wy_fused_serial": "WY fused serial",
          "wy_hybrid3": "WY Hybrid-3", "wy_fused_hybrid3": "WY fused Hybrid-3",
          "softmax_attn": "Pure softmax"}
def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Payload:
    online_B: int = 0
    offline_dealer_B: int = 0

    def __add__(self, other):
        return Payload(self.online_B + other.online_B, self.offline_dealer_B + other.offline_dealer_B)

    def __mul__(self, count):
        return Payload(self.online_B * count, self.offline_dealer_B * count)


def logical(cost):
    # Pack each party stream to a byte boundary once per component. Corrections
    # are whole 64-bit words, so their allocation does not change padding.
    require(cost.online % 2 == cost.keys % 2 == cost.correlation % 64 == 0, "packed units")
    return Payload(2*((cost.online+15)//16), 2*((cost.keys+15)//16) + cost.correlation//8)


def gate(n, record_B, *open_widths):
    """One serialized record per party per output, each opening independently byte-aligned."""
    return Payload(2 * sum((n * bits + 7) // 8 for bits in open_widths), 2 * n * record_B)


def key(width):
    return 16 * (width + 1)  # Day 3 tree_bytes


def product_payload(n, gap=False):
    if gap:
        return gate(n, 16 + key(F) + 32, 64, 1, 64)
    return gate(n, 16 + key(F) + 24 + key(64-F) + 24, 64, 1, 64-F, 1, 64)


def share_head(t, h, d):
    # Day 3 share_head opens five masked arrays, even for the softmax harness.
    return gate(t * h * (3*d+2), 0, 64)


def wy_core(t, mode):
    """Linked-input WY. prepare/inverse and final readout follow Day 3's padded schedule."""
    require(t % B == 0 and t >= 2*B, "WY ledger covers whole multi-chunk prefill")
    chunks = t // B
    # Per chunk: five dense Gram/lower/read products, seven B*D vector outputs.
    prepare = product_payload(B*B) * 5 + product_payload(B*D) * 7
    for level in range(B.bit_length() - 1):
        width = 1 << level
        intervals = width*(B+1) - (3*width+1)*width//2
        prepare += product_payload(intervals)
        prepare += product_payload((B//(2*width))*width**2) * 2
    plan = "serial" if mode.endswith("serial") else "hybrid-3"
    # At B=D all carry gates are plain aligned D²-output products, except
    # the thin fused boundary which stores/opens one rescaled sum.
    carry = fss.carry(chunks, B, plan, F, fused="fused" in mode)
    unit = fss.product(D*D, F).online
    gates, remainder = divmod(carry.online, unit)
    require(remainder == 0, "unaligned carry gate count")
    readout = product_payload(B*D) * (2*chunks - 1)
    return (prepare * chunks + product_payload(D*D) * gates + readout) * fss.HEADS


def softmax_core(t, h, d):
    """Linked Q/K/V, Day 3 causal tiles. Public QK scale is accounted at the layer boundary."""
    cost = Payload()
    start = 0
    while start < t:
        bits = (start + 1).bit_length()
        end = min(start + 32, t, (1 << bits) - 1)
        lengths = list(range(start + 1, end + 1))
        n, rows = sum(lengths), len(lengths)
        cost += product_payload(n)  # causal QK
        while lengths[-1] > 1:
            pairs = sum(x//2 for x in lengths)
            cost += gate(pairs, key(63)+1 + 24, 1, 64)  # sign and select
            lengths = [(x+1)//2 for x in lengths]
        cost += gate(n, key(63)+1 + 24, 1, F+4)  # clip
        cost += gate(n, key(8)+24, 1, F+4-8)  # split the exponent
        cost += gate(n, key(F+4-8)+16 + key(8)+16, 64, 64)
        cost += product_payload(n, gap=True) * 2  # exp and normalized weights
        cost += gate(rows, key(F-6)+24, 1, bits+6)  # row-sum truncation
        cost += gate(rows, key(bits+6)+16, 64)  # reciprocal LUT
        cost += product_payload(rows*d)  # weighted value
        start = end
    return cost * h


def check_anchors(data):
    _, groups, _, observed, _ = data
    anchors = []
    for (t, h, mode), (wire, rounds, ars, dealer) in sorted(observed.items()):
        core = softmax_core(t,h,D) if mode == "softmax_attn" else wy_core(t,mode)
        entry = share_head(t,h,D)
        require(core + entry == Payload(wire,dealer), f"Day 3 anchor mismatch: {(t,h,mode)}")
        circuit_rounds = 25 + 2*(t-1).bit_length() if mode == "softmax_attn" else wy_rounds(t,mode)
        require(circuit_rounds == rounds, f"Day 3 round mismatch: {(t,h,mode)}")
        anchors.append(dict(T=t, heads=h, head_dim=D, mode=mode, standalone_TCP=asdict(Payload(wire,dealer)),
                            input_opening_B=entry.online_B, linked_core=asdict(core), TCP_rounds=rounds,
                            scalar_ARS=ars, raw_reps=len(groups[t,h,"raw",mode])))
    return anchors


def components(t):
    # Day 1b models both sides at fixed 8Q/2KV, d=256, partial RoPE width 64.
    heads, kv, dim, rotary = 8, 2, 256, 64
    q, k = t*heads*dim, t*kv*dim
    pairs = t*(t+1)//2
    qkv = fss.product(2*q + 2*k, F)  # Q and output gate, K, V
    qk_norm_rope = fss.normalized(t*(heads+kv), dim, F, True) + fss.scaled(t*(heads+kv)*rotary,F)
    scale = fss.scaled(pairs*heads,F)
    att = fss.attention(t, F, heads, kv, dim, rotary)
    # Check the partition against the existing architecture ledger; QK, softmax,
    # and value have already been priced at Day 3's concrete record widths.
    require(qkv + qk_norm_rope + fss.product(pairs*heads,F) + scale == att["attention_scores"],
            "attention score partition")
    common = fss.full_model(t, F, None)
    full_attention = {
        "attention_qkv_and_gate_projection": logical(qkv),
        "attention_qk_norm_rope": logical(qk_norm_rope),
        "attention_score_scale": logical(scale),
        "attention_causal_sequence_mixer": softmax_core(t,heads,dim),
        "attention_sigmoid_gate_and_O": logical(att["attention_output"])}
    gdn = {"gdn_qkv_z_a_b_conv_silu_qk_norm_and_gates": logical(fss.gdn_front(t,F)),
           "gdn_gated_norm_and_O": logical(fss.gdn_output(t,F))}
    common24 = {"two_norms_and_swiglu_FFN_24_layers": logical(common["norm_and_ffn"]),
                "last_token_norm_and_shared_logits": logical(common["last_token_norm_and_logits"])}
    return gdn, full_attention, common24


def make_ledger():
    import audit_benchmark_reports as audit
    data = audit.read_day3()
    anchors = check_anchors(data)
    rows = []
    for t in LENGTHS:
        gdn, attention, common = components(t)
        for mode in TITLES:
            layers = 0 if mode == "softmax_attn" else fss.GDN_LAYERS
            parts = {k: v*(24-layers) for k,v in attention.items()}
            if layers:
                parts.update({k:v*layers for k,v in gdn.items()})
                parts["gdn_sequence_mixer"] = wy_core(t,mode)*layers
            parts.update(common)
            total = sum(parts.values(), Payload())
            rows.append(dict(T=t, model="Qwen3.5-0.8B" if layers else "matched 24-layer pure softmax",
                             mode=mode, GDN_layers=layers, attention_layers=24-layers,
                             components={k:asdict(v) for k,v in parts.items()}, **asdict(total)))
        # Replacing 18 layers changes exactly their two sequence paths and peripherals.
        base = rows[-1]
        for r in rows[-len(TITLES):-1]:
            for field in ("online_B", "offline_dealer_B"):
                delta = 18*(sum(getattr(x, field) for x in gdn.values()) + getattr(wy_core(t,r["mode"]),field)
                            - sum(getattr(x, field) for x in attention.values()))
                require(r[field] - base[field] == delta, f"18-layer substitution: {field}")
    return dict(units="B. Both parties summed once. GB = 1000000000 B.",
                scope="One text prefill from linked masked embeddings to shared last-token logits. No measured model latency.",
                geometry=dict(layers=24, GDN_layers=18, attention_layers=6, hidden=1024, intermediate=3584,
                              vocab=248320, gdn_heads=16, gdn_dim=128, chunk=128, query_heads=8,
                              kv_heads=2, attention_dim=256, rotary_dim=64, ring_bits=64, frac_bits=16),
                accounting=dict(mixers="Day 3 serialized gate records and per-wire byte packing. Standalone "
                                 "five-array input opening removed for linked masked operator outputs.",
                                 other_stages="Day 1b logical packed SIGMA/FuseFSS-style FSS keys + linked "
                                 "correlations. Pack each party’s component to whole bytes, then add whole-word correlations.",
                                 offline_excludes="Initial input sharing, transport headers, seed and weight "
                                 "provisioning outside the Day 1b linked-mask contract.",
                                 timing="Shared-embedding rows report communication volumes. The end_to_end "
                                 "section includes the private input and output steps and network-time estimates.",
                                 extrapolation="16384 is gate-count extrapolation outside the Day 3 executable's "
                                 "8192 limit. Native 8Q/2KV d=256 and fused serial are derived at every T."),
                source_sha256={f:audit.sha(f) for f in (*audit.FILES, "day3_gdn_2pc_batched.cpp",
                                "day1b_fss_carry_ledger.py", "day4_full_model_ledger.py")},
                day3_TCP_anchors=anchors, rows=rows)


def report(ledger):
    import audit_benchmark_reports as audit
    s = ["# Day 4 full-model communication ledger", "",
         "One text prefill runs from linked masked embeddings to shared last-token logits. Every model total is "
         "a calculation. The Qwen3.5-0.8B rows replace 18 of the 24 native full-attention layers with GDN. "
         "The pure-softmax comparator repeats the same gated 8Q/2KV, d=256 causal attention layer 24 times. "
         "Both use hidden width 1024, SwiGLU width 3584 and vocabulary 248320.", "",
         "## Per-inference bytes", "",
         "Online sums both parties’ application sends. Offline sums the dealer records for both parties. "
         "The last two columns divide pure-softmax bytes by the corresponding model bytes, rounded to three decimals.",
         "", *audit.table("T", "Model / GDN schedule", "Online B", "Offline dealer B", "Online ratio", "Dealer ratio")]
    bases = {r["T"]:r for r in ledger["rows"] if r["mode"]=="softmax_attn"}
    for r in ledger["rows"]:
        base = bases[r["T"]]
        s.append(audit.row(r["T"], TITLES[r["mode"]], r["online_B"], r["offline_dealer_B"],
                           *(f"{base[k]/r[k]:.3f}×" for k in ("online_B","offline_dealer_B"))))
    s += ["", "## What the totals include", "",
          "- **GDN layers.** Q/K/V, z, a and b projections, depthwise convolution, SiLU, Q/K normalization "
          "and query scale, decay and beta gates, the 16-head WY core (d=b=128), gated RMSNorm and O projection.",
          "- **Full-attention layers.** Q/K/V and output-gate projections, learned Q/K norms, partial RoPE "
          "on 64 dimensions, score scaling, causal QK, row maxima, exponent and reciprocal LUTs, normalized "
          "weighted V, sigmoid gate and O. The eight query heads reuse two projected KV heads.",
          "- **Both architectures.** Two layer norms and gate/up/SiLU/product/down FFN per layer, local "
          "residual adds, final normalization and last-token vocabulary projection. Batch size one, 64-bit "
          "ring and 16 fraction bits. The JSON gives the layer-weighted component sums for every row.", "",
          "## Evidence and composition", "",
          "The generator reconstructs each Day 3 standalone mixer's byte-aligned openings and serialized dealer "
          "records. Both byte counts agree exactly at every recorded shape below, including 8K softmax at H=1. "
          "Softmax follows the 32-row tile and reciprocal bit-width boundaries in the C++ source. WY counts "
          "the dense padded products, triangular inverse, and the schedule-specific carry and readout gates.", "",
          *audit.table("T","H","d","Standalone Day 3 mode","TCP online B","Dealer record B")]
    for a in ledger["day3_TCP_anchors"]:
        s.append(audit.row(a["T"],a["heads"],a["head_dim"],a["mode"],*a["standalone_TCP"].values()))
    s += ["", "For a linked model, the frontend already supplies opened masked inputs with matching masks. "
          "The ledger charges each standalone input opening once in the anchor and removes it at composition "
          "(`16 × T × H × (3d+2)` B for the Day 3 harness, including its two dummy gates for softmax). "
          "The model counts the 8Q/2KV attention circuit on linked inputs directly. This assumes compatible "
          "mask interfaces across stages. Starting with additive-only embeddings would additionally require a masked opening (16 × T × 1024 online B) and its mask provisioning. Native shape costs come from gate counts with d=256 value outputs.",
          "", "Frontend, output, norm, logits and FFN use the local Day 1b SIGMA/FuseFSS-style "
          "logical packed-bit schedule for FSS keys and linked bilinear correlations. Mixer dealer records use "
          "the C++ serialized widths. Logical stages pack each party’s bits once per component. The final norm and logits add two padding bits per party to the dealer keys. This mixed-format ledger excludes initial sharing, seed/weight provisioning "
          "outside that contract and transport headers. No complete model tape or end-to-end run was measured.",
          "", "At 512, 2048 and 8192, three WY schedules have 16-head TCP anchors. Fused serial uses "
          "one fewer raw opening and ARS per interior boundary output. At 16384 all cores are "
          "gate-count extrapolations beyond the executable’s 8192-token limit. These projections cover "
          "communication only. They supply no long-context accuracy or elapsed-time measurement.",
          "", "Regenerate with `python3 -B day4_full_model_ledger.py`. Use `--check` to verify both files "
          "against the source records and exact component sums."]
    return "\n".join(s) + "\n"


# End-to-end view. Preserve the linked-embedding report above as a separate scope.
PROFILES = {"LAN10": (10000, .5), "WAN1": (1000, 50), "WAN0.1": (100, 40),
            "WAN1_100ms": (1000, 100)}
H, HIDDEN, FFN, VOCAB = 16, 1024, 3584, 248320
WY = tuple(name for name in TITLES if name.startswith("wy_"))


def with_depth(volume, rounds):
    return fss.Cost(8 * volume.online_B, 0, 8 * volume.offline_dealer_B, rounds)


def wy_rounds(t, mode):
    """Longest online path in the C++ batched DAG, including one prepared input opening."""
    chunks = t // B
    gate = 5
    levels = (B - 1).bit_length()
    # Seven balanced interval levels, two lower-panel weights, fourteen inverse products, solve.
    solved = 1 + gate * (levels + 2 + 2 * levels + 1)
    bias = solved + gate
    if mode.endswith("serial"):
        # First state is J; interior states reuse the rounded W*S for readout.
        return bias + 2 * gate * (chunks - 2) + 2 * gate

    # Record (dense-ready depth or None for a leaf, bias-ready depth).
    def apply(op, state):
        a, j = op
        product = max(a, state) + gate if a is not None else max(solved, state) + 2 * gate
        return max(product, j)

    def tree(lo, hi, keep):
        if hi - lo == 1:
            return (None, bias), None, None
        mid = (lo + hi) // 2
        l, r = tree(lo, mid, True), tree(mid, hi, keep)
        op = None
        if keep:
            a, b = l[0], r[0]
            # Leaf materialization costs one product after W. Dense A is already available.
            matrix_depth = max(a[0] or solved + gate, b[0] or solved + gate) + gate
            op = matrix_depth, apply(b, a[1])
        return op, l, r

    def descend(node, state, zero):
        _, left, right = node
        if left is None:
            return state
        after = left[0][1] if zero else apply(left[0], state)
        return max(descend(left, state, zero), descend(right, max(state, after), False))

    roots, state = [], 0
    for lo in range(0, chunks, 8):
        hi = min(lo + 8, chunks)
        node = tree(lo, hi, hi < chunks)
        roots.append((node, state, lo == 0))
        if hi < chunks:
            state = node[0][1] if not lo else apply(node[0], state)
    barrier = max(x[1] for x in roots)
    last = max(descend(node, max(barrier, s), zero) for node, s, zero in roots)
    return max(last, solved) + 2 * gate


def weight_words(gdn, att):
    h, d, q, kv = HIDDEN, H * D, 8 * 256, 2 * 256
    return {"tied_embedding_and_head": VOCAB * h,
            "gdn_qkv_z_a_b_o": gdn * h * (5 * d + 2 * H),
            "gdn_depthwise_conv_decay_gated_norm": gdn * (3 * d * 4 + 2 * H + D),
            "attention_projections": att * h * (3 * q + 2 * kv), "attention_qk_norm": att * 2 * 256,
            "swiglu": 24 * 3 * h * FFN, "rmsnorm": 49 * h}


def local_tcp_cohorts():
    """Use the same 8K cohort choice as the Day 3 audit. Permit source-only deployments."""
    root = Path(__file__).resolve().parent
    if not (root / "audit_benchmark_reports.py").is_file():
        return []
    import audit_benchmark_reports as audit
    if not all((root / name).is_file() for name in audit.FILES):
        return []
    docs, groups, _, _, _ = audit.read_day3()
    chosen = {id(r) for rows in groups.values() for r in rows if r["heads"] == H and r["mode"] in WY}
    sources = []
    for name, doc in docs.items():
        rows = [r for r in doc["benchmarks"] if id(r) in chosen]
        if rows:
            sources.append(("day3", Path(name), dict(configuration=doc["configuration"], benchmarks=rows)))
    return sources


def measured_inputs(files):
    matches = defaultdict(list)
    sources = [(day, path, json.loads(path.read_text())) for day, path in files] if files else local_tcp_cohorts()
    for day, path, data in sources:
        cfg = data.get("configuration", {})
        require(isinstance(data.get("benchmarks"), list) and cfg.get("source_sha256"),
                f"{path}: expected a Day 3/4 TCP checkpoint")
        accepted = 0
        for r in data["benchmarks"]:
            if (r.get("kind") != "bench" or r.get("heads") != H
                    or r.get("mode") not in WY or r.get("T") not in LENGTHS):
                continue
            require(r.get("transport") == "TCP 127.0.0.1", f"{path}: incompatible transport")
            for obj in (cfg, r):
                for key_, value in (("dk", D), ("dv", D), ("block", B), ("frac", F)):
                    require(obj.get(key_, value) == value, f"{path}: incompatible {key_}")
            a, b = r["party0"], r["party1"]
            for key_ in ("rounds", "tx_bytes", "rx_bytes"):
                require(type(r[key_]) is int and r[key_] > 0 and a[key_] == b[key_] == r[key_],
                        f"{path}: invalid {key_}")
            require(a["tx_bytes"] == b["rx_bytes"] and a["rx_bytes"] == b["tx_bytes"]
                    and a["dealer_bytes"] + b["dealer_bytes"] == r["dealer_bytes"]
                    and min(a["dealer_bytes"], b["dealer_bytes"]) >= 0, f"{path}: party counter mismatch")
            volume = Payload(a["tx_bytes"] + b["tx_bytes"], r["dealer_bytes"])
            ms, bw = r["pacing"]["rtt_ms"], r["pacing"]["bw_mbps"]
            require(all(math.isfinite(x) and x >= 0 for x in (ms, bw, r["online_s"], r["total_s"])),
                    f"{path}: invalid timing")
            expected = ms * r["rounds"] / 1000 + (8 * volume.online_B / (bw * 1e6) if bw else 0)
            require(math.isclose(expected, r["network_model_s"], rel_tol=1e-9), f"{path}: profile mismatch")
            matches[r["T"], r["mode"]].append((volume, r["rounds"], dict(
                source_sha256=cfg["source_sha256"], platform=cfg.get("platform"), runner=day,
                file=str(path), rep=r["rep"], profile=r["profile"], rtt_ms=ms, bw_mbps=bw,
                threads=r["threads_per_process"], online_s=r["online_s"], streaming_wall_s=r["total_s"],
                dealer_bytes_party0=a["dealer_bytes"], dealer_bytes_party1=b["dealer_bytes"])))
            accepted += 1
        require(accepted, f"{path}: no matched H=16 TCP WY benchmark rows")
    return matches


def metrics(cost):
    return dict(online_bytes=cost.online // 8, online_rounds=cost.rounds,
                dealer_bytes_total=cost.dealer // 8, dealer_bytes_per_party_mean=cost.dealer / 16,
                online_wall_s_estimate={name: cost.online / (mbps * 1e6) + cost.rounds * ms / 1000
                                        for name, (mbps, ms) in PROFILES.items()})


def full_prefill(t, mode, matches):
    gdn, att = (0, 24) if mode == "softmax_attn" else (18, 6)
    groups, details = defaultdict(fss.Cost), {}
    def add(group, name, cost, layers=1, serialized=False):
        # Pack logical records after batching the whole component at each layer.
        if not serialized:
            cost = with_depth(logical(cost), cost.rounds)
        cost = cost.serial(layers)
        groups[group] += cost
        details[name] = dict(group=group, layers=layers, **metrics(cost))

    # Owner receives a full mask plus one share, peer receives the other share.
    words = sum(weight_words(gdn, att).values()) + t * VOCAB
    add("Embedding / I/O", "owner-masked private model and dense one-hot inputs",
        with_depth(Payload(8 * words, 24 * words), 1), serialized=True)
    add("Embedding / I/O", "one-hot times private tied embedding table", fss.bilinear(t * HIDDEN))
    mixer = None
    if gdn:
        ch, heads = t * H * D, t * H
        add("Linear / FFN", "GDN QKV, Z, A, B projections", fss.product(4 * ch + 2 * heads, F), gdn)
        conv = (fss.product(3 * ch, F) + fss.silu(F).batch(3 * ch)
                + fss.normalized(2 * heads, D, F, False) + fss.scaled(ch, F))
        decay = fss.softplus(F).batch(heads) + fss.product(heads, F) + fss.neg_exp(F).batch(heads)
        add("Frontend", "conv4, SiLU, Q/K L2 and Q scale || decay || beta sigmoid",
            fss.parallel(conv, decay, fss.sigmoid(F).batch(heads)), gdn)
        opening = share_head(t, H, D)
        predicted = wy_core(t, mode) + opening
        predicted_rounds = wy_rounds(t, mode)
        volume, rounds = predicted, predicted_rounds
        samples = []
        for observed, depth, sample in matches.get((t, mode), []):
            if samples:
                require((observed, depth) == (volume, rounds), f"Conflicting TCP rows for {t} {mode}")
            volume, rounds = observed, depth
            samples.append(sample)
        # The benchmark opens additive inputs. Linked frontend outputs already have handles.
        # This removes exactly one exchange; every WY depth is downstream of that exchange.
        require(volume.online_B >= opening.online_B and rounds > 1, "invalid mixer input boundary")
        core = with_depth(Payload(volume.online_B - opening.online_B, volume.offline_dealer_B), rounds - 1)
        add("Sequence mixer", "linked WY sequence mixer", core, gdn, serialized=True)
        mixer = dict(source="measured TCP" if samples else "analytical", samples=samples,
                     standalone=metrics(with_depth(volume, rounds)), linked=metrics(core),
                     removed_input_opening_B=opening.online_B,
                     analytical_standalone=metrics(with_depth(predicted, predicted_rounds)))
        norm = fss.normalized(heads, D, F, True)
        add("Frontend", "RMSNormGated (learned gain || SiLU(Z), then multiply)",
            fss.parallel(norm, fss.silu(F).batch(ch)) + fss.product(ch, F), gdn)
        add("Linear / FFN", "GDN O projection", fss.product(t * HIDDEN, F), gdn)

    q, kv = t * 8 * 256, t * 2 * 256
    add("Linear / FFN", "attention Q/gate, K/V and O projections",
        fss.product(2 * q + 2 * kv, F) + fss.product(t * HIDDEN, F), att)
    add("Full attention", "Q/K learned RMSNorm and partial RoPE",
        fss.normalized(t * 10, 256, F, True) + fss.scaled(t * 10 * 64, F), att)
    add("Full attention", "public score scaling", fss.scaled(t * (t + 1) // 2 * 8, F), att)
    # Linked-input causal QK (5), max tree (2/level), clip (2), TR (2), parallel LUT (1),
    # Gap product (3), row TR+LUT (3), normalization (3), weighted V (5). All heads/tiles parallel.
    depth = 5 + 2 * (t - 1).bit_length() + 2 + 2 + 1 + 3 + 3 + 3 + 5
    add("Full attention", "causal QK, max, exp, reciprocal, probabilities and V",
        with_depth(softmax_core(t, 8, 256), depth), att, serialized=True)
    add("Full attention", "sigmoid output gate and multiply", fss.sigmoid(F).batch(q) + fss.product(q, F), att)
    add("RMSNorm", "two pre-norms per layer", fss.normalized(t, HIDDEN, F, True).serial(2), 24)
    add("Linear / FFN", "SwiGLU up and gate projections", fss.product(2 * t * FFN, F), 24)
    add("Linear / FFN", "SwiGLU SiLU, multiply and down projection",
        fss.silu(F).batch(t * FFN) + fss.product(t * FFN, F) + fss.product(t * HIDDEN, F), 24)
    add("RMSNorm", "last-token final norm", fss.normalized(1, HIDDEN, F, True))
    add("Linear / FFN", "tied vocabulary projection", fss.product(VOCAB, F))
    add("Embedding / I/O", "deliver final logit shares to client",
        with_depth(Payload(8 * VOCAB, 0), 1), serialized=True)
    total = metrics(fss.total(groups.values()))
    for key_ in ("online_bytes", "online_rounds", "dealer_bytes_total"):
        require(total[key_] == sum(v[key_] for v in details.values()), "component sum mismatch")
    record = dict(T=t, model=mode, total=total, components=details,
                  groups={name: metrics(c) for name, c in groups.items()})
    if mixer:
        record["sequence_mixer_per_layer"] = mixer
        # The anchored timing retains the measured standalone input-opening CPU/IPC cost.
        # Only its modeled network term is removed when projecting linked-input online time.
        strata = defaultdict(list)
        for s in mixer["samples"]:
            key_ = (s["rtt_ms"], s["bw_mbps"], s["threads"], s["source_sha256"], json.dumps(s["platform"]))
            strata[key_].append(s)
        mixer["matched_timing"] = []
        for (ms, bw, threads, digest, platform), runs in strata.items():
            online = median(r["online_s"] for r in runs)
            timing = dict(rtt_ms=ms, bw_mbps=bw, reps=len(runs), threads=threads,
                          source_sha256=digest, platform=json.loads(platform), median_online_s=online,
                          median_streaming_wall_s=median(r["streaming_wall_s"] for r in runs))
            for name, link in PROFILES.items():
                if link == (bw, ms):
                    timing["matched_network_profile"] = name
                    timing["full_model_online_s_estimate"] = (total["online_wall_s_estimate"][name] +
                        gdn * (online - mixer["standalone"]["online_wall_s_estimate"][name]))
            mixer["matched_timing"].append(timing)
    return record


def end_to_end(files):
    matches = measured_inputs(files)
    rows = [full_prefill(t, mode, matches) for t in LENGTHS for mode in TITLES]
    return dict(schema="day4-full-prefill-cost-v1", rows=rows,
                profiles={k: dict(rtt_ms=ms, aggregate_mbps=bw) for k, (bw, ms) in PROFILES.items()},
                weight_words=dict(hybrid=weight_words(18, 6), pure_softmax=weight_words(0, 24)),
                assumptions=[
                    "One fresh prefill from client token IDs and owner-held weights to client last-token logits. "
                    "18 GDN (16x128) + 6 gated GQA vs 24 gated GQA (8 Q/2 KV x 256, 64 rotary coordinates). "
                    "Both have hidden 1024, SwiGLU 3584, vocab 248320 and tied embeddings.",
                    "Explicit embedding protocol: local unscaled dense one-hot token rows, private matrix lookup. "
                    "Each owner sends its masked inputs to its peer once (8 online B and 24 dealer B per word). "
                    "The dealer gives the owner the mask and one share, and the peer the other share. "
                    "All masked weights provisioned once per prefill; tied table counted once. "
                    "Model owner precomputes decay constants. Return all last-token logits to the client.",
                    "WY and native-shape causal softmax price concrete gate records and per-wire packing from "
                    "the Day 3/4 C++ schedule. All WY shapes use b=128, f=16. 16K is an extrapolation. "
                    "Frontend, norm, FFN and other projection/gating stages reuse Day 1b logical packed "
                    "SIGMA/FuseFSS-style keys/correlations, rounded to bytes per party per component. "
                    "The linked bilinear primitive budgets one correction word per output. "
                    "The linked representation and its seed/mask contract are assumed across boundaries.",
                    "Online bytes sum both directions once. Dealer bytes total both recipients; per-party "
                    "mean is total/2. Input provisioning can be asymmetric. Excludes unpriced bootstrap seeds, "
                    "packet headers, CPU, dealer generation/distribution time, tokenization and sampling.",
                    "Table times are network-only estimates: aggregate bits / aggregate bitrate + rounds × RTT. Sequential "
                    "layers; branch depths and independent heads are batched. TCP rows replace the exact "
                    "standalone length/mode. The linked WY kernel removes one public input opening. "
                    "The JSON also reports a separate timing projection: it substitutes 18 times the median observed party online time "
                    "for 18 standalone network terms; other components remain network-only. Streaming "
                    "wall times include prep/IPC and are reported separately. No full-model 2PC timer."])


def end_table(data):
    lines = ["| T | Model | Online GB | Rounds | Dealer TB (both) | LAN10 s | WAN1 s | WAN0.1 s | WAN1_100ms s |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["rows"]:
        m = row["total"]
        values = [str(row["T"]), TITLES[row["model"]], f"{m['online_bytes']/1e9:.3f}", str(m["online_rounds"]),
                  f"{m['dealer_bytes_total']/1e12:.3f}", *(f"{s:.2f}" for s in m["online_wall_s_estimate"].values())]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day3-json", type=Path, action="append", default=[], help="Day 3 TCP checkpoint, repeatable")
    p.add_argument("--day4-json", type=Path, action="append", default=[], help="Day 4 TCP checkpoint, repeatable")
    p.add_argument("--json", action="store_true", help="emit complete end-to-end JSON on stdout")
    p.add_argument("--out", type=Path, help="write complete end-to-end JSON to a fresh file")
    p.add_argument("--check", action="store_true", help="check the colocated audit JSON and Markdown reports")
    args = p.parse_args()
    files = [("day3", x) for x in args.day3_json] + [("day4", x) for x in args.day4_json]
    data = end_to_end(files)
    if args.out:
        with args.out.open("x") as out:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print("\n".join(data["assumptions"]))
        print(end_table(data))
        print("Breakdown (online GB / dealer TB / rounds)")
        for row in data["rows"]:
            print(row["T"], row["model"], "  ".join(
                f"{g} {v['online_bytes']/1e9:.3f}/{v['dealer_bytes_total']/1e12:.3f}/{v['online_rounds']}"
                for g, v in row["groups"].items()))
    # With the archival inputs installed, retain the existing report-generation and --check entry points.
    # A staged remote runner with only the Python sources can always compute the end-to-end table.
    root = Path(__file__).resolve().parent
    archive_tools = ("audit_benchmark_reports.py", "run_day3_bench.py", "run_day4_bench.py",
                     "day3_gdn_2pc_batched.cpp")
    if args.check or (not (files or args.json or args.out) and all((root / f).is_file() for f in archive_tools)):
        import audit_benchmark_reports as audit
        if args.check or all((root / f).is_file() for f in audit.FILES):
            archived = make_ledger()
            require(len(archived["rows"]) == len(data["rows"]), "model coverage differs")
            for linked, full in zip(archived["rows"], data["rows"]):
                require((linked["T"], linked["mode"]) == (full["T"], full["model"]), "model identity differs")
                io = full["groups"]["Embedding / I/O"]
                for key, total_key in (("online_B", "online_bytes"), ("offline_dealer_B", "dealer_bytes_total")):
                    require(full["total"][total_key] == linked[key] + io[total_key], "model I/O reconciliation")
            archived["end_to_end"] = data
            narrative = report(archived) + "\n## Private token IDs to client logits\n\n"
            narrative += "\n\n".join(data["assumptions"]) + "\n\n" + end_table(data) + "\n"
            for ext, content in (("json", json.dumps(archived, indent=2) + "\n"), ("md", narrative)):
                path = root / f"day4_full_model_ledger.{ext}"
                if args.check:
                    require(path.read_text() == content, f"stale {path.name}")
                else:
                    path.write_text(content)


if __name__ == "__main__":
    main()
