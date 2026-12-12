"""Pinned Qwen3.5 text-only FP32 prefill and Day 1b signed-ring WY probe.

The native path follows Transformers v5.3.0, with eager attention tiled along
queries to bound memory. The probe processes unpadded text without a KV cache.
"""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np

if importlib.util.find_spec("torch") is not None:
    import torch
    from torch import nn
    from torch.nn import functional as F
else:
    torch = nn = F = None

Module = nn.Module if nn is not None else object
REVISION = "2b48083dfa97c3cbf0220cf1a5e6cffe0a511157"
SHARD = "model.safetensors-00001-of-00001.safetensors"
TEXT_PREFIX = "model.language_model."
LAYOUT = ["linear_attention"] * 3 + ["full_attention"]
BLOCKS = (16, 32, 64, 128)
FRACS = (12, 14, 16)
TOPOLOGIES = ("serial", "hybrid-2", "tree")
LENGTHS = (512, 2048, 8192)
DATASETS = ("yelp_polarity", "ag_news")


class Ring64:
    """Signed ring with half-up rounding and exact checked wrap accounting."""

    def __init__(self, fractional_bits):
        self.scale = 1 << fractional_bits
        self.wraps = 0
        self.checked = 0

    @staticmethod
    def magnitude(x):
        return max(abs(int(x.min())), abs(int(x.max())))

    def narrow(self, x, bound):
        x = np.asarray(x)
        self.checked += x.size
        if bound <= (1 << 63) - 1:
            return x.astype(np.int64, copy=False)
        self.wraps += int(np.count_nonzero((x < -(1 << 63)) | (x >= 1 << 63)))
        return np.asarray((x + (1 << 63)) % (1 << 64) - (1 << 63), dtype=np.int64)

    def encode(self, x):
        scaled = np.floor(np.asarray(x, dtype=np.float64) * self.scale + 0.5)
        if not np.isfinite(scaled).all() or np.any(scaled < -(1 << 63)) or np.any(scaled >= 1 << 63):
            raise ValueError("Non-finite or out-of-range fixed-point input")
        self.checked += scaled.size
        return scaled.astype(np.int64)

    def add(self, a, b, subtract=False):
        bound = self.magnitude(a) + self.magnitude(b)
        if bound >= 1 << 63:
            a, b = a.astype(object), b.astype(object)
        return self.narrow(a - b if subtract else a + b, bound)

    def rescale(self, raw, bound):
        signed = self.narrow(raw, bound)
        half = self.scale // 2
        shifted_bound = min(bound, 1 << 63) + half
        if shifted_bound >= 1 << 63:
            signed = signed.astype(object)
        return self.narrow(signed + half, shifted_bound) // self.scale

    def mul(self, a, b):
        bound = self.magnitude(a) * self.magnitude(b)
        if bound >= 1 << 63:
            a, b = a.astype(object), b.astype(object)
        return self.rescale(a * b, bound)

    def mat(self, a, b):
        bound = self.magnitude(a) * self.magnitude(b) * a.shape[-1]
        if bound <= (1 << 53) and a.shape[-1] >= 8:
            # Integer products and every possible partial sum are representable
            # in binary64 under this bound. BLAS therefore returns an exact
            # integer dot product, even if it reorders the accumulation.
            # Some Accelerate builds leave irrelevant FP status flags set.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                dot = a.astype(np.float64) @ b.astype(np.float64)
            if not np.isfinite(dot).all():
                raise ArithmeticError("Non-finite result in bounded exact BLAS dot")
            raw = dot.astype(np.int64)
        elif bound >= 1 << 63:
            raw = a.astype(object) @ b.astype(object)
        else:
            raw = a @ b
        return self.rescale(raw, bound)


def transpose(x):
    return x.swapaxes(-1, -2)


def decay_products(alpha, multiply, one):
    """All causal intervals, including the decay from the incoming state."""
    b = alpha.shape[-1]
    # Row i+1, column j uses the interval (j,i+1], including column zero.
    decay = np.zeros((*alpha.shape[:-1], b + 1, b + 1), dtype=alpha.dtype)
    diag = np.arange(b + 1)
    decay[..., diag, diag] = one
    decay[..., diag[1:], diag[:-1]] = alpha
    for width in range(2, b + 1):
        lo = diag[:b + 1 - width]
        mid = lo + width // 2
        hi = lo + width
        decay[..., hi, lo] = multiply(decay[..., hi, mid], decay[..., mid, lo])
    return decay[..., 1:, 1:], decay[..., 1:, 0]


def wy_coefficients(q, k, v, alpha, beta, mat, mul, one):
    decay, p = decay_products(alpha, mul, one)
    alpha_key = mul(p[..., None], k)
    beta_column = beta[..., None]
    lower = np.tril(mul(beta_column, mul(decay, mat(k, transpose(k)))), -1)
    rhs = np.concatenate((mul(beta_column, v), mul(beta_column, alpha_key)), axis=-1)
    right = transpose(mul(decay[..., -1, :, None], k))
    qp = mul(p[..., None], q)
    read = mul(decay, mat(q, transpose(k)))
    return lower, rhs, right, qp, read, p[..., -1, None, None]


def inverse_unit(lower, ring):
    """Rounded recursive inverse of the unit lower-triangular system."""
    size = lower.shape[-1]
    if size == 1:
        return np.full_like(lower, ring.scale)
    mid = size // 2
    diagonal = inverse_unit(np.stack((lower[..., :mid, :mid], lower[..., mid:, mid:])), ring)
    a, d = diagonal
    c = ring.add(np.zeros_like(a), ring.mat(d, ring.mat(lower[..., mid:, :mid], a)), subtract=True)
    return np.concatenate((np.concatenate((a, np.zeros_like(a)), axis=-1),
                           np.concatenate((c, d), axis=-1)), axis=-2)


@dataclass
class Affine:
    gamma: np.ndarray
    left: np.ndarray
    right: np.ndarray
    bias: np.ndarray

    def apply(self, state, ring):
        if self.right is None:
            return ring.add(ring.mat(self.left, state), self.bias)
        return self.apply_thin(state, ring.mat(self.right, state), ring)

    def apply_thin(self, state, projected, ring):
        return ring.add(ring.add(ring.mul(self.gamma, state), ring.mat(self.left, projected)), self.bias)

    def dense(self, ring):
        if self.right is None:
            return self.left
        ident = np.eye(self.left.shape[-2], dtype=np.int64)
        return ring.add(self.gamma * ident, ring.mat(self.left, self.right))


def compose(earlier, later, ring):
    """Chronological composition with a public rank cap."""
    offset = later.apply(earlier.bias, ring)
    dk = earlier.left.shape[-2]
    if (earlier.right is None or later.right is None
            or earlier.left.shape[-1] + later.left.shape[-1] >= dk):
        return Affine(None, ring.mat(later.dense(ring), earlier.dense(ring)), None, offset)
    cross = ring.mat(later.right, earlier.left)
    first = ring.add(ring.mul(later.gamma, earlier.left), ring.mat(later.left, cross))
    second = ring.mul(earlier.gamma, later.left)
    return Affine(ring.mul(earlier.gamma, later.gamma),
                  np.concatenate((first, second), axis=-1),
                  np.concatenate((earlier.right, later.right), axis=-2), offset)


def affines_by_chunk(gamma, left, w, bias):
    return [Affine(gamma[:, i], left[:, i], w[:, i], bias[:, i]) for i in range(w.shape[1])]


def carry_states(leaves, initial, topology, ring):
    states = []

    def build(start, end, summarize):
        if end - start == 1:
            return (leaves[start],)
        mid = (start + end) // 2
        left, right = build(start, mid, True), build(mid, end, summarize)
        return (compose(left[0], right[0], ring) if summarize else None, left, right)

    def descend(node, state, zero):
        if len(node) == 1:
            states.append(state)
            return
        _, left, right = node
        descend(left, state, zero)
        descend(right, left[0].bias if zero else left[0].apply(state, ring), False)

    group_size = len(leaves) if topology == "tree" else min(len(leaves), 1 << int(topology[-1]))
    state = initial
    for start in range(0, len(leaves), group_size):
        end = min(len(leaves), start + group_size)
        has_next = end < len(leaves)
        node = build(start, end, has_next)
        descend(node, state, start == 0)
        if has_next:
            state = node[0].bias if start == 0 else node[0].apply(state, ring)
    return np.stack(states, axis=1)


def fixed_wy(q, k, v, alpha, beta, block, frac, topologies):
    """Inputs are [heads,tokens,dim] after the native kernel's normalization."""
    length = q.shape[1]
    pad = (-length) % block
    ring = Ring64(frac)

    def split(x, fill=0):
        padding = [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2)
        return ring.encode(np.pad(x, padding, constant_values=fill)).reshape(
            x.shape[0], -1, block, *x.shape[2:])

    lower, rhs, r, qp, c, gamma = wy_coefficients(
        split(q), split(k), split(v), split(alpha, 1), split(beta), ring.mat, ring.mul, ring.scale)
    solved = ring.mat(inverse_unit(lower, ring), rhs)
    dv = v.shape[-1]
    y, w = solved[..., :dv], solved[..., dv:]
    # End state of the last chunk has no consumer in a prefill.
    bias = np.zeros((*w.shape[:2], k.shape[-1], dv), dtype=np.int64)
    if w.shape[1] > 1:
        bias[:, :-1] = ring.mat(r[:, :-1], y[:, :-1])
    leaves = affines_by_chunk(gamma, -r, w, bias)
    initial = np.zeros((q.shape[0], k.shape[-1], dv), dtype=np.int64)
    shared_work = (ring.wraps, ring.checked)
    results = {}
    for topology in topologies:
        ring.wraps, ring.checked = shared_work
        if topology == "serial":
            start = initial
            states, projected = [start], [np.zeros_like(y[:, 0])]
            for idx, leaf in enumerate(leaves[:-1]):
                start = leaf.bias if idx == 0 else leaf.apply_thin(start, projected[-1], ring)
                states.append(start)
                projected.append(ring.mat(w[:, idx + 1], start))
            state = np.stack(states, axis=1)
            ws = np.stack(projected, axis=1)
        else:
            state = carry_states(leaves, initial, topology, ring)
            ws = np.zeros_like(y)
            if w.shape[1] > 1:
                ws[:, 1:] = ring.mat(w[:, 1:], state[:, 1:])
        result = ring.mat(c, ring.add(y, ws, subtract=True))
        if w.shape[1] > 1:
            result[:, 1:] = ring.add(result[:, 1:], ring.mat(qp[:, 1:], state[:, 1:]))
        out = result.reshape(q.shape[0], -1, dv)[:, :length].astype(np.float64) / ring.scale
        results[topology] = (out, ring.wraps, ring.checked)
    return results


def fp64_reference(q, k, v, alpha, beta, norm_stride=None):
    q, k, v, alpha, beta = (np.asarray(x, dtype=np.float64) for x in (q, k, v, alpha, beta))
    state = np.zeros((q.shape[0], k.shape[-1], v.shape[-1]))
    out = np.empty_like(v)
    spectral, infinity = [], []
    for t in range(q.shape[1]):
        kt, qt = k[:, t], q[:, t]
        state *= alpha[:, t, None, None]
        delta = (v[:, t] - np.einsum("hi,hij->hj", kt, state)) * beta[:, t, None]
        state += kt[..., None] * delta[:, None, :]
        out[:, t] = np.einsum("hi,hij->hj", qt, state)
        if norm_stride and (t % norm_stride == 0 or t == q.shape[1] - 1):
            spectral.extend(np.linalg.svd(state, compute_uv=False)[:, 0])
            infinity.extend(np.max(np.abs(state).sum(axis=-1), axis=-1))
    return out, np.asarray(spectral), np.asarray(infinity)


def unit_l2(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def kernel_layout(q, k, v, g, beta):
    q, k = unit_l2(q), unit_l2(k)
    q, k, v, g, beta = (x.transpose(1, 2).contiguous().float() for x in (q, k, v, g, beta))
    return q * (q.shape[-1] ** -0.5), k, v, g, beta


def torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64):
    """FP32 text prefill specialization of the v5.3.0 Torch fallback."""
    q, k, v, g, beta = kernel_layout(q, k, v, g, beta)
    batch, heads, length, dk = q.shape
    dv = v.shape[-1]
    pad = (-length) % chunk_size

    def partition(x):
        x = F.pad(x, (0, 0, 0, pad)) if x.ndim == 4 else F.pad(x, (0, pad))
        return x.reshape(batch, heads, -1, chunk_size, *x.shape[3:])

    q, k, v, g, beta = (partition(x) for x in (q, k, v, g, beta))
    prefix = g.cumsum(-1)
    interval = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).tril().exp().tril()
    key_beta = k * beta.unsqueeze(-1)
    inverse = -((key_beta @ k.transpose(-1, -2)) * interval).tril(-1)
    for i in range(1, chunk_size):
        row = inverse[..., i, :i].clone()
        inverse[..., i, :i] = row + (row.unsqueeze(-1) * inverse[..., :i, :i]).sum(-2)
    inverse = inverse + torch.eye(chunk_size, dtype=q.dtype, device=q.device)
    values = inverse @ (v * beta.unsqueeze(-1))
    key_prefix = inverse @ (key_beta * prefix.exp().unsqueeze(-1))
    state = v.new_zeros((batch, heads, dk, dv))
    out = torch.empty_like(values)
    for i in range(q.shape[2]):
        qi, ki = q[:, :, i], k[:, :, i]
        local = ((qi @ ki.transpose(-1, -2)) * interval[:, :, i]).tril()
        innovation = values[:, :, i] - key_prefix[:, :, i] @ state
        read = (qi * prefix[:, :, i, :, None].exp()) @ state
        out[:, :, i] = read + local @ innovation
        last = prefix[:, :, i, -1:, None]
        weighted_key = ki * (last - prefix[:, :, i, :, None]).exp()
        state = state * last.exp() + weighted_key.transpose(-1, -2) @ innovation
    return out.reshape(batch, heads, -1, dv)[:, :, :length].transpose(1, 2).contiguous()


def torch_recurrent_gated_delta_rule(q, k, v, g, beta):
    q, k, v, g, beta = kernel_layout(q, k, v, g, beta)
    alpha = g.exp()
    state = v.new_zeros((*v.shape[:2], k.shape[-1], v.shape[-1]))
    out = torch.empty_like(v)
    for t in range(q.shape[2]):
        kt = k[:, :, t, :, None]
        state = state * alpha[:, :, t, None, None]
        pred = (state * kt).sum(dim=-2)
        delta = (v[:, :, t] - pred) * beta[:, :, t, None]
        state = state + kt * delta.unsqueeze(-2)
        out[:, :, t] = (state * q[:, :, t, :, None]).sum(dim=-2)
    return out.transpose(1, 2).contiguous()


class RMSNorm(Module):
    def __init__(self, dim, eps, gated=False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim) if gated else torch.zeros(dim))

    def forward(self, x, gate=None):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        if gate is None:
            return (normalized * (1 + self.weight.float())).type_as(x)
        return (normalized.type_as(x) * self.weight * F.silu(gate.float())).type_as(x)


class GDN(Module):
    def __init__(self, cfg):
        super().__init__()
        self.kh, self.vh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.dk, self.dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        keys, values = self.dk * self.kh, self.dv * self.vh
        self.split = (keys, keys, values)
        hidden, conv_width = cfg.hidden_size, sum(self.split)
        kw = cfg.linear_conv_kernel_dim
        self.conv1d = nn.Conv1d(conv_width, conv_width, kw, padding=kw - 1, groups=conv_width, bias=False)
        self.in_proj_qkv = nn.Linear(hidden, conv_width, bias=False)
        self.in_proj_z = nn.Linear(hidden, values, bias=False)
        self.in_proj_a = nn.Linear(hidden, self.vh, bias=False)
        self.in_proj_b = nn.Linear(hidden, self.vh, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.vh))
        self.dt_bias = nn.Parameter(torch.ones(self.vh))
        self.norm = RMSNorm(self.dv, cfg.rms_norm_eps, gated=True)
        self.out_proj = nn.Linear(values, hidden, bias=False)

    def forward(self, x, kernel):
        batch, length, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        q, k, v = F.silu(self.conv1d(qkv)[..., :length]).transpose(1, 2).split(self.split, dim=-1)
        q, k = (a.reshape(batch, length, self.kh, self.dk) for a in (q, k))
        if self.kh != self.vh:
            q, k = (a.repeat_interleave(self.vh // self.kh, dim=2) for a in (q, k))
        v = v.reshape(batch, length, self.vh, self.dv)
        z = self.in_proj_z(x).reshape(-1, self.dv)
        beta = self.in_proj_b(x).sigmoid()
        log_decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        core = kernel(q, k, v, log_decay, beta).reshape(-1, self.dv)
        return self.out_proj(self.norm(core, z).reshape(batch, length, -1))


def rotate(x, cos, sin):
    end = cos.shape[-1]
    a, b = x[..., :end].chunk(2, dim=-1)
    rotated = torch.cat((-b, a), dim=-1)
    return torch.cat((x[..., :end] * cos + rotated * sin, x[..., end:]), dim=-1)


class Attention(Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.kv_heads, self.dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.dim, cfg.rms_norm_eps)

    def forward(self, x, positions, cos, sin):
        batch, length, _ = x.shape
        q, gate = self.q_proj(x).reshape(batch, length, self.heads, 2 * self.dim).chunk(2, dim=-1)
        k, v = (p(x).reshape(batch, length, self.kv_heads, self.dim) for p in (self.k_proj, self.v_proj))
        q = rotate(self.q_norm(q).transpose(1, 2), cos, sin)
        k = rotate(self.k_norm(k).transpose(1, 2), cos, sin)
        groups = self.heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.transpose(1, 2).repeat_interleave(groups, dim=1)
        result = torch.empty_like(q)
        for start in range(0, length, 256):
            stop = min(start + 256, length)
            scores = (q[:, :, start:stop] @ k[:, :, :stop].transpose(-1, -2)) * self.dim**-0.5
            causal = positions[:stop] > positions[start:stop, None]
            probs = scores.masked_fill_(causal, float("-inf")).softmax(-1, dtype=torch.float32)
            result[:, :, start:stop] = probs @ v[:, :, :stop]
        gated = result.transpose(1, 2).reshape(batch, length, -1) * gate.reshape(batch, length, -1).sigmoid()
        return self.o_proj(gated)


class MLP(Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(Module):
    def __init__(self, cfg, kind):
        super().__init__()
        self.kind = kind
        if kind == "linear_attention":
            self.linear_attn = GDN(cfg)
        elif kind == "full_attention":
            self.self_attn = Attention(cfg)
        else:
            raise ValueError(f"Unexpected layer type {kind}")
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, rotary, gdn_kernel):
        normalized = self.input_layernorm(x)
        if self.kind == "linear_attention":
            x = x + self.linear_attn(normalized, gdn_kernel)
        else:
            x = x + self.self_attn(normalized, *rotary)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextBackbone(Module):
    def __init__(self, cfg):
        super().__init__()
        self.rotary_dim = int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"])
        self.theta = cfg.rope_parameters["rope_theta"]
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, kind) for kind in cfg.layer_types)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def hidden(self, ids, gdn_kernel=None):
        x = self.embed_tokens(ids)
        pos = torch.arange(ids.shape[-1], device=x.device)
        # The three MRoPE position axes coincide for unpadded text-only inputs.
        dim = torch.arange(0, self.rotary_dim, 2, dtype=torch.int64, device=x.device)
        inverse = 1.0 / (self.theta ** (dim.float() / self.rotary_dim))
        freq = pos.float()[:, None] * inverse
        phases = torch.cat((freq, freq), dim=-1)
        rotary = (pos, phases.cos(), phases.sin())
        for idx, layer in enumerate(self.layers):
            def kernel(*args):
                if gdn_kernel is None:
                    return torch_chunk_gated_delta_rule(*args)
                return gdn_kernel(idx, *args)
            x = layer(x, rotary, kernel)
        return self.norm(x)

    def forward(self, ids, gdn_kernel=None):
        last = self.hidden(ids, gdn_kernel)[:, -1]
        return F.linear(last, self.embed_tokens.weight)


def check_config(root):
    expected = {
        "hidden_size": 1024, "intermediate_size": 3584, "vocab_size": 248320,
        "layer_types": LAYOUT * 6, "num_hidden_layers": 24, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 256, "linear_num_key_heads": 16,
        "linear_num_value_heads": 16, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "eos_token_id": 248044, "rms_norm_eps": 1e-6,
        "attention_bias": False, "attention_dropout": 0.0, "attn_output_gate": True,
        "tie_word_embeddings": True, "hidden_act": "silu", "model_type": "qwen3_5_text",
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "rope_type": "default", "rope_theta": 10000000,
                            "partial_rotary_factor": 0.25},
    }
    data = root["text_config"]
    unexpected = {k: data.get(k) for k, v in expected.items() if data.get(k) != v}
    if unexpected or root.get("model_type") != "qwen3_5" or root.get("tie_word_embeddings") is not True:
        raise ValueError(f"Unexpected pinned config fields: {unexpected}")
    return SimpleNamespace(**data)


def strict_load(model, checkpoint):
    tensors = {k[len(TEXT_PREFIX):]: v for k, v in checkpoint.items() if k.startswith(TEXT_PREFIX)}
    expected = model.state_dict()
    missing = expected.keys() - tensors.keys()
    extra = tensors.keys() - expected.keys()
    other = [k for k in checkpoint if not k.startswith((TEXT_PREFIX, "model.visual.", "mtp."))]
    bad_shapes = [k for k in expected.keys() & tensors.keys() if expected[k].shape != tensors[k].shape]
    if missing or extra or other or bad_shapes:
        raise ValueError(f"Checkpoint mismatch: missing={sorted(missing)}, extra={sorted(extra)}, "
                         f"unexpected={sorted(other)}, shape={sorted(bad_shapes)}")
    model.load_state_dict({k: v.float() for k, v in tensors.items()}, strict=True, assign=True)
    return len(tensors)


def load_model(directory):
    from safetensors.torch import load_file

    cfg = check_config(json.loads((directory / "config.json").read_text()))
    with torch.device("meta"):
        model = TextBackbone(cfg)
    count = strict_load(model, load_file(str(directory / SHARD), device="cpu"))
    print(f"Loaded {count} text tensors, 0 missing keys, FP32, tied logits", flush=True)
    print("Layer layout (zero-based): " + " ".join(f"{i}:{t}" for i, t in enumerate(cfg.layer_types)), flush=True)
    return model.eval(), cfg, count


def cached_text(cache, dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = [
        p for p in cache.rglob("*")
        if p.suffix in (".arrow", ".parquet") and p.is_file() and "train" in p.name.lower()
        and (dataset in str(p.relative_to(cache)).lower().replace("-", "_"))
    ]
    # Prefer a single Arrow build if present, otherwise a single parquet
    # directory. Avoid treating duplicate cache versions as additional data.
    groups = {(p.parent, p.suffix) for p in paths}
    if not groups:
        raise FileNotFoundError(f"No cached train Arrow/parquet files for {dataset} in {cache}")
    folder, suffix = min(groups, key=lambda item: (item[1] != ".arrow", str(item[0])))
    files = sorted(p for p in paths if p.parent == folder and p.suffix == suffix)
    for path in files:
        if suffix == ".parquet":
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
                yield from batch.column(0).to_pylist()
        else:
            with pa.memory_map(str(path), "r") as stream:
                try:
                    reader = pa.ipc.open_stream(stream)
                except pa.ArrowInvalid:
                    stream.seek(0)
                    reader = pa.ipc.open_file(stream)
                batches = reader if hasattr(reader, "__iter__") else (
                    reader.get_batch(i) for i in range(reader.num_record_batches))
                for batch in batches:
                    column = batch.schema.get_field_index("text")
                    if column < 0:
                        raise ValueError(f"Missing text column in {path.name}")
                    yield from batch.column(column).to_pylist()


def sequences(cache, tokenizer, eos, lengths, counts, seed):
    from itertools import islice

    rng = random.Random(seed)
    pools = []
    for dataset in DATASETS:
        docs = [x for x in islice(cached_text(cache, dataset), 8192) if x and x.strip()]
        rng.shuffle(docs)
        pools.append(iter(docs))
    for length, count in zip(lengths, counts):
        for index in range(count):
            tokens = []
            source = (index + rng.randrange(len(pools))) % len(pools)
            while len(tokens) < length:
                try:
                    doc = next(pools[source])
                except StopIteration as exc:
                    raise RuntimeError("Cached dataset sampling pool exhausted") from exc
                tokens.extend(tokenizer.encode(doc, add_special_tokens=False).ids)
                tokens.append(eos)
                source = (source + 1) % len(pools)
            ids = np.asarray(tokens[:length], dtype="<i4")
            yield length, index, ids.astype(np.int64), hashlib.sha256(ids.tobytes()).hexdigest()


def coefficient_stats(q, k, v, alpha, beta):
    def partition(x):
        return x.reshape(x.shape[0], -1, 64, *x.shape[2:])

    inputs = tuple(np.asarray(x, dtype=np.float64) for x in (q, k, v, alpha, beta))
    lower, rhs, *_ = wy_coefficients(
        *(partition(x) for x in inputs), np.matmul, np.multiply, 1)
    i, j = np.tril_indices(64, -1)
    reference, spectral, infinity = fp64_reference(*inputs, norm_stride=128)
    stats = {key: quantiles(value, (0, 1, 50, 99, 100))
             for key, value in (("abs_q", np.abs(q)), ("abs_k", np.abs(k)), ("abs_v", np.abs(v)),
                                ("alpha", alpha), ("beta", beta), ("abs_L_strict", np.abs(lower[..., i, j])),
                                ("abs_B", np.abs(rhs)), ("state_spectral", spectral), ("state_inf", infinity))}
    stats["alpha_fp32_zero_count"] = int(np.count_nonzero(alpha == 0))
    stats["alpha_le_2^-16_count"] = int(np.count_nonzero(alpha <= 2**-16))
    stats["state_samples"] = spectral.size
    return reference, stats


def quantiles(x, points):
    value = np.asarray(x)
    if not np.isfinite(value).all():
        raise ValueError("Non-finite probe values")
    return {("min" if p == 0 else "max" if p == 100 else f"p{p}"): float(q)
            for p, q in zip(points, np.percentile(value, points))}


def probe_layer(output, kernel_inputs, fixed_heads):
    recurrence = torch_recurrent_gated_delta_rule(*kernel_inputs)
    delta = float((output - recurrence).abs().max())
    q, k, v, g, beta = kernel_layout(*kernel_inputs)
    inputs = tuple(x[0].numpy() for x in (q, k, v, g.exp(), beta))
    reference, stats = coefficient_stats(*inputs)
    grids = []
    if fixed_heads:
        subset = tuple(x[fixed_heads] for x in inputs)
        truth = reference[fixed_heads]
        norm = np.linalg.norm(truth, axis=-1)
        for f in FRACS:
            for b in BLOCKS:
                for plan, (out, wraps, checked) in fixed_wy(*subset, b, f, TOPOLOGIES).items():
                    error = np.linalg.norm(out - truth, axis=-1)
                    # An exact zero reference has no relative error denominator.
                    nonzero = norm > 0
                    metrics = (quantiles(error[nonzero] / norm[nonzero], (50, 95, 99, 100))
                               if nonzero.any() else None)
                    grids.append({"f": f, "b": b, "carry": plan, "heads": fixed_heads,
                                  "relative_l2": metrics, "wraps": wraps, "checked_ring_values": checked,
                                  "zero_reference_count": int((~nonzero).sum()),
                                  "zero_reference_max_abs_l2": float(error[~nonzero].max(initial=0))})
    return {"fp32_chunk_vs_recurrent_max_abs": delta, "passes_fp32": delta < 1e-4,
            "coefficient_quantiles": stats, "fixed_point": grids}


def fixed_kernel(block, totals):
    def execute(_, *args):
        q, k, v, g, beta = kernel_layout(*args)
        batch, heads, length, dv = v.shape
        inputs = tuple(x.reshape(batch * heads, length, *x.shape[3:]).numpy()
                       for x in (q, k, v, g.exp(), beta))
        out, wraps, checked = fixed_wy(*inputs, block, 16, ("serial",))["serial"]
        totals["wraps"] += wraps
        totals["checked_ring_values"] += checked
        totals["replaced_gdn_layers"] += 1
        return torch.from_numpy(out.reshape(batch, heads, length, dv)).to(v).transpose(1, 2).contiguous()
    return execute


def logits_scores(reference, actual):
    ref, got = (x.double().flatten() for x in (reference, actual))
    ref_top = ref.topk(5).indices.tolist()
    got_top = got.topk(5).indices.tolist()
    return {"logit_cosine": float(F.cosine_similarity(ref, got, dim=0)),
            "max_abs_logit_diff": float((ref - got).abs().max()),
            "top1_agreement": int(ref_top[0] == got_top[0]),
            "top5_set_agreement": int(set(ref_top) == set(got_top)),
            "top5_overlap_fraction": len(set(ref_top) & set(got_top)) / 5,
            "reference_top1_in_fixed_top5": int(ref_top[0] in got_top)}


def run(args):
    if torch is None:
        raise RuntimeError("The real probe requires PyTorch")
    from tokenizers import Tokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model, cfg, tensors = load_model(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    layers = [idx for idx, kind in enumerate(cfg.layer_types) if kind == "linear_attention"]
    sampled = [layers[i] for i in (0, len(layers) // 2, len(layers) - 1)]
    result = {"revision": REVISION, "torch": torch.__version__, "numpy": np.__version__,
              "threads": args.threads, "seed": args.seed, "layer_layout": cfg.layer_types,
              "loaded_text_tensors": tensors, "missing_text_keys": 0,
              "sampled_gdn_layers_zero_based": sampled, "lengths": LENGTHS, "counts": args.counts,
              "calibration_per_long_length": args.calibration_count,
              "fidelity_per_short_length": args.fidelity_count, "fixed_grid_heads": [0, 8],
              "matrix_norm_stride": 128, "sequences": []}
    start = time.monotonic()
    with torch.inference_mode():
        for length, index, ids, digest in sequences(args.text_cache, tokenizer, cfg.eos_token_id,
                                                     LENGTHS, args.counts, args.seed):
            record = {"length": length, "index": index, "token_sha256": digest, "layers": {}, "fidelity": {}}
            token_ids = torch.from_numpy(ids)[None]

            def instrument(idx, *inputs):
                native = torch_chunk_gated_delta_rule(*inputs)
                if length >= 2048 and index < args.calibration_count and idx in sampled:
                    record["layers"][str(idx)] = probe_layer(native, inputs, [0, 8])
                return native

            before = time.monotonic()
            native_logits = model(token_ids, instrument)
            if not torch.isfinite(native_logits).all():
                raise RuntimeError("Native text prefill produced non-finite logits")
            record["native_next_token"] = int(native_logits.argmax(-1).item())
            if length != 8192 and index < args.fidelity_count:
                for b in (32, 64):
                    totals = {"wraps": 0, "checked_ring_values": 0, "replaced_gdn_layers": 0}
                    quantized_logits = model(token_ids, fixed_kernel(b, totals))
                    if totals["replaced_gdn_layers"] != len(layers):
                        raise RuntimeError("Fixed model did not replace every GDN layer")
                    record["fidelity"][str(b)] = {**logits_scores(native_logits, quantized_logits), **totals}
            record["wall_seconds"] = time.monotonic() - before
            result["sequences"].append(record)
            print(f"T={length} sequence={index} complete in {record['wall_seconds']:.1f}s", flush=True)
    layer_checks = [layer for seq in result["sequences"] for layer in seq["layers"].values()]
    result["fp32_max_abs"] = max(x["fp32_chunk_vs_recurrent_max_abs"] for x in layer_checks)
    result["passes_fp32"] = all(x["passes_fp32"] for x in layer_checks)
    result["fidelity_means"] = {}
    for length in LENGTHS[:2]:
        result["fidelity_means"][str(length)] = {}
        for b in (32, 64):
            rows = [s["fidelity"][str(b)] for s in result["sequences"]
                    if s["length"] == length and str(b) in s["fidelity"]]
            keys = ("logit_cosine", "top1_agreement", "top5_set_agreement", "top5_overlap_fraction")
            result["fidelity_means"][str(length)][str(b)] = {
                **{k: float(np.mean([row[k] for row in rows])) for k in keys},
                "max_abs_logit_diff": max(row["max_abs_logit_diff"] for row in rows),
                "wraps": sum(row["wraps"] for row in rows), "sequences": len(rows)}
    result["wall_seconds"] = time.monotonic() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"FP32 maximum discrepancy {result['fp32_max_abs']:.8g}. Results: {args.out}")
    return int(not result["passes_fp32"])


def numpy_selftest():
    rng = np.random.default_rng(429)
    q, k, v = (rng.normal(0, 0.15, (2, 263, dim)) for dim in (24, 24, 7))
    a, beta = (rng.uniform(0.6, 1, (2, 263)) for _ in range(2))
    a[:, [0, 15, 16, 31, 63, 127, 255]] = 0
    beta[:, 2] = 0
    reference, _, _ = fp64_reference(q, k, v, a, beta)
    for b in BLOCKS:
        for f in FRACS:
            for got, wraps, count in fixed_wy(q, k, v, a, beta, b, f, TOPOLOGIES).values():
                assert count > 0 and wraps == 0
                assert np.max(np.abs(reference - got)) < 10 / (1 << f)
    ring = Ring64(16)
    assert ring.rescale(np.array([-98304, -32768, 32768, 98304]), 98304).tolist() == [-1, 0, 1, 2]
    a = np.array([[1 << 62, -(1 << 62)]], dtype=np.int64)
    b = np.array([[2], [-2]], dtype=np.int64)
    assert ring.mat(a, b).item() == 0 and ring.wraps == 1
    assert ring.add(np.array([2**63 - 1]), np.array([1])).item() == -(2**63)
    assert ring.wraps == 2
    ring2 = Ring64(16)
    x = rng.integers(-100_000, 100_000, (3, 8, 11))
    y = rng.integers(-100_000, 100_000, (3, 11, 9))
    expected = ((x.astype(object) @ y.astype(object)) + 32768) // 65536
    np.testing.assert_array_equal(ring2.mat(x, y), expected)
    print("NumPy self-test passed (all 36 WY configurations, resets, padding, wraps and exact dot products)")


def tiny_config():
    return SimpleNamespace(
        hidden_size=16, intermediate_size=24, vocab_size=37, layer_types=LAYOUT,
        rms_norm_eps=1e-6, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_parameters={"partial_rotary_factor": 0.5, "rope_theta": 10000},
    )


def torch_selftest():
    torch.manual_seed(83)
    torch.set_num_threads(2)
    cfg = tiny_config()
    source = TextBackbone(cfg).eval()
    for param in source.parameters():
        param.data.mul_(0.4)
    state = {TEXT_PREFIX + k: v for k, v in source.state_dict().items()}
    state["model.visual.fixture"] = torch.zeros(1)
    state["mtp.fixture"] = torch.zeros(1)
    with torch.device("meta"):
        test = TextBackbone(cfg).eval()
    assert strict_load(test, state) == len(source.state_dict())
    corrupt = dict(state)
    corrupt.pop(TEXT_PREFIX + "norm.weight")
    try:
        strict_load(test, corrupt)
    except ValueError as exc:
        assert "missing=['norm.weight']" in str(exc)
    else:
        raise AssertionError("Strict loader accepted a missing weight")
    ids = torch.randint(cfg.vocab_size, (1, 129))
    seen = []

    def reference_hook(idx, *inputs):
        actual = torch_chunk_gated_delta_rule(*inputs)
        reference = torch_recurrent_gated_delta_rule(*inputs)
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-6)
        seen.append(idx)
        return actual

    with torch.inference_mode():
        logits = test(ids, reference_hook)
        torch.testing.assert_close(logits, source(ids), rtol=0, atol=0)
        assert seen == [0, 1, 2]
        for b in (32, 64):
            totals = {"wraps": 0, "checked_ring_values": 0, "replaced_gdn_layers": 0}
            out = test(ids, fixed_kernel(b, totals))
            assert out.shape == (1, cfg.vocab_size) and totals["replaced_gdn_layers"] == 3
            assert totals["wraps"] == 0 and logits_scores(logits, out)["logit_cosine"] > 0.999
        # Tiled eager causal attention must preserve a prefix when future tokens change.
        changed = ids.clone()
        changed[:, 65:] = (changed[:, 65:] + 1) % cfg.vocab_size
        torch.testing.assert_close(test.hidden(ids)[:, :65], test.hidden(changed)[:, :65],
                                   rtol=0, atol=1e-6)
    print(f"PyTorch {torch.__version__} self-test passed (strict load, all blocks, recurrent parity and fixed logits)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--counts", nargs=3, type=int, metavar=("N512", "N2048", "N8192"), default=(16, 16, 4))
    parser.add_argument("--calibration-count", type=int, default=1)
    parser.add_argument("--fidelity-count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5301)
    args = parser.parse_args()
    if args.selftest:
        numpy_selftest()
        if torch is not None:
            torch_selftest()
        else:
            print("PyTorch unavailable. The FP32 backbone test was skipped.")
        return 0
    if not all((args.model_dir, args.text_cache, args.out)):
        parser.error("Real mode requires --model-dir, --text-cache and --out")
    if (min(args.counts) < 1 or args.threads < 1
            or not 1 <= args.calibration_count <= min(args.counts[1:])
            or not 1 <= args.fidelity_count <= min(args.counts[:2])):
        parser.error("Positive thread and sample counts are required, with subsets bounded by --counts")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
