#!/usr/bin/env python3
"""Finite checks for the GDN proof note. Python standard library, no generated files."""
import argparse
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import log2
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
LIMIT = 2**63 - 1


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def tr(a):
    return list(map(list, zip(*a)))


def add(a, b, sign=1):
    return [[x + sign * y for x, y in zip(u, v)] for u, v in zip(a, b)]


def scale(k, a):
    return [[k * x for x in row] for row in a]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mat(a, b):
    return [[dot(u, v) for v in tr(b)] for u in a]


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def cat(a, b):
    return [x + y for x, y in zip(a, b)]


def inverse(lower):
    n = len(lower)
    if n == 1:
        return [[1]]
    h = n // 2
    left = inverse([r[:h] for r in lower[:h]])
    right = inverse([r[h:] for r in lower[h:]])
    inner = mat([r[:h] for r in lower[h:]], left)
    cross = scale(-1, mat(right, inner))
    return cat(left, [[0] * (n-h) for _ in left]) + cat(cross, right)


def intervals(alpha):
    n = len(alpha)
    d = eye(n + 1)
    for span in range(1, n + 1):
        for j in range(n - span + 1):
            i, mid = j + span, j + span // 2
            d[i][j] = alpha[j] if span == 1 else d[i][mid] * d[mid][j]
    return d


def sequential(tokens, x):
    # State has code orientation d_k by d_v.
    out = []
    for q, k, v, a, beta in tokens:
        base = scale(a, x)
        residual = add([v], mat([k], base), -1)
        x = add(base, scale(beta, mat(tr([k]), residual)))
        out.extend(mat([q], x))
    return x, out


def chunk(tokens, x):
    q, k, v, alpha, beta = zip(*tokens)
    b, dk, dv = len(tokens), len(k[0]), len(v[0])
    d = intervals(alpha)
    for i in range(b + 1):
        cumulative = 1
        for j in range(i, -1, -1):
            require(d[i][j] == cumulative, "interval product")
            if j:
                cumulative *= alpha[j-1]
    lower = [[beta[i]*d[i+1][j+1]*dot(k[i], k[j]) if j < i else 0
              for j in range(b)] for i in range(b)]
    rhs = [[beta[i]*u for u in v[i]] + [beta[i]*d[i+1][0]*u for u in k[i]]
           for i in range(b)]
    inv = inverse(lower)
    require(mat(add(eye(b), lower), inv) == eye(b), "unit triangular inverse")
    power, series = eye(b), eye(b)
    for _ in range(1, b):
        power = mat(power, scale(-1, lower))
        series = add(series, power)
    require(series == inv and not any(map(any, mat(power, lower))), "nilpotent series")
    solved = mat(inv, rhs)
    y, w = [r[:dv] for r in solved], [r[dv:] for r in solved]
    require(mat(add(eye(b), lower), solved) == rhs, "two right hand sides")
    keys = tr([[d[b][j+1]*u for u in k[j]] for j in range(b)])
    linear = add(scale(d[b][0], eye(dk)), mat(keys, w), -1)
    bias = mat(keys, y)
    read = [[d[i+1][j+1]*dot(q[i], k[j]) for j in range(b)] for i in range(b)]
    qp = [[d[i+1][0]*u for u in q[i]] for i in range(b)]
    u = mat(w, x)
    output = add(mat(read, add(y, u, -1)), mat(qp, x))
    state = add(mat(linear, x), bias)
    require(state == add(add(scale(d[b][0], x), mat(keys, u), -1), bias),
            "thin/dense carry")
    return (linear, bias), state, output


def compose(left, right):
    a, h = left
    b, j = right
    return mat(b, a), add(mat(b, h), j)


def scan_group(ops, incoming):
    if len(ops) == 1:
        a, h = ops[0]
        return [incoming], add(mat(a, incoming), h), ops[0]
    m = len(ops) // 2
    left, midpoint, a = scan_group(ops[:m], incoming)
    right, end, b = scan_group(ops[m:], midpoint)
    summary = compose(a, b)
    require(end == add(mat(summary[0], incoming), summary[1]), "tree summary")
    return left + right, end, summary


def algebra_checks():
    initial = [[1, -3, 2], [2, 0, -1]]

    def token(i, decay):
        return ([1-i, 2], [(-1)**i, i % 3-1], [i, 2-i, -1],
                decay, Fraction(i % 4, 3))

    for decays in product((0, Fraction(1, 2), 1), repeat=4):
        tokens = [token(i, a) for i, a in enumerate(decays)]
        _, x, y = chunk(tokens, initial)
        require((x, y) == sequential(tokens, initial), "all exact zero patterns")
    # Integer arithmetic followed by reduction is a homomorphism, including at zero divisors.
    for decays in product(range(4), repeat=3):
        tokens = [([1,3], [1+i,2], [3,0,i], a, 2) for i,a in enumerate(decays)]
        _, x, y = chunk(tokens, initial)
        sx, sy = sequential(tokens, initial)
        require([[v % 4 for v in row] for row in x+y] ==
                [[v % 4 for v in row] for row in sx+sy], "WY over Z/4")
    state, ops, states = initial, [], []
    for i in range(19):
        tokens = [token(i+j, (0, 1, Fraction(1, 2))[(i+j) % 3]) for j in range(3)]
        states.append(state)
        op, nxt, readout = chunk(tokens, state)
        require(sequential(tokens, state) == (nxt, readout), "sequential readout")
        pad = ([0, 0], [0, 0], [0, 0, 0], 1, 0)
        op_pad, x_pad, y_pad = chunk(tokens + [pad], state)
        require((op_pad, x_pad, y_pad[:-1]) == (op, nxt, readout), "neutral padding")
        ops.append(op)
        state = nxt
    cursor, got = initial, []
    for i in range(0, len(ops), 8):
        prefix, cursor, _ = scan_group(ops[i:i+8], cursor)
        got.extend(prefix)
    require(got == states and cursor == state, "exclusive prefixes across groups")


def ring_ars(raw, n, f):
    width = n.bit_length() - 1
    low = ((raw + (1 << (f-1))) % n) >> f
    mod = 1 << (width - f)
    return (low - mod if low >= mod//2 else low) % n


def tv(a, b):
    na, nb = sum(a.values()), sum(b.values())
    return sum(abs(Fraction(a[x], na)-Fraction(b[x], nb)) for x in a.keys() | b.keys()) / 2


def local_msg(party, z, mask, offset, n):
    p,u,g,s = z
    a,b,c,d = mask
    return (offset + (party == 0)*(p*u+g*s) - a*u-p*b-c*s-g*d) % n


def view(party, z, masks, c, r, packed, peer, ymask, yopen, n):
    raw = (packed + peer) % n
    # Local readout innovation for a public unit Y and the same U handle.
    fanout = ((2-z[1]) % n, -masks[1] % n)
    share = ((party == 0)*yopen-ymask) % n
    return (z, masks, fanout, c, r, packed, peer, raw, ymask, yopen, share)


def gate_laws(party, secret, z, masks, n=4):
    # Condition on a reachable incoming view. Enumerate ALL outgoing dealer splits,
    # raw masks, and ideal ARS coins. Senders are evaluated separately.
    real, sim = Counter(), Counter()
    full_masks = tuple((zi-xi) % n for zi,xi in zip(z, secret))
    other_masks = tuple((ri-mi) % n for ri,mi in zip(full_masks, masks))
    p,u,g,s = secret
    value = (p*u + g*s) % n
    a,b,c,d = full_masks
    for r, split_c, split_r, out_r, split_out in product(range(n), repeat=5):
        cs = (split_c, (a*b+c*d+r-split_c) % n)
        rs = (split_r, (r-split_r) % n)
        ys = (split_out, (out_r-split_out) % n)
        own = local_msg(party, z, masks, cs[party], n)
        peer = local_msg(1-party, z, other_masks, cs[1-party], n)
        raw = (own + peer) % n
        require(raw == (value+r) % n, "bilinear masked identity")
        opened_y = (ring_ars(raw-r, n, 1) + out_r) % n
        real[view(party,z,masks,cs[party],rs[party],own,peer,ys[party],opened_y,n)] += 1
    for cb, rb, opened, yb, zy in product(range(n), repeat=5):
        own = local_msg(party, z, masks, cb, n)
        sim[view(party,z,masks,cb,rb,own,(opened-own)%n,yb,zy,n)] += 1
    require(tv(real, sim) == 0, "complete conditional hybrid gate view")
    # Compare each output-conditioned view with the actual programmed simulator.
    for assigned in range(n):
        target = Counter({key:v for key,v in real.items() if key[-1] == assigned})
        programmed = Counter()
        for cb, rb, opened, free in product(range(n), repeat=4):
            yb, zy = (free, (assigned+free)%n) if party == 0 else ((-assigned)%n, free)
            own = local_msg(party, z, masks, cb, n)
            programmed[view(party,z,masks,cb,rb,own,(opened-own)%n,yb,zy,n)] += 1
        require(tv(target, programmed) == 0, "conditional output share")


def batched_fanout_laws(party):
    """Producer ARS, then two dependent consumers packed into one opening level.

    Condition on the incoming handles and a fixed admissible corrupt dealer tape.
    The standalone gate test above ranges over the full fresh tape for each gate.
    """
    n = 4
    # A wire is represented here by (clear value, public handle, corrupt mask share).
    w, state, p, gamma = (1,2,1), (2,1,2), (3,1,0), (1,3,2)
    zero = (0,0,0)
    tape = ((2,1,2), (1,2,0), (3,1,3))

    def gate(operands, idx, coins, real):
        z = tuple(wire[1] for wire in operands)
        own_r = tuple(wire[2] for wire in operands)
        cb, rb, yb = tape[idx]
        sent = local_msg(party,z,own_r,cb,n)
        first, second = coins
        if real:
            x = tuple(wire[0] for wire in operands)
            masks = tuple((zv-xv)%n for zv,xv in zip(z,x))
            other = tuple((r-b)%n for r,b in zip(masks,own_r))
            total_c = masks[0]*masks[1]+masks[2]*masks[3]+first
            peer = local_msg(1-party,z,other,(total_c-cb)%n,n)
            raw = (sent+peer)%n
            y = ring_ars(raw-first,n,1)
            zy = (y+second)%n
            require((raw-first)%n == (x[0]*x[1]+x[2]*x[3])%n, "composed raw opening")
        else:
            raw, zy = first, second
            peer = (raw-sent)%n
            y = None
        return (y,zy,yb), (sent,peer,raw,zy,cb,rb,yb)

    def law(real):
        histogram = Counter()
        for coins in product(range(n),repeat=6):
            u, producer = gate((w,state,zero,zero),0,coins[:2],real)
            # A readout product and the fused boundary use exactly the same U.
            _, read = gate((w,u,zero,zero),1,coins[2:4],real)
            _, carry = gate((p,u,gamma,state),2,coins[4:],real)
            # Invertible public packing of the two outgoing and incoming ring words.
            tx, rx = read[0]+n*carry[0], read[1]+n*carry[1]
            histogram[producer,tx,rx,read[2:],carry[2:]] += 1
        return histogram
    require(tv(law(True),law(False)) == 0,"joint two-consumer batched transcript")


def privacy_checks():
    # Rectangular product and a broadcast term, including linked and negative masks.
    p = [[2,-1,0],[1,2,3]]
    u = [[1,-3],[-2,0],[1,2]]
    x = [[1,2],[-1,4]]
    rp,ru,rx = scale(3,p),add(u,scale(2,u)),scale(-2,x)
    gamma, rg = 2, 3
    ro = [[5,3],[1,2]]
    zp,zu,zx = add(p,rp),add(u,ru),add(x,rx)
    zg = gamma+rg
    corr = add(add(mat(rp,ru),scale(rg,rx)),ro)
    opened = add(add(mat(zp,zu),scale(zg,zx)),corr)
    for term in (mat(rp,zu),mat(zp,ru),scale(rg,zx),scale(zg,rx)):
        opened = add(opened,term,-1)
    require(opened == add(add(mat(p,u),scale(gamma,x)),ro), "matrix/broadcast fused decoder")
    n = 4
    for party in range(2):
        # Complete single-input masking law given this party's input share.
        for secret, own_x in product(range(n), repeat=2):
            real, sim = Counter(), Counter()
            for r0,r1 in product(range(n), repeat=2):
                own_r = (r0,r1)[party]
                peer = (secret-own_x+(r1,r0)[party]) % n
                real[own_r, (own_x+own_r)%n, peer, (secret+r0+r1)%n] += 1
            for rb,z in product(range(n), repeat=2):
                sent = (own_x+rb) % n
                sim[rb,sent,(z-sent)%n,z] += 1
            require(tv(real, sim) == 0, "input view")
        for secret in ((1,2,3,0),(2,1,3,1),(0,0,0,0)):
            for z in ((0,2,3,1),(3,1,0,2)):
                gate_laws(party, secret, z, (3,1,2,0))
        batched_fanout_laws(party)
    n = 8
    def pair(x, y, reuse):
        return Counter(((x+a)%n, (y+(a if reuse else b))%n)
                       for a,b in product(range(n), repeat=2))
    require(ring_ars(0,n,2) == ring_ars(1,n,2), "same rounded result in reuse witness")
    bad = tv(pair(0,0,True), pair(0,1,True))
    require(bad == 1 and tv(pair(0,0,False),pair(0,1,False)) == 0, "mask reuse")
    require(tv(pair(0,0,True),pair(0,0,False)) == Fraction(7,8), "reuse vs independent")
    return bad


def round_checks():
    for f in (1,2,3,4):
        scale = 1 << f
        half = scale//2
        def rnd(x):
            return (x+half)//scale
        errors = [(abs(rnd(a+b)*scale-a-b), abs((rnd(a)+rnd(b))*scale-a-b))
                  for a,b in product(range(-scale,scale), repeat=2)]
        require(max(x for x,_ in errors) == half and max(x for _,x in errors) == scale,
                "nearest and double-nearest maxima")
        require(abs(rnd(half)*scale-half) == half and 2*rnd(half)*scale-2*half == scale,
                "tight product witnesses")
        for raw in range(-128,128-half):
            signed = ring_ars(raw,256,f)
            require((signed-256 if signed>=128 else signed) == rnd(raw), "signed ARS")
        require(ring_ars(128-half,256,f) != rnd(128-half), "rounding bias may wrap")
    # All values here are in output ulps. Three later updates each lose 1/4 ulp.
    fused, unfused, exact = 1, 2, Fraction(1)
    for _ in range(3):
        exact += Fraction(1,4)
        fused = (4*fused+1+2)//4
        unfused = (4*unfused+1+2)//4
    require(abs(fused-exact) == Fraction(3,4) and abs(unfused-exact) == Fraction(1,4),
            "later rounding cancellation reverses the local order")
    # Scalar nonexpansive affine recurrence, with separately injected signed defects.
    state = approx = bound = 0
    for a,k,beta,v,defect in [(1,1,1,2,1),(1,0,1,3,-2),(0,1,1,4,-1),
                                (Fraction(1,2),Fraction(1,2),1,2,Fraction(1,4))]:
        m, h = a*(1-beta*k*k), beta*v*k
        state, approx = m*state+h, m*approx+h+defect
        bound = abs(m)*bound+abs(defect)
        require(abs(approx-state) <= bound, "cross-chunk stability")


def schedule(t, block=128):
    # Depth in scaled gates. Every such gate needs one raw plus four shift openings.
    h = block.bit_length()-1
    chunks = (t+block-1)//block
    lower = max(h, 1)+2
    solution = max(lower+2*h, h+2)+1
    keys = h+1
    leaf_dense = max(keys, solution)+1
    leaf_bias = max(keys, solution)+1
    thin = 0

    def apply(op, x):
        nonlocal thin
        dense, bias, is_leaf = op
        if is_leaf:
            thin += 1
            return max(max(x,solution)+2, bias)
        return max(max(dense,x)+1, bias)

    def tree(n, keep):
        if n == 1:
            return (leaf_dense,leaf_bias,True), None, None
        l, r = tree(n//2,True), tree(n-n//2,keep)
        op = (max(l[0][0],r[0][0])+1, apply(r[0],l[0][1]),False) if keep else None
        return op,l,r

    def descend(node, x, zero):
        _,l,r = node
        if l is None:
            return x
        y = l[0][1] if zero else apply(l[0],x)
        return max(descend(l,x,zero),descend(r,max(y,x),False))

    roots = []
    incoming_depth = 0
    for i in range(0,chunks,8):
        more = i+8 < chunks
        r = tree(min(8,chunks-i), more)
        roots.append(r)
        if more:
            incoming_depth = r[0][1] if i == 0 else apply(r[0],incoming_depth)
    last = max(descend(r,incoming_depth,i==0) for i,r in enumerate(roots))
    out = max(solution,last)+2 if chunks>1 else solution+1
    return 1+5*out, thin


class RangeFailure(Exception):
    def __init__(self, name, cap):
        self.name, self.cap = name, cap


class Bounds:
    """Entrywise bounds in integer units. Check BEFORE any rounding."""
    def __init__(self, f):
        self.scale = 1 << f
        self.half = self.scale//2
        self.peak = 0

    def check(self, name, cap):
        if cap > LIMIT:
            raise RangeFailure(name,cap)
        self.peak = max(self.peak,cap)
        return cap

    def ars(self, name, raw):
        self.check(name,raw+self.half)
        return (raw+self.half)//self.scale

    def dot(self, name, n, a, b):
        return self.ars(name,n*a*b)


def coefficients(bounds, dk, q, k, v, alpha, beta):
    F = bounds.scale
    require(0 <= alpha <= F and 0 <= beta <= F, "encoded gates must lie in [0,1]")
    for value in (q,k,v,F):
        bounds.check("encoded input/neutral padding",value)
    bounds.dot("interval",1,F,F)
    gram = bounds.dot("KK",dk,k,k)
    qk = bounds.dot("QK",dk,q,k)
    weighted = bounds.dot("D*KK",1,F,gram)
    ell = bounds.dot("beta*gram",1,beta,weighted)
    p = bounds.dot("D*K",1,F,k)
    qp = bounds.dot("prefix*Q",1,F,q)
    bv = bounds.dot("beta*V",1,beta,v)
    bk = bounds.dot("beta*prefixK",1,beta,p)
    read = bounds.dot("D*QK",1,F,qk)
    return ell,bv,bk,p,qp,read


def remaining_circuit(bounds, t, b, dk, caps):
    """Monotone evaluation of the no-wrap inequalities, with public group depth 3."""
    ell,bv,bk,p,qp,read = caps
    F = bounds.scale
    # Unit diagonal of each recursive inverse is copied verbatim. Track the
    # strict lower entries separately, keeping one diagonal term per dot.
    strict = 0
    w = 1
    while w < b:
        line = F+(w-1)*strict
        inner = bounds.ars(f"inverse inner w={w}",ell*line)
        cross = bounds.ars(f"inverse cross w={w}",line*inner)
        strict = max(strict,cross)
        w *= 2
    line = F+(b-1)*strict
    y = bounds.ars("solve Y",line*bv)
    right = bounds.ars("solve W",line*bk)
    bias = bounds.dot("leaf bias",b,p,y)
    # |M_ij| <= F * delta_ij + dense. This remains useful at d_k = 128.
    dense = bounds.dot("P W",b,p,right)
    bounds.check("leaf dense diagonal",dense+F)

    def thin(x):
        u = bounds.dot("W X",dk,right,x)
        return bounds.ars("fused P U + gamma X",b*p*u+F*x)

    def apply_envelope(a, h, x):
        dense_update = bounds.ars("dense apply",(F+dk*a)*x)
        return bounds.check("apply and bias",h+max(thin(x),dense_update))

    for _ in range(3):
        bias = max(bias,apply_envelope(dense,bias,bias))
        extra = 2*F*dense+dk*dense*dense
        bounds.check("summary diagonal raw",F*F+extra+bounds.half)
        dense = max(dense,bounds.ars("summary off diagonal",extra))
    groups = (t+8*b-1)//(8*b)
    state = 0
    for _ in range(groups-1+3):
        state = max(state,apply_envelope(dense,bias,state))
    u = bounds.dot("readout W X",dk,right,state)
    innovation = bounds.check("innovation",y+u)
    return bounds.check("readout sum",bounds.dot("readout C",b,read,innovation)
                        +bounds.dot("readout Q",dk,qp,state))


def bound_checks():
    # A positive whole-circuit certificate, also with a nonzero projected state.
    small = Bounds(8)
    caps = coefficients(small,2,20,32,300,256,200)
    remaining_circuit(small,16*4,4,2,caps)
    require(small.peak < LIMIT, "whole-circuit positive fixture")
    nominal = Bounds(16)
    caps = coefficients(nominal,128,128,64,65536,65536,65536)
    remaining_circuit(nominal,8192,128,128,caps)
    require(nominal.peak == 81450592768, "nonzero whole-circuit certificate at production dimensions")
    edge = Bounds(16)
    edge.ars("inclusive endpoint",LIMIT-edge.half)
    try:
        edge.ars("positive rounding offset",LIMIT-edge.half+1)
    except RangeFailure as err:
        require(err.cap == LIMIT+1, "strict bias guard")
    else:
        raise AssertionError("missing offset guard")


def encode(value, f):
    return (Fraction(value)*(1<<f)+Fraction(1,2)).__floor__()


def load(name):
    return json.loads((BASE/name).read_text(encoding="utf8"))


def empirical():
    source = (BASE/"src/reference/batched_ref_2pc.cpp").read_bytes()
    require(sha256(source).hexdigest() ==
            "8ec86b55fbd705be2118c882927b9af7df531cc192a85fa1d715b22009705125",
            "Day 3 schedule or gate source changed; recheck the source-to-proof mapping")
    d = load("results/calibration_main.json")
    smoke = load("results/calibration_smoke.json")
    closure = load("results/fidelity_panel_a.json")
    bench = load("results/wy_h1_ref.json")
    require(d['revision'] == smoke['revision'] == closure['revision'] ==
            '2b48083dfa97c3cbf0220cf1a5e6cffe0a511157', "checkpoint provenance")
    rows = {(s['length'],int(layer)):row for s in d['sequences'] for layer,row in s['layers'].items()}
    require(set(rows) == set(product((2048,8192),(0,12,22))), "calibration coverage")
    mins = [rows[t,0]['coefficient_quantiles']['alpha']['min'] for t in (2048,8192)]
    smoke_row = next(s for s in smoke['sequences'] if s['length'] == 8192 and s['layers'])
    smoke_min = smoke_row['layers']['0']['coefficient_quantiles']['alpha']['min']
    require([encode(m,12) for m in mins+[smoke_min]] == [0,0,0] and
            [encode(m,16) for m in mins+[smoke_min]] == [3,2,1], "positive decays rounded to zero")
    require(abs(smoke_min-1.9407118088565767e-5)<1e-16, "smoke minimum")
    print(f"Layer 0 衰减最小值：主档 2K/8K {mins[0]:.9g}/{mins[1]:.9g}，8K smoke {smoke_min:.9g}；f=12 均编码为 0。")
    names = ('abs_q','abs_k','abs_v','alpha','beta','abs_L_strict','abs_B','state_inf')
    peaks = [max(row['coefficient_quantiles'][key]['max'] for row in rows.values()) for key in names]
    require([encode(x,16) for x in peaks] == [5785,65523,666033,65536,65484,65020,438278,4367989],
            "all published integer scales of the observed maxima")
    require(d['matrix_norm_stride'] == 128 and 0 < peaks[5] < 1 and 6 < peaks[6] < 7
            and 66 < peaks[7] < 67, "scope of FP64 maxima")
    env = Bounds(16)
    caps = coefficients(env,128,*(encode(m,16) for m in peaks[:5]))
    front_peak = env.peak
    require(front_peak == 549537764480, "f=16 coefficient envelope including half bias")
    print(f"f=16 系数构造：64 位有符号上界 {front_peak:,}，保证余量 {log2(LIMIT/front_peak):.6f} bit。")
    # beta*v is independent of chunk width. Binary32 operands have an exact binary64 product.
    bv_bound = int(env.scale*Fraction(peaks[6])+(Fraction(peaks[2])+Fraction(peaks[4])+1)/2
                   +Fraction(1,4*env.scale))
    require(bv_bound == 438283, "cross-width rounded value RHS bound")
    caps = (caps[0],min(caps[1],bv_bound),*caps[2:])
    # Sensitivity only: the FP64 strided state norm is not a certified fixed-wire cap.
    state = encode(peaks[-1],16)
    p = caps[3]
    u_limit = (LIMIT-env.half-env.scale*state)//(128*p)
    w_limit = min((LIMIT-env.half)//(128*state),
                  ((u_limit+1)*env.scale-1-env.half)//(128*state))
    def fused_cap(w):
        u = (128*w*state+env.half)//env.scale
        return 128*p*u+env.scale*state+env.half
    require(w_limit == 128906374 and fused_cap(w_limit) <= LIMIT < fused_cap(w_limit+1),
            "conditional boundary threshold from the recorded state scale")
    try:
        remaining_circuit(env,8192,128,128,caps)
    except RangeFailure as err:
        require(err.name == "inverse cross w=4", "first failed full-circuit bound")
        print(f"全电路余量：归档无原始峰值，逐元素充分界在 {err.name} 已超限。")
    else:
        print(f"全电路保守界：{env.peak}，余量 {log2(LIMIT/env.peak):.6f} bit。")
    try:
        remaining_circuit(Bounds(16),8192,128,128,(encode(peaks[5],16),*caps[1:]))
    except RangeFailure as err:
        require(err.name == "inverse cross w=16", "rounded-L sensitivity")
    else:
        raise AssertionError("rounded-L sensitivity check changed")
    grids = [g for row in rows.values() for g in row['fixed_point'] if g.get('relative_l2')]
    require(len(grids) == 216 and all(g['wraps'] == 0 for g in grids), "Day 1b wrap counts")
    ranges = []
    for f in (12,16):
        vals = [100*g['relative_l2']['p50'] for g in grids if g['f'] == f]
        require(len(vals) == 72, "number of measured grid cells")
        ranges.append((min(vals),max(vals)))
    require(ranges[0][0] > 4.94 and ranges[1][1] < .7, "observed median ranges")
    require(closure['frac'] == 16 and closure['block'] == 128 and
            closure['fixed_point_wrap_count'] == 0, "Day 2 closure configuration")
    print("网格 P50 范围：f=12 %.3f–%.3f%%，f=16 %.3f–%.3f%%；Day 1b / Day 2 已检查值均为 0 次回绕。"
          % (*ranges[0],*ranges[1]))
    names = ('wy_fused_hybrid3','wy_hybrid3')
    measured = []
    for mode in names:
        per = [s['fidelity'][mode] for s in closure['sequences'] if s['T']==2048 and s['fidelity']]
        require(len(per) == 8 and all(r['wraps']==0 for r in per), "matched 2K sequences")
        maxdiff = max(r['max_abs_logit_diff'] for r in per)
        top5 = sum(r['top5_set_agreement'] for r in per)
        mean = sum(r['logit_cosine'] for r in per)/len(per)
        recorded = closure['fidelity']['2048'][mode]
        require((maxdiff,top5/8) == (recorded['max_abs_logit_diff'],recorded['top5_set_agreement'])
                and abs(mean-recorded['mean_logit_cosine']) < 1e-14, "logit metrics")
        measured.append((maxdiff,top5,mean))
    require([round(x[0],3) for x in measured] == [.426,.711] and
            [x[1] for x in measured] == [7,6] and measured[0][2] > .9997,"2K fidelity")
    print(f"2K 末 token 最大 logit 差：融合/未融合 {measured[0][0]:.6f}/{measured[1][0]:.6f}，"
          f"Top-5 集合 7/8 与 6/8，融合平均余弦 {measured[0][2]:.9f}。")
    depth, thin = schedule(8192)
    saved = thin*16*128*128
    require((depth,thin,saved,saved*356//8) == (206,62,16252928,723255296), "8K schedule")
    for rep in (1,2,3):
        matched = {r['mode']:r for r in bench['benchmarks']
                   if (r['rep'],r['T'],r['heads'])==(rep,8192,16)}
        f,u = (matched[k] for k in names)
        require(u['ars_calls']-f['ars_calls']==saved and
                sum(u[k]-f[k] for k in ('tx_bytes','rx_bytes'))==saved*356//8 and
                u['rounds']==f['rounds']==166336,"Day 2 raw wire counters")
    print(f"8K、16 头：Day 3 源码日程 {depth} 轮；Day 2 三次配对均省 {saved*356//8:,} B 和 {saved:,} 次标量 ARS。")


def shift_checks():
    # Exhaustive sign extension, modular bias wrap and borrow tests in small rings.
    for n in range(3, 8):
        ring = 1 << n
        for f in range(1, n):
            scale = 1 << f
            q = ring // scale
            for x, r in product(range(ring), repeat=2):
                u = (x + scale//2) % ring
                v = (u + r) % ring
                y = (v//scale - r//scale - int(v % scale < r % scale)) % q
                require(y == u//scale, "low-bit borrow")
            for y, t in product(range(q), repeat=2):
                v = (y + t + q//2) % q
                result = v - t - q//2 + q*int(v < t)
                require(result == (y if y < q//2 else y-q), "sign extension")
        for bit, pad, share in product(range(2), range(2), range(ring)):
            w = bit ^ pad
            other = (pad - share) % ring
            require(w == (bit ^ (share & 1) ^ (other & 1)), "borrow opening")
            require((w + (1-2*w)*(share+other)) % ring == bit, "arithmetic borrow shares")


def midpoint_checks():
    one = 1 << 16
    def mul(u, v):
        return (u*v + one//2)//one
    d = [one, one//2]
    for span in range(2, 129):
        d.append(mul(d[span//2], d[span-span//2]))
    require(d[16:19] == [1,1,0] and d.count(0) == 111, "half-decay prefixes")
    require(sum(129-i for i in range(2,129) if d[i] == 0) == 6216, "half-decay intervals")
    x, y, z, w = 1, 32768, 65534, 32769
    require((mul(x,mul(y,z)),mul(mul(x,y),mul(z,w))) == (0,1), "re-parenthesized zero")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-only", action="store_true", help="skip all empirical records")
    args = parser.parse_args()
    shift_checks()
    midpoint_checks()
    print("Small-ring shift identities and midpoint reset examples passed.")
    algebra_checks()
    print("定理 1：无除法 WY、块内读出、任意零位置、填充和跨组前缀通过。")
    bad = privacy_checks()
    print(f"定理 2：双方小环混合视图 TV=0；两个边界复用掩码的区分 TV={bad}。")
    round_checks()
    bound_checks()
    print("定理 3–5：有符号偏移边界、全电路充分条件示例、0.5/1.0 ulp 紧例及误差递推通过。")
    if not args.source_only:
        empirical()
    print("Finite diagnostics passed. This does not prove computational privacy.")


if __name__ == "__main__":
    main()
