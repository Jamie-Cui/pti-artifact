#!/usr/bin/env python3
"""Reconcile headline numerical tables directly from sanitized JSON records.
Python 3 standard library only; no GPU or model weights required.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT/"ledger"))
import full_model_ledger as ledger


def require(ok, name):
    if not ok:
        raise ValueError(name)


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check_table1():
    print("=== Table 1: Plaintext Fixed-Point Fidelity (Qwen3.5-0.8B) ===")
    d2 = load_json("results/fidelity_panel_a.json")["fidelity"]
    print("[Panel A: 24 prompts, final-token logits]")
    for T in ("512", "2048"):
        for mode in ("wy_serial", "wy_hybrid3", "wy_fused_hybrid3"):
            r = d2[T][mode]
            print(
                f"  T={T:>4} {mode:<18} n={r['sequences']:>2} "
                f"top1={r['top1_agreement']*100:6.2f}% "
                f"top5_set={round(r['top5_set_agreement']*r['sequences'])}/{r['sequences']} "
                f"cos={r['mean_logit_cosine']:.6f} min_cos={r['min_logit_cosine']:.6f} "
                f"max|d|={r['max_abs_logit_diff']:.4f}"
            )
    print("[Panel B: Layer 0 gate minima and rounded codes]")
    for name, t, expected in (("smoke",8192,1), ("main",2048,3), ("main",8192,2)):
        sequences = load_json(f"results/calibration_{name}.json")["sequences"]
        x = min(row["layers"]["0"]["coefficient_quantiles"]["alpha"]["min"] for row in sequences
                if row["length"] == t and "0" in row["layers"])
        codes = [int(x*(1 << f) + .5) for f in (12,16)]
        require(codes == [0, expected], "Table 1B codes")
        print(name, t, f"{x:.3e}", *codes)
    c = load_json("results/fidelity_panel_c.json")["fidelity_by_T"]
    print("[Panel C: 4 windows per length, sequence-wide & final-token]")
    for T in ("512", "2048", "8192"):
        for mode in ("wy_serial", "wy_fused_serial", "wy_hybrid3", "wy_fused_hybrid3"):
            seq = c[T][mode]["sequence"]
            fin = c[T][mode]["next_token"]
            print(
                f"  T={T:>4} {mode:<18} scored={seq['scored_tokens']:>5} "
                f"seq_top1={seq['top1_agreement']*100:5.2f}% "
                f"seq_max|d|={seq['max_abs_logit_diff']:.3f} "
                f"fin_max|d|={fin['max_abs_logit_diff']:.3f} "
                f"cos={seq['mean_logit_cosine']:.6f} final_top1={fin['top1_agreement']:.4f} "
                f"delta_ppl={seq['fixed_ppl']-seq['fp32_ppl']:+.3f} ppl={seq['fixed_ppl']:.3f} (ref {seq['fp32_ppl']:.3f})"
            )


def check_table2_and_4c():
    print("\n=== Table 2 & Table 4C: Standalone 2PC Measurements ===")
    runs = load_json("results/mixer_512_crossover.json")["runs"] + load_json("results/mixer_2k_8k.json")["runs"]
    groups = defaultdict(list)
    for r in runs:
        if r.get("kind") != "bench":
            continue
        key = (r["T"], r["heads"], r["mode"], bool(r.get("gap_ars", False)), r["net"], bool(r.get("gpu", False)))
        groups[key].append(r)

    for key in sorted(groups):
        T, H, mode, gap, net, gpu = key
        rows = groups[key]
        on = [x["online_s"] for x in rows]
        tot = [x["total_s"] for x in rows]
        rss = [x["peak_rss_kb"] / 1024.0 for x in rows]
        volumes = {(x["tx_bytes"]+x["rx_bytes"], x["rounds"]) for x in rows}
        require(len(volumes) == 1, f"inconsistent cost for {key}")
        wire, exchanges = volumes.pop()
        backend = "2xGPU" if gpu else "CPU"
        print(
            f"  T={T:>4} H={H:>2} {mode:<16} gap={str(gap):<5} {backend:<5} {net:<10} "
            f"wire_B={wire} exchanges={exchanges} n={len(rows)} online_med={median(on):7.2f}s [{min(on):.2f}-{max(on):.2f}] "
            f"wall_med={median(tot):7.2f}s rss_med={median(rss):6.1f}MiB rss_max={max(rss):6.1f}MiB"
        )


    print("Table 4C: medians by network, serial / fused serial / fused tree")
    for net in ("LAN10","WAN1","WAN1_100ms"):
        medians = []
        for mode in ("wy_serial","wy_fused_serial","wy_fused_hybrid3"):
            cell = groups[2048,16,mode,False,net,False]
            require(len(cell) == 3, f"Table 4C missing repeats for {mode} {net}")
            medians.append(median(x["online_s"] for x in cell))
        print(net, *(f"{x:.2f}" for x in medians))


def check_table3():
    print("Table 3: unbatched, one head, online and streaming seconds, online and dealer GB, exchanges")
    sources = []
    for name in ("seq_vs_wy_h1", "wy_h1_ref"):
        data = load_json(f"results/{name}.json")
        rows = data if isinstance(data, list) else data.get("benchmarks", data.get("runs", []))
        sources.append((name, rows))
    for t in (512,2048,8192):
        for mode in ("seq_gdn","wy_serial"):
            candidates = []
            for name, rows in sources:
                cell = [r for r in rows if r.get("kind","bench") == "bench"
                        and (r.get("T"),r.get("heads"),r.get("mode")) == (t,1,mode)
                        and r.get("threads_per_process",32) == 32]
                if cell:
                    require(len(cell) == 3, f"Table 3 repeat count {name} {mode} {t}")
                    candidates.append((name,cell))
            require(len(candidates) == 1, f"missing or ambiguous Table 3 cohort {mode} {t}")
            name, cell = candidates[0]
            stats = {(r["tx_bytes"]+r["rx_bytes"], r["dealer_bytes"], r["rounds"]) for r in cell}
            require(len(stats) == 1, f"Table 3 inconsistent wire counts {mode} {t}")
            wire, dealer, rounds = stats.pop()
            print(t, mode, name, *(f"{median(x[k] for x in cell):.3f}" for k in ("online_s","total_s")),
                  f"{wire/1e9:.3f}", f"{dealer/1e9:.2f}", rounds)


def check_boundary():
    print("Table 4A: raw words, shifts, both-party dealer B/coordinate, online B, exchanges")
    n = ledger.B**2
    raw = ledger.gate(n,16,64)
    one = ledger.product_payload(n)
    for label, copies, extra in (("A",2,0),("B",1,1),("C",1,0)):
        print(label, copies*n, copies*n, (copies*one.offline_dealer_B+extra*raw.offline_dealer_B)//n,
              one.online_B*copies, 5)
    require(one.online_B == 729088 and raw.offline_dealer_B == n*32, "Table 4A unit cost")
    print("Table 4B: T, H, serial and hybrid bytes and exchanges, bandwidth times RTT")
    for t in (128,256,512,1024,2048):
        for h in ((1,4,16) if t==2048 else (1,)):
            modes = ("wy_fused_serial","wy_fused_hybrid3")
            vs, vh = [ledger.wy_core(t,m).online_B*h//16+ledger.share_head(t,h,128).online_B for m in modes]
            rs, rh = [ledger.wy_rounds(t,m) for m in modes]
            threshold = f"{.008*(vh-vs)/(rs-rh):.1f}" if rs!=rh else ("Tie" if vs==vh else "Serial")
            print(t,h,vs,vh,rs,rh,threshold)
    compact = vh - 13*h*one.online_B
    require((vs,vh,rs,rh,compact) == (3594823680,4143097856,276,176,3991447552), "2K reference tree")
    print("2K compact", compact, f"{.008*(compact-vs)/(rs-rh):.1f}")


def check_table5(source_only):
    print("\n=== Table 5: Linked 24-Layer Qwen3.5-0.8B Communication Ledger ===")
    led = ledger.make_ledger()
    if not source_only:
        def totals(rows):
            return sorted((r["T"],r["mode"],r["online_B"],r["offline_dealer_B"]) for r in rows)
        require(totals(led["rows"]) == totals(load_json("results/ledger_24layer.json")["rows"]),
                "Table 5 logical totals disagree with the archive")
    for r in led["rows"]:
        print(
            f"  T={r['T']:>5} {r['model']:<18} {r['mode']:<18} "
            f"online={r['online_B']/1e9:9.3f} GB  dealer={r['offline_dealer_B']/1e12:8.3f} TB"
        )


    print("Table 5: serialized proxy projections, online GB and dealer TB")
    for t in ledger.LENGTHS:
        for hybrid in (True, False):
            cost = ledger.proxy_cost(t, hybrid)
            print(t, "hybrid" if hybrid else "all-attention",
                  f"{cost.online_B/1e9:.2f}", f"{cost.offline_dealer_B/1e12:.2f}")


def check_e2e():
    print("\n=== Timed 24-Layer Synthetic Architectural Proxy (results/e2e_24layer.json) ===")
    runs = load_json("results/e2e_24layer.json")["runs"]
    for i, r in enumerate(runs, 1):
        if r["layers"] == 24 and not r.get("gap_ars") and r["mode"] in ("e2e_hybrid", "e2e_all_attn"):
            expected = ledger.proxy_cost(r["T"], r["mode"] == "e2e_hybrid")
            require(expected == ledger.Payload(r["tx_bytes"]+r["rx_bytes"], r["dealer_bytes"]),
                    f"proxy traffic differs for run {i}")
        online_gb = (r.get("tx_bytes", 0) + r.get("rx_bytes", 0)) / 1e9
        dealer_tb = r.get("dealer_bytes", 0) / 1e12
        rss_gib = r.get("peak_rss_kb", 0) / (1024.0 * 1024.0)
        print(
            f"  #{i:02d} T={r['T']:>4} L={r['layers']:>2} {r['mode']:<13} gap={str(r.get('gap_ars', False)):<5} "
            f"{r['net']:<5} online={r['online_s']:7.2f}s wall={r['total_s']:7.2f}s "
            f"online_B={online_gb:6.2f}GB dealer={dealer_tb:5.2f}TB rss={rss_gib:4.2f}GiB "
            f"mism={r.get('mismatches')}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="recalculate 4A/B and 5 without records")
    args = parser.parse_args()
    if not args.source_only:
        check_table1()
        check_table2_and_4c()
        check_table3()
        check_e2e()
    check_boundary()
    check_table5(args.source_only)
