#!/usr/bin/env python3
"""Reconcile headline numerical tables directly from sanitized JSON records.
Python 3 standard library only; no GPU or model weights required.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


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
                f"top5_ov={r['top5_overlap_fraction']*100:6.2f}% "
                f"cos={r['mean_logit_cosine']:.6f} "
                f"max|d|={r['max_abs_logit_diff']:.3f}"
            )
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
                f"ppl={seq['fixed_ppl']:.3f} (ref {seq['fp32_ppl']:.3f})"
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
        backend = "2xGPU" if gpu else "CPU"
        print(
            f"  T={T:>4} H={H:>2} {mode:<16} gap={str(gap):<5} {backend:<5} {net:<10} "
            f"n={len(rows)} online_med={median(on):7.2f}s [{min(on):.2f}-{max(on):.2f}] "
            f"wall_med={median(tot):7.2f}s rss_med={median(rss):6.1f}MiB rss_max={max(rss):6.1f}MiB"
        )


def check_table5():
    print("\n=== Table 5: Linked 24-Layer Qwen3.5-0.8B Communication Ledger ===")
    led = load_json("results/ledger_24layer.json")
    for r in led["rows"]:
        print(
            f"  T={r['T']:>5} {r['model']:<18} {r['mode']:<18} "
            f"online={r['online_B']/1e9:9.3f} GB  dealer={r['offline_dealer_B']/1e12:8.3f} TB"
        )


def check_e2e():
    print("\n=== Timed 24-Layer Synthetic Architectural Proxy (results/e2e_24layer.json) ===")
    runs = load_json("results/e2e_24layer.json")["runs"]
    for i, r in enumerate(runs, 1):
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
    check_table1()
    check_table2_and_4c()
    check_table5()
    check_e2e()
