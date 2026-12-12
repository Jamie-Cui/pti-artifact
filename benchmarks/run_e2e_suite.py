#!/usr/bin/env python3
"""Day 6 End-to-End 24-layer Qwen3.5-0.8B vs 24-layer All-Attention 2PC suite (.31)."""
import argparse
import json
import os
import subprocess
import time
from datetime import datetime


def run_one(binary, args, label, net_name):
    cmd = [binary] + args
    t0 = time.time()
    out = subprocess.check_output(cmd, text=True)
    wall = time.time() - t0
    lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")]
    rec = json.loads(lines[-1])
    rec["label"] = label
    rec["net"] = net_name
    rec["cmd"] = cmd
    rec["python_wall_s"] = wall
    rec["timestamp"] = datetime.now().isoformat(timespec="seconds")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--dealer-threads", type=int, default=64)
    ap.add_argument("--cache-gib", type=int, default=24)
    args = ap.parse_args()

    common_no_layers = [
        "--gpu",
        "--threads", str(args.threads),
        "--dealer-threads", str(args.dealer_threads),
        "--cache-gib", str(args.cache_gib),
        "--pin-cpus",
    ]
    common = ["--layers", "24"] + common_no_layers
    common_4l = ["--layers", "4"] + common_no_layers
    lan10 = ["--rtt-ms", "0.5", "--bw-mbps", "10000"]
    wan1 = ["--rtt-ms", "50.0", "--bw-mbps", "1000"]

    jobs = [
        # Phase 1: Full 24-layer bit-exact verification at T=512 (mismatches == 0 on all 248,320 logits!)
        ("E2E_verify_512_24L_hybrid_exact", "Raw",
         ["--verify-synthetic", "--T", "512", "--mode", "e2e_hybrid"] + common),
        ("E2E_verify_512_24L_all_attn_exact", "Raw",
         ["--verify-synthetic", "--T", "512", "--mode", "e2e_all_attn"] + common),
        ("E2E_verify_512_24L_hybrid_gap", "Raw",
         ["--verify-synthetic", "--T", "512", "--mode", "e2e_hybrid", "--gap-ars"] + common),

        # Phase 2: Full 24-layer T=512 LAN10 (all 3) & WAN1
        ("E2E_512_24L_hybrid_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "512", "--mode", "e2e_hybrid"] + common + lan10),
        ("E2E_512_24L_all_attn_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "512", "--mode", "e2e_all_attn"] + common + lan10),
        ("E2E_512_24L_hybrid_gap_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "512", "--mode", "e2e_hybrid", "--gap-ars"] + common + lan10),
        ("E2E_512_24L_hybrid_WAN1", "WAN1",
         ["--bench", "--reps", "1", "--T", "512", "--mode", "e2e_hybrid"] + common + wan1),
        ("E2E_512_24L_all_attn_WAN1", "WAN1",
         ["--bench", "--reps", "1", "--T", "512", "--mode", "e2e_all_attn"] + common + wan1),

        # Phase 3: Full 24-layer T=2048 LAN10 (streamlined: saves ~60 min vs duplicate Raw)
        ("E2E_2048_24L_hybrid_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "2048", "--mode", "e2e_hybrid"] + common + lan10),
        ("E2E_2048_24L_all_attn_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "2048", "--mode", "e2e_all_attn"] + common + lan10),
        ("E2E_2048_24L_hybrid_gap_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "2048", "--mode", "e2e_hybrid", "--gap-ars"] + common + lan10),

        # Phase 4a: Fast 8K 4-layer full 3:1 super-block LAN10 (~70 min total)
        ("E2E_8192_4L_hybrid_gap_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_hybrid", "--gap-ars"] + common_4l + lan10),
        ("E2E_8192_4L_hybrid_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_hybrid"] + common_4l + lan10),
        ("E2E_8192_4L_all_attn_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_all_attn"] + common_4l + lan10),

        # Phase 4b: Full 24-layer T=8192 LAN10
        ("E2E_8192_24L_hybrid_gap_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_hybrid", "--gap-ars"] + common + lan10),
        ("E2E_8192_24L_hybrid_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_hybrid"] + common + lan10),
        ("E2E_8192_24L_all_attn_LAN10", "LAN10",
         ["--bench", "--reps", "1", "--T", "8192", "--mode", "e2e_all_attn"] + common + lan10),
    ]

    state = {"meta": {"total_jobs": len(jobs), "started_at": datetime.now().isoformat(timespec="seconds")}, "runs": []}
    done_labels = set()
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
            state["runs"] = old.get("runs", [])
            done_labels = {r.get("label") for r in state["runs"]}
        except Exception:
            pass

    for idx, (label, net_name, flags) in enumerate(jobs, 1):
        if label in done_labels:
            print(f"[{idx}/{len(jobs)}] SKIP {label}", flush=True)
            continue
        print(f"[{idx}/{len(jobs)}] RUN  {label} ...", flush=True)
        rec = run_one(args.gpu_bin, flags, label, net_name)
        if rec.get("mismatches") is not None and rec["mismatches"] != 0:
            raise RuntimeError(f"MISMATCH in {label}: {rec['mismatches']}")
        state["runs"].append(rec)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, args.out)
        print(f"[{idx}/{len(jobs)}] DONE {label} | online={rec['online_s']:.2f}s prep={rec['prep_s']:.2f}s total={rec['total_s']:.2f}s wire={2*rec['tx_bytes']/1e9:.2f}GB dbytes={rec['dealer_bytes']/1e12:.2f}TB mism={rec.get('mismatches')}", flush=True)

    print("ALL E2E 24-LAYER JOBS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
