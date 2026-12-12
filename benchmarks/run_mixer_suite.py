#!/usr/bin/env python3
"""Day 6 formal benchmark suite on dual-GPU EPYC server (.31).
Writes incremental JSON after every single run so progress is always crash-safe.
"""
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
    ap.add_argument("--cpu-bin", required=True)
    ap.add_argument("--gpu-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--dealer-threads", type=int, default=64)
    ap.add_argument("--cache-gib", type=int, default=16)
    args = ap.parse_args()

    common = [
        "--threads", str(args.threads),
        "--dealer-threads", str(args.dealer_threads),
        "--cache-gib", str(args.cache_gib),
        "--pin-cpus",
    ]
    nets = [
        ("Raw", []),
        ("LAN10", ["--rtt-ms", "0.5", "--bw-mbps", "10000"]),
        ("WAN1", ["--rtt-ms", "50.0", "--bw-mbps", "1000"]),
    ]

    jobs = []

    # Phase 1: Bit-exact verification at full paper shapes (mismatches == 0)
    jobs += [
        ("P1_verify_8K_H16_wy_fused_serial_exact", args.cpu_bin, "Raw",
         ["--verify-synthetic", "--T", "8192", "--heads", "16", "--mode", "wy_fused_serial"] + common),
        ("P1_verify_8K_H16_wy_fused_hybrid3_exact", args.cpu_bin, "Raw",
         ["--verify-synthetic", "--T", "8192", "--heads", "16", "--mode", "wy_fused_hybrid3"] + common),
        ("P1_verify_8K_H16_wy_fused_serial_gap", args.cpu_bin, "Raw",
         ["--verify-synthetic", "--T", "8192", "--heads", "16", "--mode", "wy_fused_serial", "--gap-ars"] + common),
        ("P1_verify_8K_H16_wy_fused_hybrid3_gap", args.cpu_bin, "Raw",
         ["--verify-synthetic", "--T", "8192", "--heads", "16", "--mode", "wy_fused_hybrid3", "--gap-ars"] + common),
        ("P1_verify_2K_H16_softmax_2gpu", args.gpu_bin, "Raw",
         ["--verify-synthetic", "--T", "2048", "--heads", "16", "--mode", "softmax_attn", "--gpu"] + common),
        ("P1_verify_8K_H1_softmax_2gpu", args.gpu_bin, "Raw",
         ["--verify-synthetic", "--T", "8192", "--heads", "1", "--mode", "softmax_attn", "--gpu"] + common),
    ]

    # Phase 2: 2K H=16 (n=3 per net) across Raw, LAN10, WAN1
    for net_name, net_flags in nets:
        for rep in (1, 2, 3):
            jobs.append((f"P2_2K_H16_wy_fused_serial_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", "wy_fused_serial"] + common + net_flags))
            jobs.append((f"P2_2K_H16_wy_fused_hybrid3_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", "wy_fused_hybrid3"] + common + net_flags))
            jobs.append((f"P2_2K_H16_wy_fused_serial_gap_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", "wy_fused_serial", "--gap-ars"] + common + net_flags))
            jobs.append((f"P2_2K_H16_softmax_2gpu_{net_name}_r{rep}", args.gpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", "softmax_attn", "--gpu"] + common + net_flags))

    # Phase 3: 8K H=16 WY (n=3 per net) + 8K H=1 Softmax 2xGPU (n=3 per net) + 8K H=16 Softmax 2xGPU (Raw & LAN10, n=1)
    for net_name, net_flags in nets:
        for rep in (1, 2, 3):
            jobs.append((f"P3_8K_H16_wy_fused_serial_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "8192", "--heads", "16", "--mode", "wy_fused_serial"] + common + net_flags))
            jobs.append((f"P3_8K_H16_wy_fused_serial_gap_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "8192", "--heads", "16", "--mode", "wy_fused_serial", "--gap-ars"] + common + net_flags))
            jobs.append((f"P3_8K_H1_softmax_2gpu_{net_name}_r{rep}", args.gpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "8192", "--heads", "1", "--mode", "softmax_attn", "--gpu"] + common + net_flags))
    # Full 16-head 8K Softmax on 2x Blackwell GPUs!
    jobs.append(("P4_8K_H16_softmax_2gpu_Raw_r1", args.gpu_bin, "Raw",
                 ["--bench", "--reps", "1", "--T", "8192", "--heads", "16", "--mode", "softmax_attn", "--gpu"] + common))
    jobs.append(("P4_8K_H16_softmax_2gpu_LAN10_r1", args.gpu_bin, "LAN10",
                 ["--bench", "--reps", "1", "--T", "8192", "--heads", "16", "--mode", "softmax_attn", "--gpu",
                  "--rtt-ms", "0.5", "--bw-mbps", "10000"] + common))

    state = {"meta": {"total_jobs": len(jobs), "started_at": datetime.now().isoformat(timespec="seconds")}, "runs": []}
    done_labels = set()
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
            state["runs"] = old.get("runs", [])
            done_labels = {r.get("label") for r in state["runs"]}
        except Exception:
            pass

    for idx, (label, binp, net_name, flags) in enumerate(jobs, 1):
        if label in done_labels:
            print(f"[{idx}/{len(jobs)}] SKIP {label}", flush=True)
            continue
        print(f"[{idx}/{len(jobs)}] RUN  {label} ...", flush=True)
        rec = run_one(binp, flags, label, net_name)
        if rec.get("mismatches") is not None and rec["mismatches"] != 0:
            raise RuntimeError(f"MISMATCH in {label}: {rec['mismatches']}")
        state["runs"].append(rec)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, args.out)
        print(f"[{idx}/{len(jobs)}] DONE {label} | online={rec['online_s']:.2f}s prep={rec['prep_s']:.2f}s total={rec['total_s']:.2f}s mism={rec.get('mismatches')}", flush=True)

    print("ALL DAY 6 SUITE JOBS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
