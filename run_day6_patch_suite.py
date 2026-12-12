#!/usr/bin/env python3
"""Day 6 completion patch on .31:
1) T=512 H=16 (wy_fused_serial, wy_fused_hybrid3, 2xGPU softmax_attn) x Raw/LAN10/WAN1 (n=3)
2) Table 4 Panel C crossover (T=2048 H=16): wy_serial on LAN10/WAN1 + all 3 WY modes on WAN1_100ms (n=3)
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
    wan100 = ["--rtt-ms", "100.0", "--bw-mbps", "1000"]

    jobs = []
    # 1. T=512 H=16 full Table 2 rows
    for net_name, net_flags in nets:
        for rep in (1, 2, 3):
            jobs.append((f"PATCH_512_H16_wy_fused_serial_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "512", "--heads", "16", "--mode", "wy_fused_serial"] + common + net_flags))
            jobs.append((f"PATCH_512_H16_wy_fused_hybrid3_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "512", "--heads", "16", "--mode", "wy_fused_hybrid3"] + common + net_flags))
            jobs.append((f"PATCH_512_H16_softmax_2gpu_{net_name}_r{rep}", args.gpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "512", "--heads", "16", "--mode", "softmax_attn", "--gpu"] + common + net_flags))

    # 2. Table 4 Panel C completion: wy_serial on LAN10 & WAN1 + all 3 modes on WAN1_100ms
    for net_name, net_flags in nets[1:]:
        for rep in (1, 2, 3):
            jobs.append((f"PATCH_2K_H16_wy_serial_{net_name}_r{rep}", args.cpu_bin, net_name,
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", "wy_serial"] + common + net_flags))
    for rep in (1, 2, 3):
        for mode in ("wy_serial", "wy_fused_serial", "wy_fused_hybrid3"):
            jobs.append((f"PATCH_2K_H16_{mode}_WAN1_100ms_r{rep}", args.cpu_bin, "WAN1_100ms",
                         ["--bench", "--reps", "1", "--T", "2048", "--heads", "16", "--mode", mode] + common + wan100))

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
        state["runs"].append(rec)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, args.out)
        print(f"[{idx}/{len(jobs)}] DONE {label} | online={rec['online_s']:.2f}s prep={rec['prep_s']:.2f}s total={rec['total_s']:.2f}s", flush=True)

    print("ALL DAY 6 PATCH JOBS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
