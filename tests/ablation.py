"""Run deterministic single-head oracle checks without accessing archived data."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
import subprocess

B = 128
CELLS = B * B
BYTES = CELLS * 356 // 8
SERIAL = "wy_fused_serial"
TREE = "wy_fused_hybrid3"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path("build/gdn2pc_cpu"))
    p.add_argument("--tcp", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument("--timing", action="store_true", help="three rotated 2K verification runs per variant")
    args = p.parse_args()
    transport = "--verify-synthetic" if args.tcp else "--verify-synthetic-unix"

    def run(t, mode, *options):
        cmd = [str(args.binary.resolve()), transport, "--T", str(t), "--heads", "1", "--mode", mode,
               "--threads", "1", "--dealer-threads", "1", *options]
        row = json.loads(subprocess.check_output(cmd, text=True))
        assert row["mismatches"] == 0
        row["wire"] = row["tx_bytes"] + row["rx_bytes"]
        print(t, mode, *options, row["wire"], row["dealer_bytes"], row["rounds"],
              f'{row["max_abs_diff_fp64"]:.9g}', flush=True)
        return row

    print("T mode options online_B dealer_B exchanges max_abs_fp64")
    if args.timing:
        print(platform.system(), platform.machine(), transport, "one worker per role, unpaced")
        jobs = [("wy_serial",), ("wy_serial", "--log-intervals"), (SERIAL, "--local-sum"),
                (SERIAL,), (TREE,), (TREE, "--compact-tree")]
        results = {job: [] for job in jobs}
        for i in range(3):
            for job in jobs[2*i:] + jobs[:2*i]:
                results[job].append(run(2048, *job))
        print("mode, flags, min/median/max party online seconds, median streaming wall seconds")
        for job, rows in results.items():
            assert len({(r["wire"], r["rounds"], r["dealer_bytes"], r["max_abs_diff_fp64"]) for r in rows}) == 1
            print(*job, *sorted(r["online_s"] for r in rows), median(r["total_s"] for r in rows))
        return

    for t in ([512, 2048] if args.full else [385]):
        sep = run(t, "wy_serial")
        local = run(t, SERIAL, "--local-sum")
        joint = run(t, SERIAL)
        n = ((t + B - 1) // B - 2) * CELLS
        assert joint["party0"]["thin_elements"] == n > 0
        assert sep["wire"] - joint["wire"] == n * 356 // 8
        assert sep["ars_calls"] - joint["ars_calls"] == n
        assert sep["rounds"] == local["rounds"] == joint["rounds"]
        assert local["dealer_bytes"] - joint["dealer_bytes"] == n * 32
        assert all(local[k] == joint[k] for k in ["wire", "ars_calls", "max_abs_diff_fp64"])
        base = run(t, TREE)
        compact = run(t, TREE, "--compact-tree")
        removed = 5 if t <= 512 else 13
        assert base["wire"] - compact["wire"] == removed * BYTES
        assert base["dealer_bytes"] - compact["dealer_bytes"] == removed * CELLS * 2240
        assert base["rounds"] == compact["rounds"]
        assert base["max_abs_diff_fp64"] == compact["max_abs_diff_fp64"]
        if args.full:
            run(t, "wy_serial", "--log-intervals")
            for group_size in (2, 4):
                a = run(t, TREE, "--group-size", str(group_size))
                b = run(t, TREE, "--group-size", str(group_size), "--compact-tree")
                assert a["max_abs_diff_fp64"] == b["max_abs_diff_fp64"]
                assert a["rounds"] == b["rounds"] and a["wire"] > b["wire"]
    # Eighteen chunks exercise nonzero cross-group carry and neutral padding.
    run(2177, TREE, "--compact-tree")
    run(129, "wy_serial", "--log-intervals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("checks require Python assertions")
    main()
