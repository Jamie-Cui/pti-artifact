# Anonymous Review Artifact: Two-Party Gated DeltaNet Inference with Function Secret Sharing

This anonymous artifact accompanies the submission **"When Decay Rounds to Zero: Two-Party Gated DeltaNet Inference with Function Secret Sharing"**. It provides the C++/CUDA two-party computation (2PC) protocol prototypes, algebraic/proof diagnostic checkers, communication ledger scripts, experiment harnesses, sanitized numerical measurement records, and a table reconciliation script.

## 1. Scope and Provenance

To avoid conflating distinct evaluation objects, this artifact separates four components:
1. **Formal & algebraic diagnostic checks (`step2_formal_proofs/verify_step2_proofs.py`, `day1a_fixedpoint_verifier.py`)**: Finite checks for the exact-ring WY algebra (Theorem 1), range-guard inequalities (Theorem 3), and scalar rounding bounds (Theorem 4). These scripts check algebraic identities and finite witnesses; they do not replace the mathematical proofs or instantiate concrete multi-key FSS reductions (Theorem 2 is proved in the linked ideal-resource hybrid model).
2. **Standalone 2PC mixer & exact-DPF softmax engine (`day6_gdn_2pc_opt.cpp`, `day6_gpu_backend.{h,cu}`, `day4_gdn_2pc_unified.cpp`, `day2_gdn_2pc.cpp`)**: Single-host multi-process 2PC harness (Dealer + Party 0 + Party 1) with configurable RTT/bandwidth pacing (`--rtt-ms`, `--bw-mbps`). Standalone WY benchmarks execute on the CPU AVX-512/NEON binary; standalone exact-DPF softmax benchmarks execute on the dual-GPU binary (`day6_gdn_2pc_gpu`).
3. **Full 24-layer Qwen3.5-shaped 2PC architectural proxy (`day6_e2e_2pc.cpp`)**: Executes 24 layers (18 GDN + 6 gated attention vs. 24 attention) plus RMSNorm, depthwise conv, partial RoPE, SwiGLU FFN, and 248,320-vocab LM-head using **deterministically generated synthetic weights and synthetic embeddings**, verified bit-exact against an in-program cleartext integer oracle implementing the same circuit conventions. It does **not** load trained weights and uses simplified frontend conventions (RoPE base 10,000 with adjacent coordinate pairs; no `dt_bias`; pre-QK scaling).
4. **Trained Qwen3.5-0.8B plaintext fixed-point fidelity scripts (`run_day1b_qwen35_probe.py`, `run_day2_qwen35_closure.py`, `run_day4_qwen35_closing.py`)**: Evaluate plaintext fixed-point mixer replacements on the public `Qwen/Qwen3.5-0.8B` checkpoint (revision `2b48083dfa97c3cbf0220cf1a5e6cffe0a511157`) and public Yelp/AG News text corpora. Model weights and corpus caches (~1.5 GB) are not bundled and must be downloaded independently if rerunning Table 1 from scratch.

## 2. Directory Contents & Claim-to-Command Map

| Paper Component | Primary Source / Script | Sanitized Evidence Record |
|---|---|---|
| Theorems 1, 3, 4 diagnostic checks | `step2_formal_proofs/verify_step2_proofs.py`, `day1a_fixedpoint_verifier.py` | `day1b_qwen35_results.json`, `day1b_qwen35_smoke.json`, `day2_closure_results.json` |
| Table 1 (Plaintext fidelity, Panels A–C) | `run_day1b_qwen35_probe.py`, `run_day2_qwen35_closure.py`, `run_day4_qwen35_closing.py` | `day2_closure_results.json`, `day4_qwen35_closing_summary.json` |
| Table 2 (512 / 2K / 8K standalone 2PC) | `day6_gdn_2pc_opt.cpp`, `day6_gpu_backend.{h,cu}`, `run_day6_dual_gpu_suite.py`, `run_day6_patch_suite.py` | `day6_dual_gpu_suite.json`, `day6_patch_suite.json` |
| Table 3 (Single-head sequential vs. WY) | `day2_gdn_2pc.cpp` | `day2_bench_baselines_h1.json`, `day2_bench_wy_all.json` |
| Table 4 (Fusion & WAN crossover) | `day4_gdn_2pc_unified.cpp`, `day6_gdn_2pc_opt.cpp`, `run_day6_patch_suite.py` | `day4_tcp_2k_crossover.json`, `day6_patch_suite.json` |
| Table 5 (24-layer communication ledger) | `day1b_fss_carry_ledger.py`, `day4_full_model_ledger.py` | `day4_full_model_ledger.json`, `day3_tcp_*.json` |
| 60-case verification grid (15 shapes × 4 schedules) | `day4_gdn_2pc_unified.cpp` | `day4_verification_grid.jsonl`, `day4_verify_tcp.json` |
| Timed 24-layer synthetic architectural proxy | `day6_e2e_2pc.cpp`, `run_day6_e2e_suite.py` | `day6_e2e_suite.json` |
| Automated table reconciliation | `reconcile_tables.py` | All JSON files above |

## 3. Quick Reviewer Workflow (< 2 Minutes on CPU)

All commands below run from the extracted artifact root and require only Python 3.9+ and a C++17 compiler (`g++` or `clang++`). No GPU, network access, or external weights are needed for Steps 3.1–3.4.

### 3.1 Integrity Check
```bash
shasum -a 256 -c MANIFEST.sha256
# On Linux you may also run: sha256sum -c MANIFEST.sha256
```

### 3.2 Run Formal & Algebraic Diagnostic Checkers (~2 s)
```bash
python3 step2_formal_proofs/verify_step2_proofs.py
# Optional extended pure-Python fixed-point sweep (~2-5 min):
# python3 day1a_fixedpoint_verifier.py
```

### 3.3 Recompute Ledger & Reconcile Reported Tables (~2 s)
```bash
python3 day4_full_model_ledger.py
python3 reconcile_tables.py
```

### 3.4 Compile CPU 2PC Engines & Run Bit-Exact Smoke Verification (~30–60 s)
```bash
bash build_all.sh cpu

# Standalone WY mixer bit-exact verification against cleartext integer reference (mismatches=0)
./day6_gdn_2pc_cpu --verify-synthetic --T 256 --heads 2 --mode wy_fused_serial --threads 4 --dealer-threads 4
./day6_gdn_2pc_cpu --verify-synthetic --T 256 --heads 2 --mode wy_fused_hybrid3 --threads 4 --dealer-threads 4
./day6_gdn_2pc_cpu --verify-synthetic --T 256 --heads 2 --mode wy_fused_serial --gap-ars --threads 4 --dealer-threads 4

# End-to-end architectural proxy smoke verification (4 layers, 248,320 output logits, mismatches=0)
./day6_e2e_2pc_cpu --verify-synthetic --T 64 --layers 4 --mode e2e_hybrid --threads 4 --dealer-threads 4 --cache-gib 4
```

## 4. Optional GPU & Full-Scale Reproduction

Building the CUDA-accelerated binaries requires `nvcc` and CUDA runtime libraries (tested with CUDA 11.5+ / `-arch=compute_86` on dual NVIDIA GPUs and Linux OpenMP/AVX-512):

```bash
bash build_all.sh all
python3 run_day6_patch_suite.py --cpu-bin ./day6_gdn_2pc_cpu --gpu-bin ./day6_gdn_2pc_gpu --out ./out_patch.json
python3 run_day6_dual_gpu_suite.py --cpu-bin ./day6_gdn_2pc_cpu --gpu-bin ./day6_gdn_2pc_gpu --out ./out_dual_gpu.json
python3 run_day6_e2e_suite.py --gpu-bin ./day6_e2e_2pc_gpu --out ./out_e2e.json
```

Rerunning Table 1 plaintext fidelity requires PyTorch, NumPy, Transformers, the public `Qwen/Qwen3.5-0.8B` checkpoint (`2b48083dfa97c3cbf0220cf1a5e6cffe0a511157`), and public Yelp/AG News splits passed via the CLI flags of `run_day2_qwen35_closure.py` and `run_day4_qwen35_closing.py`.

## 5. Sanitization Note

All bundled JSON measurement logs have been sanitized strictly by replacing local author directory prefixes with `./` and local hostnames with `anonymous-linux-host`. No numerical measurements, counters, or SHA-256 hashes of source files were altered.
