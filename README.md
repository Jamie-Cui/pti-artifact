# Gated DeltaNet 2PC — Anonymous Review Artifact

Codebase, proof diagnostic checkers, communication ledger, benchmark harnesses, and sanitized measurement records for **"When Decay Rounds to Zero: Two-Party Gated DeltaNet Inference with Function Secret Sharing"**.

## Repository Architecture

```text
gdn-2pc/
├── Makefile / CMakeLists.txt      # Standard C++17 / CUDA build & test targets
├── include/gdn2pc/                # Modular header-only C++17 2PC protocol library
│   ├── config.hpp                 # Ring types, fixed-point constants, geometry, OpenMP helpers
│   ├── transport.hpp              # Lock-free zero-copy ShmRing, NUMA pinning, bit packing
│   ├── fss.hpp                    # AES-NI / AVX-512 VAES / ARMv8 PRG, DCF & DPF keygen/eval
│   ├── ring_ops.hpp               # Modular GEMM, Beaver/bilinear triples, LRU wire cache
│   ├── circuit.hpp                # Linked-wire DAG, batched openings, ARS / gap-bit ARS, LUTs
│   ├── wy_protocol.hpp            # Zero-Decay WY, Fused Thin-Carry, Hybrid-3, Exact-DPF Softmax
│   ├── oracle.hpp                 # Cleartext integer oracles & synthetic/fixture input loaders
│   ├── e2e_proxy.hpp              # 24-layer Qwen3.5-shaped architectural proxy + oracle
│   └── runner.hpp                 # Dealer + Party 0 + Party 1 driver, TCP/AF_UNIX & pacer
├── src/
│   ├── main.cpp                   # Unified CLI entrypoint (`gdn2pc_cpu` / `gdn2pc_gpu`)
│   ├── cuda/gpu_backend.{h,cu}    # CUDA batched DCF/DPF evaluation & GPU dealer kernels
│   └── reference/                 # Archived single-TU reference engines (Table 3 / 60-case grid / SHA-256 anchor)
├── verification/
│   ├── verify_proofs.py           # Theorem 1, 3, 4 algebraic & finite-ring diagnostic checker
│   ├── fixedpoint_verifier.py     # Extended pure-Python fixed-point verifier
│   └── reconcile_tables.py        # Recomputes paper Tables 1–5 & 24L proxy stats from results/
├── ledger/
│   ├── fss_carry_ledger.py        # Gate-level FSS/ARS/WY byte & round accounting
│   └── full_model_ledger.py       # 24-layer Qwen3.5-0.8B vs All-Attention communication ledger
├── benchmarks/
│   ├── run_mixer_suite.py         # Table 2 (2K/8K standalone WY & dual-GPU Softmax)
│   ├── run_crossover_suite.py     # Table 2 (512) & Table 4C (2K paced WAN crossover)
│   ├── run_e2e_suite.py           # Timed 24-layer architectural proxy suite
│   └── fidelity/                  # Optional plaintext Qwen3.5-0.8B fidelity runners (Table 1)
├── tests/smoke_test.sh            # Automated CI-style verification pipeline (`make test`)
├── results/                       # Metadata-sanitized JSON/JSONL records
└── MANIFEST.sha256                # SHA-256 integrity manifest of all repository files
```

## Quick Start (< 60 Seconds on CPU)

Requirements: Python 3.9+ (stdlib only) and a C++17 compiler (`g++` or `clang++`). No GPU, network access, or external weights are required.

```bash
# 1. Build CPU binary (`build/gdn2pc_cpu`) and run full automated verification suite
make test
```

`make test` checks `MANIFEST.sha256`, runs `verification/verify_proofs.py`, `ledger/full_model_ledger.py`, and `verification/reconcile_tables.py`, compiles `build/gdn2pc_cpu` with `-O3 -std=c++17 -Wall -Wextra -Werror`, and verifies bit-exact oracle agreement (`mismatches = 0`) across `wy_serial`, `wy_fused_serial`, `wy_hybrid3`, `wy_fused_hybrid3`, `softmax_attn`, `--gap-ars`, and a 4-layer `e2e_hybrid` architectural proxy (248,320 output logits).

You can also build with CMake or inspect CLI options directly:

```bash
cmake -B build_cmake && cmake --build build_cmake
./build_cmake/gdn2pc_cpu --help
```

To test over loopback TCP instead of `AF_UNIX`:

```bash
TRANSPORT_FLAG=--verify-synthetic make test
```

## Claim-to-Command Map

| Paper Component | Command | Primary Record |
|---|---|---|
| Theorems 1, 3, 4 diagnostic checks | `make verify-proofs` | `results/calibration_*.json`, `results/fidelity_panel_a.json` |
| Table 1 (Plaintext fidelity, Panels A–C) | `make reconcile` (rerun via `benchmarks/fidelity/`) | `results/fidelity_panel_{a,c}.json` |
| Table 2 (512 / 2K / 8K standalone 2PC) | `make reconcile` (rerun via `benchmarks/run_mixer_suite.py`) | `results/mixer_2k_8k.json`, `results/mixer_512_crossover.json` |
| Table 3 (Single-head Seq. GDN vs WY) | `src/reference/seq_vs_wy_2pc.cpp` | `results/seq_vs_wy_h1.json`, `results/wy_h1_ref.json` |
| Table 4 (Boundary fusion & WAN crossover) | `make reconcile` (rerun via `benchmarks/run_crossover_suite.py`) | `results/crossover_2k_ref.json`, `results/mixer_512_crossover.json` |
| Table 5 (24-layer communication ledger) | `make ledger` / `make reconcile` | `results/ledger_24layer.json`, `results/tcp_anchors/` |
| 24-layer synthetic architectural proxy | `make reconcile` (rerun via `benchmarks/run_e2e_suite.py`) | `results/e2e_24layer.json` |

## Optional GPU & Public Checkpoint Reproduction

Building the CUDA target (`build/gdn2pc_gpu`) requires `nvcc` and CUDA runtime libraries (tested with CUDA 11.5+ / `-arch=compute_86` on dual NVIDIA GPUs):

```bash
make gpu
python3 benchmarks/run_crossover_suite.py --cpu-bin ./build/gdn2pc_cpu --gpu-bin ./build/gdn2pc_gpu --out ./out_crossover.json
python3 benchmarks/run_mixer_suite.py     --cpu-bin ./build/gdn2pc_cpu --gpu-bin ./build/gdn2pc_gpu --out ./out_mixer.json
python3 benchmarks/run_e2e_suite.py       --gpu-bin ./build/gdn2pc_gpu --out ./out_e2e.json
```

Rerunning Table 1 plaintext fidelity requires downloading the public `Qwen/Qwen3.5-0.8B` checkpoint (revision `2b48083dfa97c3cbf0220cf1a5e6cffe0a511157`) and public Yelp Polarity / AG News splits independently, then running `benchmarks/fidelity/closure_qwen35.py` and `benchmarks/fidelity/closing_qwen35.py`.

## Scope and Sanitization Notes

- **Three distinct evaluation objects**: (1) Table 1 evaluates plaintext 64-bit GDN mixer replacement on trained `Qwen/Qwen3.5-0.8B`; (2) Tables 2–4 time standalone 2PC mixers (CPU AVX-512 VAES WY vs. dual-GPU exact-DPF softmax) under single-host loopback TCP pacing; (3) the timed 24-layer engine (`e2e_*` modes) is a **Qwen3.5-shaped synthetic-weight and synthetic-embedding architectural proxy** verified bit-exact against an in-program oracle sharing the same circuit conventions (RoPE base 10,000 adjacent pairs, no `dt_bias`, pre-QK scaling, clipped 13-bit RecSqrt LUT).
- **Security model**: Theorem 2 proves perfect simulation of the mixer functionality $\mathcal{F}_{\mathrm{GDN}}$ in the linked ideal-resource hybrid model; concrete multi-key linked-ARS composition and multi-host dealer isolation remain outside the harness.
- **Sanitization**: Bundled JSON records normalize local author directory prefixes to `./` and local hostnames to `anonymous-linux-host` without altering any numerical measurement or source SHA-256.
