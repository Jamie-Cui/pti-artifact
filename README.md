# Gated DeltaNet 2PC — Anonymous Review Artifact

Source update with protocol code, finite diagnostics, communication accounting and benchmark drivers for **"When Decay Rounds to Zero: Two-Party Gated DeltaNet Inference with Function Secret Sharing"**.

The source-update ZIP can be used alone for the CPU comparisons. It omits the recorded measurements, checkpoint, text and binaries. To run the archive checks, use the updated sources with the original `results/` directory under the same root. Its original checksum entries are carried forward. The source checks skip those entries. New tests do not change the default schedules of the archived benchmarks.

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
│   ├── verify_proofs.py           # Finite checks of algebra, shifts, views, ranges and error examples
│   ├── fixedpoint_verifier.py     # Extended pure-Python fixed-point verifier
│   └── reconcile_tables.py        # Calculates 4A/B and 5, summarizes archived 1–3, 4C and proxy
├── ledger/
│   ├── fss_carry_ledger.py        # Gate-level FSS/ARS/WY byte & round accounting
│   └── full_model_ledger.py       # 24-layer Qwen3.5-0.8B vs All-Attention communication ledger
├── benchmarks/
│   ├── run_mixer_suite.py         # Table 2 (2K/8K standalone WY & dual-GPU Softmax)
│   ├── run_crossover_suite.py     # Table 2 (512) & Table 4C (2K paced WAN crossover)
│   ├── run_e2e_suite.py           # Timed 24-layer architectural proxy suite
│   └── fidelity/                  # Optional plaintext Qwen3.5-0.8B fidelity runners (Table 1)
├── tests/ablation.py             # Matched CPU costs and group sensitivity
├── tests/stability.cpp           # Clear FP64 residual and state comparison
├── tests/smoke_test.sh            # Automated CI-style verification pipeline (`make test`)
├── results/                       # Original release only, omitted from the source ZIP
└── MANIFEST.sha256                # SHA-256 integrity manifest of all repository files
```

## CPU checks from source

Use Python 3.9+ (standard library), Bash and a C++17 compiler. Run all commands from this directory. Linux builds need OpenMP. macOS builds use native CPU instructions without OpenMP. No CUDA, weights or downloads are needed for this section.

```bash
make cpu
bash tests/smoke_test.sh --source-only
python3 -B verification/reconcile_tables.py --source-only
python3 -B ledger/full_model_ledger.py --check
```

The smoke test verifies source hashes, finite arithmetic examples, the two communication budgets, four WY modes, softmax and gap shifts. It tests padded inputs and an 18-chunk carry. It skips archived records and the memory-intensive vocabulary projection. Use the following separate commands for Section 6.4.

```bash
python3 -B tests/ablation.py --full
python3 -B tests/ablation.py --timing
c++ -O3 -std=c++17 -pthread -Iinclude -Isrc tests/stability.cpp -o build/stability
./build/stability
```

For the numerical comparisons, use the hardware AES path of the CPU driver and diagnostic alike. Add `-march=native` on Linux or `-mcpu=native` on macOS to the diagnostic compile command to match the Makefile. The software fallback uses a different generator and can produce different synthetic inputs for the same seed. Use the same machine for all rows. Avoid concurrent benchmarks during timing.

* `--full` covers 512 and 2,048 tokens plus partial groups. It checks each reconstructed word against a clear oracle. The checks compare wire bytes, exchanges, dealer bytes and maximum readout error across all positions. `--timing` runs the six 2K variants three times in rotated order, with one worker per role and unpaced Unix sockets. The first three times in the summary are online minimum, median and maximum. The fourth is median streaming wall time. Use `--tcp` for a separate loopback experiment.
* A is `wy_serial`. The log alternative adds `--log-intervals` and includes conversion from Q16 gates. Its own oracle sums log codes directly from each interval start. B is `wy_fused_serial --local-sum`, C is `wy_fused_serial`. B and C have the same online bytes. C saves 32 dealer bytes per eligible coordinate. These controls require synthetic verification.
* The grouped comparison uses `wy_fused_hybrid3` with and without `--compact-tree`. The compact form omits unused matrices and retains projections. Select public group sizes with `--group-size 2`, `4` or `8` (default). The integer oracle recomputes the full tree for the chosen size.
* `tests/stability.cpp` estimates local residuals from the actual incoming state and propagates the Frobenius envelope over the 15 consumed boundaries. It tracks a separate uninterrupted FP64 recurrence on the same decoded inputs. This is a numerical check, with no analytical guarantee about unseen inputs.

## Checks with the original measurements

`make test` takes the full path. It also reads the archived records and runs a four-layer synthetic proxy with a 248,320-word vocabulary projection. Allow memory for the projection and three local processes. `make reconcile` prints the reported statistics and checks logical totals and default proxy volumes. It needs the original records. Use the source-only commands above for checks independent of those records.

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
| Finite proof diagnostics | `make verify-proofs` | `results/calibration_*.json`, `results/fidelity_panel_a.json` |
| Table 1 (Plaintext fidelity, Panels A–C) | `make reconcile` (rerun via `benchmarks/fidelity/`) | `results/fidelity_panel_{a,c}.json`, `results/calibration_*.json` |
| Table 2 (512 / 2K / 8K standalone 2PC) | `make reconcile` (rerun via `benchmarks/run_mixer_suite.py`) | `results/mixer_2k_8k.json`, `results/mixer_512_crossover.json` |
| Table 3 (Single-head Seq. GDN vs WY) | `make reconcile` and `src/reference/seq_vs_wy_2pc.cpp` | `results/seq_vs_wy_h1.json`, `results/wy_h1_ref.json` |
| Table 4 (Boundary fusion & WAN crossover) | `make reconcile` (rerun via `benchmarks/run_crossover_suite.py`) | `results/mixer_2k_8k.json`, `results/mixer_512_crossover.json` |
| Table 5 (24-layer communication ledger) | `python3 -B verification/reconcile_tables.py --source-only` | `results/ledger_24layer.json`, `results/tcp_anchors/` |
| 24-layer synthetic architectural proxy | `make reconcile` (rerun via `benchmarks/run_e2e_suite.py`) | `results/e2e_24layer.json` |

## Optional GPU & Public Checkpoint Reproduction

Building the CUDA target (`build/gdn2pc_gpu`) requires `nvcc` and CUDA runtime libraries (tested with CUDA 11.5+ / `-arch=compute_86` on dual NVIDIA GPUs):

```bash
make gpu
python3 benchmarks/run_crossover_suite.py --cpu-bin ./build/gdn2pc_cpu --gpu-bin ./build/gdn2pc_gpu --out ./out_crossover.json
python3 benchmarks/run_mixer_suite.py     --cpu-bin ./build/gdn2pc_cpu --gpu-bin ./build/gdn2pc_gpu --out ./out_mixer.json
python3 benchmarks/run_e2e_suite.py       --gpu-bin ./build/gdn2pc_gpu --out ./out_e2e.json
```

The GPU runners use loopback pacing on a large Linux host. The end-to-end runner also defines optional longer jobs beyond the timed cells in the manuscript. Jobs listed in a runner do not establish completed measurements. Use fresh output paths. The scripts can resume from existing files.

### Table 1 and public checkpoint

Use NumPy, PyTorch, safetensors, tokenizers and PyArrow for the pinned text model. The local model code implements the needed layers. The optional cache recipe also uses Hugging Face Datasets. The weights are pinned to revision `2b48083dfa97c3cbf0220cf1a5e6cffe0a511157` of `Qwen/Qwen3.5-0.8B`. Offline checks can be run before staging.

```bash
python3 -B benchmarks/fidelity/stage_qwen35_08b.py --selftest
python3 -B benchmarks/fidelity/probe_qwen35.py --selftest
python3 -B benchmarks/fidelity/closure_qwen35.py --selftest
python3 -B benchmarks/fidelity/closing_qwen35.py --self-test
```

Use the first 8,192 training documents in source order for each corpus. The readers shuffle them internally. Supply train Arrow or Parquet files with a `text` column under `text_cache/yelp_polarity/` and `text_cache/ag_news/`. Alternatively, prepare a fresh cache with the following Python snippet. Dataset revisions and row order affect prompt identities. Compare token hashes and scored-target counts before claiming an exact historical replay.

```python
from datasets import load_dataset
from pathlib import Path

for name, repo in [("yelp_polarity", "fancyzhx/yelp_polarity"), ("ag_news", "fancyzhx/ag_news")]:
    directory = Path("text_cache") / name
    directory.mkdir(parents=True, exist_ok=False)
    data = load_dataset(repo, split="train[:8192]")
    data.select_columns(["text"]).to_parquet(str(directory / "train.parquet"))
```

The staging command downloads about 1.75 GB. Use a dedicated model directory and fresh paths for outputs. The calibration probe supplies Layer 0 minima for Panel B. Its default configuration does not identify a separate historical 8K smoke input. Panel A exports fixtures for layers 12 and 22. Panel C defaults to four disjoint windows per length and sequential FP32 reference.

```bash
python3 -B benchmarks/fidelity/stage_qwen35_08b.py --out ./qwen35_cache
python3 -B benchmarks/fidelity/probe_qwen35.py --model-dir ./qwen35_cache --text-cache ./text_cache --out ./out_calibration.json
python3 -B benchmarks/fidelity/closure_qwen35.py --model-dir ./qwen35_cache --text-cache ./text_cache --fixture-dir ./fixtures --out ./out_panel_a.json
python3 -B benchmarks/fidelity/closing_qwen35.py --model-dir ./qwen35_cache --text-cache ./text_cache --sequences 4 --out ./out_panel_c.json
```

New Panel C output contains `decay_counts` for each sequence, schedule and layer under `headroom`. Gates and prefixes exclude padding. Long intervals count spans of two or more within live chunks. `zero_with_positive_inputs` separates rounded zeros with all-positive encoded factors from intervals crossing an encoded reset. Global totals count executions across schedules, so report frequencies using matching denominators. Historical files need no new fields.

### Three accounting scopes

* The first five rows of Table 5 start at already linked embeddings and use logical non-core costs. For 512-token fused serial the online total is 43.321 GB.
* The last two rows count serialized proxy records, nonlinear routines and query pre-scaling. Each synthetic model or embedding word adds 32 dealer bytes and zero online bytes. The 512-token hybrid proxy uses 50.11 GB online. The 8K and 16K rows are projections.
* `make ledger` prints a separate token-ID-to-client calculation that also includes owner input sharing and client output. `python3 -B ledger/full_model_ledger.py --check` verifies its difference from the first scope, then reconciles the proxy online differences by stage.

## Scope and Sanitization Notes

- **Three distinct evaluation objects**: (1) Table 1 evaluates plaintext 64-bit GDN mixer replacement on trained `Qwen/Qwen3.5-0.8B`; (2) Tables 2–4 time standalone 2PC mixers (CPU AVX-512 VAES WY vs. dual-GPU exact-DPF softmax) under single-host loopback TCP pacing; (3) the timed 24-layer engine (`e2e_*` modes) is a **Qwen3.5-shaped synthetic-weight and synthetic-embedding architectural proxy** verified bit-exact against an in-program oracle sharing the same circuit conventions (RoPE base 10,000 adjacent pairs, no `dt_bias`, pre-QK scaling, clipped 13-bit RecSqrt LUT).
- **Security model**: Theorem 2 proves perfect simulation of the mixer functionality $\mathcal{F}_{\mathrm{GDN}}$ in the linked ideal-resource hybrid model; Appendix B gives a conditional composition argument for default hardware-AES CPU shifts. It relies on private stream and public tree expansion assumptions. Gap shifts, activation LUTs, the full model and host isolation are outside that reduction.
- **Sanitization**: Bundled JSON records normalize local author directory prefixes to `./` and local hostnames to `anonymous-linux-host` without altering any numerical measurement or source SHA-256.
