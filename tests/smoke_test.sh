#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BIN="${BIN:-./build/gdn2pc_cpu}"
TRANSPORT_FLAG="${TRANSPORT_FLAG:---verify-synthetic-unix}"

source_only=false
if [[ "$#" == 1 && "$1" == "--source-only" ]]; then
  source_only=true
elif [[ "$#" != 0 ]]; then
  echo "Usage: bash tests/smoke_test.sh [--source-only]" >&2
  exit 2
fi

echo "[1/5] Checking manifest for selected scope..."
manifest_entries() {
  if "$source_only"; then
    grep -v '  results/' MANIFEST.sha256
  else
    cat MANIFEST.sha256
  fi
}
if command -v sha256sum >/dev/null 2>&1; then
  manifest_entries | sha256sum -c - >/dev/null
else
  manifest_entries | shasum -a 256 -c - >/dev/null
fi
echo "  PASS"

echo "[2/5] Running finite-ring and algebraic diagnostics..."
python3 -B verification/verify_proofs.py "$@" >/dev/null
echo "  PASS"

echo "[3/5] Checking budgets and selected tables..."
python3 -B ledger/full_model_ledger.py --check >/dev/null
python3 -B verification/reconcile_tables.py "$@" >/dev/null
echo "  PASS"

echo "[4/5] Verifying bit-exact 2PC mixer modes against cleartext integer oracle..."
for mode in wy_serial wy_fused_serial wy_hybrid3 wy_fused_hybrid3 softmax_attn; do
  "$BIN" "$TRANSPORT_FLAG" --T 256 --heads 2 --mode "$mode" --threads 4 --dealer-threads 4 >/dev/null
  echo "  PASS: $mode (T=256, H=2, mismatches=0)"
done
"$BIN" "$TRANSPORT_FLAG" --T 256 --heads 2 --mode wy_fused_serial --gap-ars --threads 4 --dealer-threads 4 >/dev/null
echo "  PASS: wy_fused_serial --gap-ars (T=256, H=2, mismatches=0)"

echo "[5/5] Checking single-shift alternatives, compact carry and log intervals..."
if [[ "$TRANSPORT_FLAG" == "--verify-synthetic" ]]; then
  python3 -B tests/ablation.py --binary "$BIN" --tcp
else
  python3 -B tests/ablation.py --binary "$BIN"
fi
if "$source_only"; then
  echo "SOURCE-ONLY CHECKS PASSED. Archived records and high-memory proxy skipped."
  exit 0
fi
echo "[Full suite] Verifying bit-exact 2PC multi-layer architectural proxy (248,320 logits)..."
"$BIN" "$TRANSPORT_FLAG" --T 32 --layers 4 --mode e2e_hybrid --threads 4 --dealer-threads 4 --cache-gib 4 >/dev/null
echo "  PASS: e2e_hybrid (T=32, L=4, 248,320 logits, mismatches=0)"

echo "ALL SMOKE TESTS PASSED."
