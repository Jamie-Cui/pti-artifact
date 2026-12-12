#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BIN="${BIN:-./build/gdn2pc_cpu}"
TRANSPORT_FLAG="${TRANSPORT_FLAG:---verify-synthetic-unix}"

echo "[1/5] Checking SHA-256 manifest integrity..."
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c MANIFEST.sha256 >/dev/null
else
  shasum -a 256 -c MANIFEST.sha256 >/dev/null
fi
echo "  PASS"

echo "[2/5] Running algebraic & finite-ring proof diagnostic checks..."
python3 verification/verify_proofs.py >/dev/null
echo "  PASS"

echo "[3/5] Recomputing 24-layer ledger and reconciling reported tables..."
python3 ledger/full_model_ledger.py >/dev/null
python3 verification/reconcile_tables.py >/dev/null
echo "  PASS"

echo "[4/5] Verifying bit-exact 2PC mixer modes against cleartext integer oracle..."
for mode in wy_serial wy_fused_serial wy_hybrid3 wy_fused_hybrid3 softmax_attn; do
  "$BIN" "$TRANSPORT_FLAG" --T 256 --heads 2 --mode "$mode" --threads 4 --dealer-threads 4 >/dev/null
  echo "  PASS: $mode (T=256, H=2, mismatches=0)"
done
"$BIN" "$TRANSPORT_FLAG" --T 256 --heads 2 --mode wy_fused_serial --gap-ars --threads 4 --dealer-threads 4 >/dev/null
echo "  PASS: wy_fused_serial --gap-ars (T=256, H=2, mismatches=0)"

echo "[5/5] Verifying bit-exact 2PC multi-layer architectural proxy (248,320 logits)..."
"$BIN" "$TRANSPORT_FLAG" --T 32 --layers 4 --mode e2e_hybrid --threads 4 --dealer-threads 4 --cache-gib 4 >/dev/null
echo "  PASS: e2e_hybrid (T=32, L=4, 248,320 logits, mismatches=0)"

echo "ALL SMOKE TESTS PASSED."
