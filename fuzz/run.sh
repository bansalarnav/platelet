#!/usr/bin/env bash
# Compare Blood with Hugging Face token-for-token on a generated corpus, for every model in data/.
# Usage: fuzz/run.sh SEED [--big]    (build rust-bench and blood-tok first)
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
python3 fuzz/gen.py "$out" "$@"
fail=0
for t in data/tokenizer.json data/models/*.json; do
  m=$(basename "$t" .json)
  rust-bench/target/release/qwen3-rust-bench "$out" --tok "$t" --truth-dir "$out/truth/$m" --only-dump >/dev/null
  blood-tok/qwen3_tok --verify-one "$m" "$t" "$out/truth/$m" "$out" || fail=1
done
exit $fail
