#!/usr/bin/env bash
# Compare Blood with Hugging Face token-for-token on a generated corpus, for every model in benchmarks/data/.
# Usage: benchmarks/fuzz/run.sh SEED [--big]    (build benchmarks/rust-bench and platelet first)
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
python3 benchmarks/fuzz/gen.py "$out" "$@"
fail=0
for t in benchmarks/data/tokenizer.json benchmarks/data/models/*.json; do
  m=$(basename "$t" .json)
  benchmarks/rust-bench/target/release/platelet-bench "$out" --tok "$t" --truth-dir "$out/truth/$m" --only-dump >/dev/null
  ./platelet --verify-one "$m" "$t" "$out/truth/$m" "$out" || fail=1
done
exit $fail
