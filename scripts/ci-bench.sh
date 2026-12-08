#!/bin/sh
# Run the Criterion benchmarks and save them as a named baseline, plus a
# metadata file describing where they were measured.
#
# Usage: scripts/ci-bench.sh BASELINE_NAME [CRATE_DIR]
#
#   BASELINE_NAME  Criterion baseline name, e.g. "main" or "pr".
#   CRATE_DIR      Crate to benchmark (default: this repository). Used by CI
#                  to benchmark a checkout of the base commit.
#
# Results go to "$CARGO_TARGET_DIR/criterion" (default: ./target/criterion
# of *this* repository, also when CRATE_DIR points elsewhere, so that all
# baselines end up side by side):
#   <group>/<bench>/<BASELINE_NAME>/estimates.json
#   <BASELINE_NAME>-meta.json
#
# BENCH_ARGS overrides the Criterion options. CARGO_BUILD_TARGET may select a
# different target (e.g. x86_64-apple-darwin to run under Rosetta 2).
set -eu

name=${1:?usage: $0 BASELINE_NAME [CRATE_DIR]}
repo=$(cd "$(dirname "$0")/.." && pwd)
crate=$(cd "${2:-$repo}" && pwd)
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$repo/target}
export CARGO_TARGET_DIR
bench_args=${BENCH_ARGS:---warm-up-time 2 --measurement-time 5 --noplot}

# Name the bench targets explicitly: the library's unit-test harness would
# otherwise also receive (and reject) the Criterion options.
# shellcheck disable=SC2086 # bench_args is intentionally word-split
cargo bench --locked --manifest-path "$crate/Cargo.toml" \
    --bench ed448 --bench x448_kem -- $bench_args --save-baseline "$name"

if [ -r /proc/cpuinfo ]; then
    cpu=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1)
else
    cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)
fi
rustc_version=$(rustc --version)
target=${CARGO_BUILD_TARGET:-$(rustc -vV | sed -n 's/^host: //p')}
commit=$(git -C "$crate" rev-parse HEAD)

CPU=$cpu RUSTC=$rustc_version TARGET=$target COMMIT=$commit NAME=$name \
    python3 -c '
import json, os, datetime
print(json.dumps({
    "baseline": os.environ["NAME"],
    "commit": os.environ["COMMIT"],
    "cpu": os.environ["CPU"],
    "rustc": os.environ["RUSTC"],
    "target": os.environ["TARGET"],
    "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}, indent=2))' > "$CARGO_TARGET_DIR/criterion/$name-meta.json"

echo "saved baseline '$name' ($commit, $cpu) to $CARGO_TARGET_DIR/criterion"
