#!/bin/bash
# Run the BAM test suite. Three tiers, ordered by cost.
#
# Tier 1 (fast, ~5 sec, no GPU, no data):
#   imports, config, provenance, notebooks
#
# Tier 2 (~30 sec, no GPU, downloads CIFAR-10 to ./data/):
#   unified_bam, defenses, cli
#
# Tier 3 (~1 min, needs CIFAR-10 victim checkpoint, optional):
#   paper_match — SKIPPED if no victim found
#
# Usage:
#   bash tests/run_tests.sh           # run all tiers
#   bash tests/run_tests.sh --tier 1  # tier 1 only
#   bash tests/run_tests.sh --tier 2  # tiers 1+2

set -u
cd "$(dirname "$0")/.."

# Pick Python: prefer the conda llama-test env (has torch); fallback to system python
PYTHON=""
for candidate in \
    /home/benchayi/.conda/envs/llama-test/bin/python \
    /home/benchayi/.conda/envs/blackwell-sm120/bin/python \
    python3 \
    python; do
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then
        PYTHON=$candidate
        break
    fi
done
if [ -z "$PYTHON" ]; then
    echo "ERROR: no Python found"
    exit 1
fi
echo "Using Python: $PYTHON"
echo ""

MAX_TIER=${1:-3}
if [ "$MAX_TIER" = "--tier" ]; then MAX_TIER=$2; fi

TIER1=(test_imports test_config test_provenance test_notebooks)
TIER2=(test_unified_bam test_defenses test_cli)
TIER3=(test_paper_match)

run_test() {
    local name=$1
    local tier=$2
    echo "=== [Tier $tier] $name ==="
    if $PYTHON "tests/${name}.py" 2>&1 | tail -50; then
        echo "  → $name PASSED"
        return 0
    else
        echo "  → $name FAILED"
        return 1
    fi
}

passed=0; failed=0; skipped=0

run_tier() {
    local tier=$1
    shift
    local tests=("$@")
    for t in "${tests[@]}"; do
        if run_test "$t" "$tier"; then
            passed=$((passed+1))
        else
            # paper_match returns 0 even when skipped; failures are real
            failed=$((failed+1))
        fi
        echo ""
    done
}

run_tier 1 "${TIER1[@]}"
if [ "$MAX_TIER" -ge 2 ]; then run_tier 2 "${TIER2[@]}"; fi
if [ "$MAX_TIER" -ge 3 ]; then run_tier 3 "${TIER3[@]}"; fi

echo "============================================================"
echo "  Suite summary: passed=$passed, failed=$failed"
echo "============================================================"

[ "$failed" -eq 0 ] && exit 0 || exit 1
