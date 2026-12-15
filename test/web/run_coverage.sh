#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.

set -euo pipefail

read -r line_threshold branch_threshold function_threshold < <(
  node -e '
    const policy = require("./test/web/coverage-thresholds.json").minimums;
    console.log(policy.lines, policy.branches, policy.functions);
  '
)

coverage_file=$(mktemp)
trap 'rm -f "$coverage_file"' EXIT

coverage_command=(
  node
  --experimental-test-coverage
  --test
  --test-reporter=tap --test-reporter-destination=stdout
  --test-reporter=lcov "--test-reporter-destination=$coverage_file"
  '--test-coverage-include=docs/web/assets/js/**/*.js'
  '--test-coverage-include=docs/web/assets/js/**/*.mjs'
  "--test-coverage-lines=${line_threshold}"
  "--test-coverage-branches=${branch_threshold}"
  "--test-coverage-functions=${function_threshold}"
  test/web/*.mjs
)

run_web_coverage() {
  local result=0
  "${coverage_command[@]}" || result=$?
  python3 test/web/check_coverage.py "$coverage_file" \
    docs/web/assets/js/espectre-direct.js \
    docs/web/assets/js/firmware-auth.mjs \
    docs/web/assets/js/configure-tool.js || result=$?
  if (( result != 0 )); then
    echo 'Web coverage checks failed.'
  fi
  return "$result"
}

if [[ -n "${WEB_COVERAGE_LOG:-}" ]]; then
  mkdir -p "$(dirname "$WEB_COVERAGE_LOG")"
  run_web_coverage 2>&1 | tee "$WEB_COVERAGE_LOG"
else
  run_web_coverage
fi
