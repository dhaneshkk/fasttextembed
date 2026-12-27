#!/usr/bin/env bash
# Copy the engine into the bindings that must ship it in-tree (a Go module and an npm package
# only contain their own subtree). Run after changing src/ or include/.
#   tools/sync_vendor.sh          copy
#   tools/sync_vendor.sh --check  fail if a copy is out of date (CI)
set -euo pipefail
cd "$(dirname "$0")/.."
for b in go js; do
  d="bindings/$b/csrc"
  if [ "${1:-}" = "--check" ]; then
    diff -r src "$d/src" && diff -r include "$d/include" || { echo "$d is stale: run tools/sync_vendor.sh" >&2; exit 1; }
  else
    rm -rf "$d"; mkdir -p "$d"; cp -R src "$d/src"; cp -R include "$d/include"
  fi
done
