#!/usr/bin/env bash
# Put the real weights in ./model.fte when a clone only has the Git LFS pointer.
# Downloads the release asset and verifies its SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
sha=a527daa2fe5cf8424f02d8d32e50836b0f1b8e9fcf29f24ae087182c2cbe3411
url="${FTE_MODEL_URL:-https://github.com/cemsina/fasttextembed/releases/download/v1.0.0}/model.fte"
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
if [ -f model.fte ] && [ "$(sum model.fte)" = "$sha" ]; then echo "model.fte is already present"; exit 0; fi
trap 'rm -f model.fte.part' EXIT
curl -fL --retry 3 -o model.fte.part "$url"
[ "$(sum model.fte.part)" = "$sha" ] || { echo "checksum mismatch for $url" >&2; exit 1; }
mv model.fte.part model.fte
echo "model.fte ready"
