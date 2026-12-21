#!/usr/bin/env bash
# ADTL third-party inference code fetcher (task-4, code-deps).
#
# What it does (reproduces third_party/ as committed in this repo):
#   1. Maelic/RelateAnything @ e4f65cc5d1085f731f3ffcde40fe7c2cccb298c4
#      -> third_party/RelateAnything/  (relsgg package + pyproject + LICENSE/README + 3 docs)
#   2. Mengqi-Lei/count-anything @ 9ab1d5a82e4cc484697fd656f905845970000e23
#      -> third_party/count-anything/  (count_anything/ + vendored sam3/ + config/ + scripts + LICENSE/README)
#
# Network facts verified on Intel macOS 2026-12-17:
#   github.com:443 curl timeout; api.github.com 200; gh-proxy.com 200;
#   codeload.github.com reachable (301 at /). The archives are fetched through
#   gh-proxy with codeload as fallback. Both archives are modest
#   (~24 MB and ~66 MB compressed); the full clones are NOT required, and the
#   assets/benchmarks/datasets/docs are not extracted into third_party/.
#
# Usage:  bash scripts/deps/fetch_third_party.sh
# Idempotent: re-running replaces third_party/<repo>/ with fresh copies.
set -euo pipefail

ADTL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ADTL_ROOT"

RA_REPO="Maelic/RelateAnything"
RA_SHA="e4f65cc5d1085f731f3ffcde40fe7c2cccb298c4"
CA_REPO="Mengqi-Lei/count-anything"
CA_SHA="9ab1d5a82e4cc484697fd656f905845970000e23"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/adtl-third-party.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

fetch_archive() {
  # $1 = owner/repo, $2 = sha, $3 = output file
  local repo="$1" sha="$2" out="$3"
  if ! curl -fsSL --retry 4 --retry-delay 3 -m 900 \
      -o "$out" "https://gh-proxy.com/https://github.com/${repo}/archive/${sha}.tar.gz"; then
    echo "WARN: gh-proxy failed for ${repo}; fallback to codeload.github.com" >&2
    rm -f "$out"
    curl -fsSL --retry 4 --retry-delay 3 -m 1200 \
      -o "$out" "https://codeload.github.com/${repo}/tar.gz/${sha}"
  fi
  sha256sum "$out" 2>/dev/null || shasum -a 256 "$out"
}

echo "== RelateAnything ${RA_SHA}"
fetch_archive "$RA_REPO" "$RA_SHA" "$TMP/ra.tar.gz"
mkdir -p "$TMP/ra"
tar xzf "$TMP/ra.tar.gz" -C "$TMP/ra" --strip-components=1
rm -rf third_party/RelateAnything
mkdir -p third_party/RelateAnything/docs
cp -R "$TMP/ra/relsgg" third_party/RelateAnything/
cp "$TMP/ra/pyproject.toml" "$TMP/ra/README.md" "$TMP/ra/LICENSE" \
   "$TMP/ra/NOTICE" "$TMP/ra/THIRD_PARTY_NOTICES.md" "$TMP/ra/CITATION.cff" \
   third_party/RelateAnything/
cp "$TMP/ra/docs/installation.md" "$TMP/ra/docs/quickstart.md" "$TMP/ra/docs/pitfalls.md" \
   third_party/RelateAnything/docs/

echo "== count-anything ${CA_SHA}"
fetch_archive "$CA_REPO" "$CA_SHA" "$TMP/ca.tar.gz"
mkdir -p "$TMP/ca"
tar xzf "$TMP/ca.tar.gz" -C "$TMP/ca" --strip-components=1
rm -rf third_party/count-anything
mkdir -p third_party/count-anything/checkpoints third_party/count-anything/pretrained
cp -R "$TMP/ca/count_anything" "$TMP/ca/sam3" "$TMP/ca/config" third_party/count-anything/
cp "$TMP/ca/requirements.txt" "$TMP/ca/README.md" "$TMP/ca/LICENSE" \
   "$TMP/ca/test.sh" "$TMP/ca/val.sh" "$TMP/ca/train.sh" third_party/count-anything/
touch third_party/count-anything/checkpoints/.gitkeep third_party/count-anything/pretrained/.gitkeep
chmod +x third_party/count-anything/test.sh third_party/count-anything/val.sh third_party/count-anything/train.sh

find third_party -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
echo "OK: third_party refreshed"
find third_party/RelateAnything -type f | wc -l
find third_party/count-anything -type f | wc -l
