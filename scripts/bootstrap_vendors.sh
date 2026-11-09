#!/usr/bin/env bash
# Clone / refresh pinned third-party checkouts (vendor code unmodified).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/third_party"
cd "${ROOT}/third_party"

# IBM/NESTFUL returned 404 from this host; use public fork preserving official eval.
NESTFUL_URL="${NESTFUL_URL:-https://github.com/aaaallleen/NESTFUL.git}"
NESTFUL_COMMIT="$(cat "${ROOT}/third_party/NESTFUL.COMMIT" 2>/dev/null || true)"
if [[ ! -d NESTFUL/.git ]]; then
  git clone "${NESTFUL_URL}" NESTFUL
fi
if [[ -n "${NESTFUL_COMMIT}" ]]; then
  git -C NESTFUL fetch --depth 1 origin "${NESTFUL_COMMIT}" || true
  git -C NESTFUL checkout "${NESTFUL_COMMIT}" || git -C NESTFUL checkout "$(git -C NESTFUL rev-parse HEAD)"
fi
git -C NESTFUL rev-parse HEAD > "${ROOT}/third_party/NESTFUL.COMMIT"

RAGEN_URL="${RAGEN_URL:-https://github.com/mll-lab-nu/RAGEN.git}"
RAGEN_COMMIT="$(cat "${ROOT}/third_party/RAGEN.COMMIT" 2>/dev/null || true)"
if [[ ! -d RAGEN/.git ]]; then
  git clone --depth 1 "${RAGEN_URL}" RAGEN
fi
if [[ -n "${RAGEN_COMMIT}" ]]; then
  git -C RAGEN fetch --depth 1 origin "${RAGEN_COMMIT}" || true
  git -C RAGEN checkout "${RAGEN_COMMIT}" || true
fi
git -C RAGEN rev-parse HEAD > "${ROOT}/third_party/RAGEN.COMMIT"

echo "Vendors ready:"
echo "  NESTFUL=$(cat "${ROOT}/third_party/NESTFUL.COMMIT")"
echo "  RAGEN=$(cat "${ROOT}/third_party/RAGEN.COMMIT")"
