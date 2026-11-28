#!/usr/bin/env bash
set -euo pipefail

# Export clean extension files from omafind/extension/ to a vicinaehq/extensions fork.
# Usage: ./scripts/export-store.sh /path/to/vicinae-extensions/extensions/ai-web-search

DEST="${1:-}"
if [[ -z $DEST ]]; then
  echo "Usage: $0 <target-dir>" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="$ROOT_DIR/extension"

mkdir -p "$DEST"
rm -rf "${DEST:?}/src" "${DEST:?}/assets"
cp -a "$EXT_DIR/src" "$DEST/src"
cp -a "$EXT_DIR/assets" "$DEST/assets"
cp "$EXT_DIR/package.json" "$EXT_DIR/package-lock.json" "$EXT_DIR/tsconfig.json" "$EXT_DIR/README.md" "$EXT_DIR/LICENSE" "$DEST/"

echo "Exported clean extension files to: $DEST"
