#!/usr/bin/env bash
# Pack the parts of RailSem19 needed for SegFormer training into one tarball (run on the Mac).
#   bash scripts/remote/pack_railsem19.sh [output.tar]
# Images/masks are already compressed (JPEG/PNG), so the tar is uncompressed: fast to build/extract.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="${RAILVO_RAILSEM19:-$REPO_ROOT/data/raw/railsem19}"
OUT="${1:-$REPO_ROOT/outputs/railsem19_train.tar}"

for p in jpgs/rs19_val uint8/rs19_val rs19-config.json; do
  [[ -e "$SRC/$p" ]] || { echo "missing $SRC/$p" >&2; exit 1; }
done
mkdir -p "$(dirname "$OUT")"

echo "packing $SRC -> $OUT"
# COPYFILE_DISABLE stops macOS tar from adding ._ resource-fork files
COPYFILE_DISABLE=1 tar -C "$(dirname "$SRC")" -cf "$OUT" \
  "$(basename "$SRC")/jpgs" "$(basename "$SRC")/uint8" "$(basename "$SRC")/rs19-config.json"

echo "done: $(du -h "$OUT" | cut -f1), $(tar -tf "$OUT" | grep -c -E '\.(jpg|png)$') image/mask files"
echo
echo "upload (resumable), e.g. for a RunPod volume mounted at /workspace:"
echo "  rsync -P -e 'ssh -p <PORT> -i ~/.ssh/id_ed25519' \"$OUT\" root@<HOST>:/workspace/"
