#!/bin/bash
# Push the source tree to the cluster.  There is no git on bouchet, so this
# rsync is the only way code gets there.
#
# The exclusions are not cosmetic.  external/ and the compiled plugin hold
# PLATFORM-SPECIFIC BINARIES that have the same names on both sides:
# external/FEBio/cbuild/bin/febio4 is an arm64 Mach-O here and an x86-64 ELF
# there.  A plain rsync silently overwrites the cluster's FEBio with the
# macOS one, and every job then dies with
#
#     OSError: [Errno 8] Exec format error: .../external/FEBio/cbuild/bin/febio4
#
# which looks nothing like a sync problem.  The cluster's FEBio and plugin
# are built there, by febio_plugin/build.sh, and are not ours to ship.
set -euo pipefail
HOST="${1:-bouchet}"
DEST="${2:-repos/Prestress/}"
cd "$(dirname "$0")/.."
rsync -az --stats \
      --exclude='.git' \
      --exclude='output' \
      --exclude='__pycache__' \
      --exclude='external' \
      --exclude='*.dylib' \
      --exclude='*.so' \
      --exclude='*.o' \
      ./ "$HOST:$DEST"
echo "synced to $HOST:$DEST"
