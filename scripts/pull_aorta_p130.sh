#!/bin/bash
# Bring the 130 mmHg AIM-E aortic run down from the cluster, put its data into
# data/ and redraw the aorta panels of the manuscript's Figs. 3 and 4 from it.
#
# Needs a live ssh master to bouchet (the cluster asks for 2FA, which only a
# human can answer): run `ssh bouchet` in a terminal first, and this piggybacks
# on the ControlMaster socket.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=${HOST:-bouchet}
REMOTE=${REMOTE:-repos/Prestress/output/aorta_k1_p130_tight}
LOCAL=output/aorta_k1_p130_tight
PY=${PY:-/opt/homebrew/bin/python3.14}
export PYTHONPATH=src:scripts

mkdir -p "$LOCAL"
if [ ! -f "$LOCAL/iterates.npz" ]; then
  # the surface first: without it the iterates are read on the old decimated
  # mesh, which is right only for runs from before the uniform remeshing
  echo "--- fetching $HOST:$REMOTE/lumen_surface.npz"
  scp "$HOST:$REMOTE/lumen_surface.npz" "$LOCAL/lumen_surface.npz" ||
    echo "    none there: taking this for a run on the old decimated mesh"
  echo "--- fetching $HOST:$REMOTE/iterates.npz"
  scp "$HOST:$REMOTE/iterates.npz" "$LOCAL/iterates.npz"
  scp "$HOST:$REMOTE/summary.json" "$LOCAL/summary.json"
fi

# The wall is rebuilt locally from the lumen surface stored with the run, or,
# for the older runs, from the VMR surface and the cached ray-cast radius.
# Both reproduce the mesh node for node.
if [ ! -f "$LOCAL/lumen_surface.npz" ]; then
  [ -f output/aorta/radius.npz ] || { mkdir -p output/aorta; cp output/p97/radius.npz output/aorta/radius.npz; }
  cp -n output/p97/radius.npz "$LOCAL/radius.npz" 2>/dev/null || true
fi

echo "--- writing the converged iterate"
$PY - "$LOCAL" <<'PYEOF'
import sys
import numpy as np
from pathlib import Path
d = Path(sys.argv[1])
z = np.load(d / "iterates.npz")
keys = sorted(k for k in z.files if k.startswith("X"))
np.savez(d / "aim_e_final.npz", X=z[keys[-1]], residual=z["residual"])
print(f"  {len(keys)} iterates, final residual {z['residual'][-1]:.4e} mm"
      f" -> {d / 'aim_e_final.npz'}")
PYEOF

echo "--- figure data"
$PY scripts/visualize_prestress.py --case aorta \
    --npz "$LOCAL/aim_e_final.npz" --out "$LOCAL/fig_prestress_aorta"
$PY scripts/prestretch_hist.py --extract aorta --ladder "$LOCAL" \
    --k-outer 1 --out output/prestretch_aorta.npz
mkdir -p data/vtu data/ladders data/aim
cp "$LOCAL/fig_prestress_aorta.vtu" data/vtu/aorta.vtu
cp "$LOCAL/summary.json" data/ladders/aorta_p130_aim_e.json
cp "$LOCAL/aim_e_final.npz" data/aim/aorta_aim_e.npz
[ ! -f "$LOCAL/lumen_surface.npz" ] || cp "$LOCAL/lumen_surface.npz" data/aim/
cp output/prestretch_aorta.npz data/

echo "--- manuscript figures"
FIGS=manuscript/figures
cp "$LOCAL/fig_prestress_aorta_displacement.pdf" $FIGS/figure4b.pdf
for j in 1 2 3; do
  cp "$LOCAL/fig_prestress_aorta_lambda$j.png" $FIGS/figure5b$j.png
done

echo
echo "done.  Figures 3 and 6 show all three geometries: redraw them with the"
echo "commands in manuscript/README.md, then update the aortic numbers in"
echo "manuscript/manuscript.tex."
