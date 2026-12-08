#!/bin/bash
# Bring the 130 mmHg AIM-E aortic fields down from the cluster and redraw the
# aorta panels of the manuscript's Figs. 3-5 from them.
#
# Until this runs, those panels are the 97 mmHg elastin-AIM field -- the only
# aortic iterate archived on this machine -- while Fig. 2's aortic ladder is
# the 130 mmHg AIM-E run.  See manuscript/README.md.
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
  echo "--- fetching $HOST:$REMOTE/iterates.npz"
  scp "$HOST:$REMOTE/iterates.npz" "$LOCAL/iterates.npz"
fi

# The wall is rebuilt locally from the VMR surface and the cached ray-cast
# radius; it reproduces the archived mesh node for node, so only the AIM-E
# reference configuration has to travel.
[ -f output/aorta/radius.npz ] || { mkdir -p output/aorta; cp output/p97/radius.npz output/aorta/radius.npz; }
cp -n output/p97/radius.npz "$LOCAL/radius.npz" 2>/dev/null || true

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

echo "--- rendering"
$PY scripts/visualize_prestress.py --case aorta \
    --npz "$LOCAL/aim_e_final.npz" --bar-scale 2.4 \
    --out "$LOCAL/fig_prestress_aorta"

echo "--- prestretch histogram data"
[ -f output/prestretch_aorta_p97.npz ] || cp output/prestretch_aorta.npz output/prestretch_aorta_p97.npz
$PY scripts/prestretch_hist.py --extract aorta --ladder "$LOCAL" \
    --k-outer 1 --out output/prestretch_aorta.npz
cp output/prestretch_aorta.npz data/prestretch_aorta.npz

echo "--- manuscript figures"
$PY - <<'PYEOF'
import shutil
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def crop(src, dst, margin=10):
    a = plt.imread(src)
    ys, xs = np.where((a[..., :3] < 0.985).any(axis=2))
    plt.imsave(dst, a[max(0, ys.min() - margin):ys.max() + 1 + margin,
                      max(0, xs.min() - margin):xs.max() + 1 + margin])
    print("  ", dst)

src = Path("output/aorta_k1_p130_tight")
out = Path("manuscript/figures")
crop(src / "fig_prestress_aorta_displacement.png", out / "figure3b.png")
for j in (1, 2, 3):
    shutil.copy(src / f"fig_prestress_aorta_lambda{j}.png",
                out / f"figure4b{j}.png")
    print("  ", out / f"figure4b{j}.png")
PYEOF

$PY scripts/prestretch_hist.py --root data --cases cylinder aorta \
    --title cylinder=Cylinder aorta=Aorta --no-suptitle --font-scale 2.6 \
    --out-fig manuscript/figures/figure5.pdf

echo
echo "done.  Now update the aortic numbers in manuscript/manuscript.tex"
echo "(Sec. 3) and drop the TODO above the Figure 3 float."
