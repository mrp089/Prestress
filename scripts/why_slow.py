#!/usr/bin/env python3
"""Why does the AIM need 19 iterations on the aorta and 8 on the heart?

The stopping criterion is ``max |U|``, a max over nodes.  If a handful of
nodes converge far more slowly than the rest, the criterion tracks them and
not the model, and the iteration count says more about those nodes than
about the method.  This compares the whole distribution of |U| against the
max it is judged by, iteration for iteration.

    python scripts/why_slow.py --case aorta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def read_pos(path: Path, n: int) -> np.ndarray:
    blocks, cur = [], []
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        if line.startswith("*"):
            if line.startswith("*Step") and cur:
                blocks.append(cur); cur = []
            continue
        cur.append(line.split())
    if cur:
        blocks.append(cur)
    a = np.array(blocks[-1], dtype=float)
    return a[:, 1:4] if a.shape[1] == 4 else a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="aorta", choices=("aorta", "heart"))
    args = ap.parse_args()
    out = ROOT / "output"

    if args.case == "aorta":
        from prestress.febio import wall_model
        from run_aorta import SRC, build_wall
        _, mesh, *_ = build_wall(out / "p97" / "radius.npz", SRC, 0.10,
                                 run=out / "aorta_equil")
        model = wall_model(mesh)
        target, n = mesh.nodes, model.n_node
        d = out / "aorta_equil/febio/aim"
        held = np.zeros(n, bool)
        held[mesh.ring_nodes] = True
    else:
        from prestress.heart import CHAMBERS, load_heart
        h = load_heart(ROOT / "eva.vtu",
                       surfaces={**CHAMBERS, "vessels": "dsurf20",
                                 "epi": "dsurf8", "base": "dsurf19"})
        target, n = h.nodes, len(h.nodes)
        d = out / "heart_equil/febio/aim"
        held = np.zeros(n, bool)
        held[h.nodesets["base"]] = True

    files = sorted(d.glob("aim_*_pos.txt"))
    print(f"{args.case}: {len(files)} iterates, {held.sum()} held nodes\n")
    print(f"{'it':>3s} {'max|U|':>11s} {'p99':>11s} {'p50':>11s} "
          f"{'max/p99':>8s} {'n>p99*2':>8s} {'argmax dist to held':>20s}")

    dist = None
    for k, f in enumerate(files, start=1):
        U = np.linalg.norm(read_pos(f, n) - target, axis=1)
        mx, p99, p50 = U.max(), np.percentile(U, 99), np.percentile(U, 50)
        i = int(U.argmax())
        if dist is None:
            from scipy.spatial import cKDTree
            dist = cKDTree(target[held]).query(target)[0]
        print(f"{k:3d} {mx:11.3e} {p99:11.3e} {p50:11.3e} "
              f"{mx / max(p99, 1e-300):8.1f} {int((U > 2 * p99).sum()):8d} "
              f"{dist[i]:20.2f}")


if __name__ == "__main__":
    main()
