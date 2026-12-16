"""What in vivo fibre angle did a recovery run actually realise?

The claim ``--exact-pullback`` makes is not about the deposition stretch it
reports, it is that every integration point ends up carrying the closure
angle.  Nothing in ``recover.json`` records whether that happened, so this
reads the iterate back out of the run itself: each ``aim_k`` node log opens
at t = 0 with that iterate's reference configuration, so the last one is the
answer the AIM stopped at.  Rebuild the fibre field the run used, push it
forward through F_o and measure.  The exact pull-back lands on one angle to
machine precision; the homogenised one spans about seven degrees across this
wall.

The run's lam_theta profile is recomputed here as well rather than read back,
so a stored profile and the configuration it came from can be checked against
each other.

    python scripts/check_pullback.py cyl_pbnew_r08 [...]

Run it where the ``aim_*`` directories are -- they stay on the cluster, so
this is usually a cluster-side script.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prestress.febio import read_node_log_all, _gp_directions
from prestress.kinematics import deformation_gradients
import mouse_dta as M


def last_iterate(run, n_node):
    d = sorted((run / "aim").glob("aim_*"))[-1]
    xs, ts = read_node_log_all(d / "mbe_pos.txt", n_node)
    return d.name, np.asarray(xs[0]), np.asarray(xs[-1])


def report(name):
    run = Path("output") / name
    d = json.loads((run / "recover.json").read_text())
    af = d["closure"]["angle_from"]
    m = d["mesh"]
    geo, mat, mesh, model, fibers, families, frame, _ = M.build(
        af, m["n_theta"], m["n_r"], m["n_z"], m["length"], d["bulk_ratio"])
    x = mesh.nodes
    tag, X, xf = last_iterate(run, model.n_node)

    circ, axial, _ = frame
    c_gp = _gp_directions(model, circ)
    a_gp = _gp_directions(model, axial)
    fam = M.families_of(af)
    k = int(np.argmax([abs(f["n_t"] * f["n_z"]) for f in fam]))   # a diagonal one
    want = np.degrees(np.arctan2(abs(fam[k]["n_z"]), abs(fam[k]["n_t"])))

    field = (M.exact_fiber_field(model, x, frame, af)
             if d["exact_pullback"] else fibers)
    Ms = field(X) if callable(field) else field
    Mk = np.asarray(Ms[k], dtype=float)
    if Mk.ndim == 2:                       # a nodal field, as the run wrote it
        Mk = _gp_directions(model, Mk)

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    n = np.einsum("egij,egj->egi", F, Mk)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ang = np.degrees(np.arctan2(abs(np.einsum("egi,egi->eg", n, a_gp)),
                                abs(np.einsum("egi,egi->eg", n, c_gp))))

    nodes = X[model.elements]
    rad = np.hypot(nodes[..., 0], nodes[..., 1]).mean(axis=1)
    edges = np.linspace(rad.min(), rad.max() + 1e-12, m["n_r"] + 1)
    idx = np.clip(np.digitize(rad, edges) - 1, 0, m["n_r"] - 1)
    sh = [ang[idx == j].mean() for j in range(m["n_r"])]
    print(f"{name}  ({tag}, exact={d['exact_pullback']})  want {want:.2f} deg")
    print(f"   realised {ang.min():7.3f} .. {ang.max():7.3f}  "
          f"spread {ang.max()-ang.min():6.3f}  mean {ang.mean():7.3f}")
    print("   shell means: " + "  ".join(f"{v:.2f}" for v in sh))

    # the stretch profile, recomputed here rather than read back
    from cylinder_axial import radial_profile
    from thickwall import solve as tw_solve, wall as tw_wall
    st = tw_solve(tw_wall(af))
    r3, lam3, z3 = radial_profile(model, X, x, frame)
    sel = z3 < m["length"] / 4
    r3, lam3 = r3[sel], lam3[sel]
    e3 = np.linspace(r3.min(), r3.max() + 1e-12, m["n_r"] + 1)
    i3 = np.clip(np.digitize(r3, e3) - 1, 0, m["n_r"] - 1)
    rs = np.array([r3[i3 == j].mean() for j in range(m["n_r"])])
    ls = np.array([lam3[i3 == j].mean() for j in range(m["n_r"])])
    ref = np.interp(rs, st["r"], st["lam_t"])
    err = 100 * (ls - ref) / ref
    stored = np.array(d["profile"]["lam_theta"])
    print(f"   lam vs thick-wall: RMS {np.sqrt((err**2).mean()):6.3f}%  "
          f"mean {err.mean():+6.3f}%  per shell "
          + " ".join(f"{v:+.3f}" for v in err))
    print(f"   stored profile len {stored.size}, recomputed {lam3.size} "
          f"(all elements {r3.size})")


for nm in sys.argv[1:]:
    report(nm)
