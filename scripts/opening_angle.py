#!/usr/bin/env python3
"""What opening angle does the prestressed cylinder predict?

The AIM returns the elastin prestretch ``G_e`` at every integration point,
and the mixture prescribes each family's homeostatic stress, so the whole
stress field is fixed -- loaded *and* unloaded.  The opening angle is
therefore an **output** of the converged model, and the one output of it that
an experiment can measure directly: excise a ring, cut it radially, photograph
how far it springs open.

Three steps, each of which can be checked on its own:

1. **Unload.**  Solve the constrained mixture built on the AIM reference
   ``X_e`` at ``p = 0``, carrying every family constitutively
   (``growth=0``), which is what an excised vessel does.  Solving the same
   model at the in vivo pressure has to return the imaged geometry, and that
   is the check that nothing was set up wrong.

2. **Estimate.**  From the transmural distribution of circumferential Cauchy
   stress in the unloaded ring, take the bending moment about the mid-wall
   and release it against the wall's own plane-strain tangent modulus.  For a
   thin ring of mid-radius ``R`` and thickness ``h``,

       alpha = 2 pi R M / (E* h^3 / 12) ,   M = int sigma_tt (r - R) dr .

3. **Cut.**  Duplicate the nodes on one radial plane so the ring is
   topologically open, solve the same unloaded problem, and measure how far
   it springs.  This needs no thin-wall assumption and no effective modulus,
   so it is the answer; step 2 is there to say whether the answer is sane.

The in vivo transmural gradient of the prestretch is *not* the residual one
and must not be turned into an angle: at 120 mmHg it contains the
pressure-induced part as well, and only what survives unloading opens a ring.

    python scripts/opening_angle.py --npz output/cyl_v3_aim_e/aim_e_final.npz \\
        --out output/opening_angle
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


# --------------------------------------------------------------- kinematics

def cylinder_frame(x: np.ndarray):
    """Circumferential, axial and radial unit fields at the nodes ``x``."""
    nx, ny = x[:, 0], x[:, 1]
    rr = np.hypot(nx, ny)
    rr = np.where(rr == 0.0, 1.0, rr)
    circ = np.column_stack([-ny / rr, nx / rr, np.zeros_like(rr)])
    axial = np.tile(np.array([0.0, 0.0, 1.0]), (len(x), 1))
    radial = np.column_stack([nx / rr, ny / rr, np.zeros_like(rr)])
    return circ, axial, radial


# ------------------------------------------------------------- mixture stress

def mixture_dev(F, J_ref, M, mat, families, growth=False):
    """Deviatoric Cauchy stress of ``prestress_mbe``, in Python.

    Line for line ``FEPrestressMBE::DevStressCore``.  The hydrostatic part is
    deliberately left out: FEBio solves these uncoupled materials in a
    three-field form, so its dilatation is an element variable and not
    ``det(F)`` at the point, and reconstructing its pressure from the bulk
    modulus misses by several kPa.  :func:`hoop_from_equilibrium` recovers it
    from radial equilibrium instead, which needs no bulk model at all and can
    be checked against a boundary condition this code never sees.

    ``F`` is ``(ne, ng, 3, 3)`` measured from the AIM reference, ``M`` a list
    of ``(ne, ng, 3)`` fibre directions in that same reference.
    """
    ne, ng = F.shape[:2]
    J = np.linalg.det(F)
    b = np.einsum("egik,egjk->egij", F, F)
    bbar = b * (J ** (-2.0 / 3.0))[..., None, None]
    I1bar = np.trace(bbar, axis1=2, axis2=3)
    b2bar = np.einsum("egik,egkj->egij", bbar, bbar)

    c1e, c2e = mat.phi_e * mat.c_e, mat.mr_c2
    s = (bbar * (c1e + c2e * I1bar)[..., None, None] - b2bar * c2e) \
        * (2.0 / J)[..., None, None]
    s = _dev(s)

    # growth=0 holds the families' mass fixed, so they occupy J_o/J of the
    # current volume (FEPrestressMBE::DevStressCore, `fscale`)
    fscale = J_ref / J
    lam_e_out = []
    for fam, Mf in zip(families, M):
        if fam["phi"] <= 0.0:
            lam_e_out.append(None)
            continue
        fv = np.einsum("egij,egj->egi", F, Mf)
        lam = np.linalg.norm(fv, axis=-1)
        lam_e = fam["lam_dep"] * lam / fam["lam_o"]
        sig = fam["sigma_h"] if growth else fiber_stress(fam, lam_e)
        nn = np.einsum("egi,egj->egij", fv / lam[..., None], fv / lam[..., None])
        s = s + _dev(nn * (fscale * fam["phi"] * sig)[..., None, None])
        lam_e_out.append(lam_e)

    return s, J, lam_e_out


def fiber_stress(fam, lam_e):
    """``FEPrestressMBE::FiberStress``: lam_e^2 * 2nd PK of the Fung fibre."""
    i4 = lam_e * lam_e
    return i4 * fam["c1"] * (i4 - 1.0) * np.exp(fam["c2"] * (i4 - 1.0) ** 2)


def _dev(t):
    tr = np.trace(t, axis1=-2, axis2=-1)
    return t - (tr / 3.0)[..., None, None] * np.eye(3)


# -------------------------------------------------------------- the FE solves

def solve_at(model, mat, X, fibers, families, J_ref, lam_o, p_kpa, workdir,
             n_steps, feb_kw):
    """One forward solve of the constitutive mixture at ``p_kpa``."""
    from prestress.febio import read_node_log_all, run_febio, write_mbe_feb

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    feb = write_mbe_feb(workdir / "run.feb", model, mat, p_kpa, X,
                        J_ref=J_ref, lam_o=lam_o, fibers=fibers,
                        families=families, growth=False, mass_balance=False,
                        n_steps=n_steps, **feb_kw)
    run_febio(feb, plugin=True)
    xs, _ = read_node_log_all(workdir / "run_pos.txt", model.n_node)
    if len(xs) == 0:
        raise RuntimeError(f"no output written for {feb}")
    return xs[-1]


# ----------------------------------------------------------------- the cut

def cut_mesh(geo, mesh):
    """The same mesh with one radial plane split, so the ring is open.

    The nodes on ``theta = 0`` are duplicated and the elements on the far
    side of that plane are repointed at the copies.  Element order, the
    integration points and therefore every per-point map are untouched, so
    the cut model takes exactly the same ``J_ref``, ``lam_o`` and fibre
    directions as the closed one.

    The constraints change, because the closed ring's two symmetry planes
    are no longer symmetry planes of anything:

      * ``u_z = 0`` on ``z = 0`` stays -- it is the axial symmetry plane of
        the tube, and the cut does not touch it;
      * ``u_y = 0`` on the ``theta = pi`` line: the opened ring is mirror
        symmetric about the plane through the cut and the axis, and that
        line is the one place the mirror fixes;
      * ``u_x = 0`` at a single node on that line, to take out the last
        translation.

    Nothing else is held, so the ring is free to spring.
    """
    from prestress.febio import FEModel

    nt, nr, nz = geo.n_theta, geo.n_r, geo.n_z
    n_node = len(mesh.nodes)

    def nid(it, ir, iz):
        return ((iz * (nr + 1)) + ir) * nt + (it % nt)

    seam = np.array([nid(0, ir, iz)
                     for iz in range(nz + 1) for ir in range(nr + 1)])
    dup = {int(n): n_node + i for i, n in enumerate(seam)}
    nodes = np.vstack([mesh.nodes, mesh.nodes[seam]])

    hexes = mesh.hexes.copy()
    # only the last circumferential column of elements reaches across the cut
    for ir in range(nr):
        for iz in range(nz):
            e = (iz * nr + ir) * nt + (nt - 1)
            for k, n in enumerate(hexes[e]):
                if n in dup and k in (2, 3, 6, 7):   # the "it + 1" corners
                    hexes[e, k] = dup[n]

    inner = mesh.inner_facets.copy()
    for iz in range(nz):
        f = iz * nt + (nt - 1)
        for k, n in enumerate(inner[f]):
            if n in dup and k in (2, 3):
                inner[f, k] = dup[n]

    fix_z = np.array([nid(it, ir, 0) for ir in range(nr + 1)
                      for it in range(nt)] + [dup[nid(0, ir, 0)]
                                              for ir in range(nr + 1)])
    mirror = np.array([nid(nt // 2, ir, iz) for iz in range(nz + 1)
                       for ir in range(nr + 1)])
    anchor = np.array([nid(nt // 2, 0, 0)])

    model = FEModel(
        nodes=nodes, elements=hexes, facets=inner,
        elem_type="hex8", facet_type="quad4",
        nodesets={"fix_z": fix_z, "mirror": mirror, "anchor": anchor},
        bcs=(("bcz", "fix_z", (0, 0, 1)),
             ("bcy", "mirror", (0, 1, 0)),
             ("bcx", "anchor", (1, 0, 0))),
    )
    return model, seam, dup


def arc_angles(model, geo, x, iz=None):
    """Sector angle and opening angle of the cut ring, in degrees.

    The mid-wall line of one axial station is walked segment by segment and
    the turning of its tangent summed.  A closed ring turns through
    ``2 pi``; what the arc falls short of that is what the cut released.
    The end segments contribute half a station's turn each, which for a
    closed-but-not-yet-sprung ring returns ``360`` exactly; the run prints
    that number before it releases anything, as the check that the walk is
    measuring what it claims to.

    Returned as a dict, because the literature reports this angle in at
    least two conventions and the number is meaningless without one.
    """
    nt, nr, nz = geo.n_theta, geo.n_r, geo.n_z
    iz = nz // 2 if iz is None else iz

    def nid(it, ir):
        return ((iz * (nr + 1)) + ir) * nt + (it % nt)

    n_node_closed = nt * (nr + 1) * (nz + 1)
    # mid-wall point per circumferential station, then the duplicated seam
    pts = [x[[nid(it, ir) for ir in range(nr + 1)]].mean(axis=0)
           for it in range(nt)]
    seam_dup = [n_node_closed + (iz * (nr + 1) + ir) for ir in range(nr + 1)]
    pts.append(x[seam_dup].mean(axis=0) if len(x) > n_node_closed
               else x[[nid(0, ir) for ir in range(nr + 1)]].mean(axis=0))
    P = np.asarray(pts)[:, :2]

    d = np.diff(P, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.diff(ang)
    turn = (turn + np.pi) % (2.0 * np.pi) - np.pi      # unwrap to (-pi, pi]
    # half an end station at each end, taken as the mean interior turn
    total = turn.sum() + turn.mean()

    theta = float(np.degrees(total))
    out = {"sector_deg": theta, "opening_deg": 360.0 - theta}

    # the tip-to-tip measure an experimenter reads off a photograph: the
    # angle at the centre of the inner arc between the two inner cut tips
    inner = np.asarray(
        [x[nid(it, 0)][:2] for it in range(nt)]
        + [x[seam_dup[0]][:2] if len(x) > n_node_closed else x[nid(0, 0)][:2]])
    mid = inner[len(inner) // 2]
    v1, v2 = inner[0] - mid, inner[-1] - mid
    cosa = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    out["tip_to_tip_deg"] = float(np.degrees(np.arccos(np.clip(cosa, -1, 1))))
    out["gap_mm"] = float(np.linalg.norm(inner[-1] - inner[0]))
    return out


# ------------------------------------------------------------------ analysis

def local_frame(model, x):
    """Integration-point radius and the cylindrical triad there."""
    from prestress.elements import element_for

    N = element_for(model.elem_type).values()
    pos = np.einsum("gn,eni->egi", N, x[model.elements])
    r = np.hypot(pos[..., 0], pos[..., 1])
    er = np.stack([pos[..., 0] / r, pos[..., 1] / r, np.zeros_like(r)], -1)
    et = np.stack([-pos[..., 1] / r, pos[..., 0] / r, np.zeros_like(r)], -1)
    ez = np.zeros_like(er)
    ez[..., 2] = 1.0
    return r, er, et, ez


def transmural(model, geo, X, x, J_ref, lam_o, mat, families, fibers,
               n_bin: int = 24, surfaces=None):
    """Transmural stress of the ring, recovered from radial equilibrium.

    The constitutive law fixes only the deviatoric part; the hydrostatic part
    is a Lagrange multiplier that the boundary conditions set.  For a tube it
    can be had exactly, with no bulk model and no appeal to FEBio's internal
    dilatation, because ``sigma_tt - sigma_rr`` is purely deviatoric and
    radial equilibrium then integrates:

        d sigma_rr / dr = (sigma_tt - sigma_rr) / r = (s_tt - s_rr) / r ,

    from ``sigma_rr(b) = 0`` on the traction-free adventitia inwards.  The
    value this returns at the lumen is therefore a prediction, not an input:
    at the in vivo pressure it has to come out at ``-p``, and in the unloaded
    ring at zero.  Both are reported as ``check_inner``.
    """
    from prestress.febio import _gp_directions
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    M = [_gp_directions(model, f) for f in fibers]
    fams = [dict(f, lam_o=lo) for f, lo in zip(families, lam_o)]
    s, J, lam_e = mixture_dev(F, J_ref, M, mat, fams)

    r, er, et, ez = local_frame(model, x)

    def comp(e):
        return np.einsum("egi,egij,egj->eg", e, s, e)

    s_rr, s_tt, s_zz = comp(er), comp(et), comp(ez)

    # The field is axisymmetric and uniform in z, so every point at one
    # radius is the same point; binning is averaging over that redundancy.
    rr, idx = _bins(r.ravel(), n_bin)
    binned = {k: _binmean(v.ravel(), idx, n_bin)
              for k, v in (("s_rr", s_rr), ("s_tt", s_tt), ("s_zz", s_zz),
                           ("lam_e", lam_e[0]), ("J", J))}

    # The integration points stop short of both surfaces -- 2x2x2 Gauss on a
    # three-element wall reaches 0.3331 to 0.3659 of a 0.33-0.37 wall -- and
    # the two slivers that leaves out are worth 3 kPa of radial stress at the
    # lumen and, because the moment weights by (r - R), rather more of the
    # moment.  So extend each profile linearly to the real surfaces, which
    # the deformed nodes give.
    if surfaces is not None:
        rr, binned = _to_surfaces(rr, binned, *surfaces)

    d = binned["s_tt"] - binned["s_rr"]
    # sigma_rr(r) = -int_r^b (s_tt - s_rr) / r' dr' , outwards-free
    integ = d / rr
    tail = np.concatenate([[0.0], np.cumsum(
        0.5 * (integ[1:] + integ[:-1]) * np.diff(rr))])
    sig_rr = tail - tail[-1]
    return dict(r=rr, sig_rr=sig_rr, sig_tt=sig_rr + d,
                sig_zz=sig_rr + binned["s_zz"] - binned["s_rr"],
                lam_e=binned["lam_e"], J=binned["J"],
                check_inner=float(sig_rr[0]))


def _to_surfaces(rr, binned, a, b):
    """Extend the binned profile linearly out to the true wall surfaces."""
    r_new = np.concatenate([[a], rr, [b]])
    out = {}
    for k, v in binned.items():
        lo = v[0] + (v[1] - v[0]) * (a - rr[0]) / (rr[1] - rr[0])
        hi = v[-1] + (v[-1] - v[-2]) * (b - rr[-1]) / (rr[-1] - rr[-2])
        out[k] = np.concatenate([[lo], v, [hi]])
    return r_new, out


def _bins(r, n):
    """``n`` radial stations and the bin each point falls in."""
    edges = np.linspace(r.min(), r.max() + 1e-12, n + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, n - 1)
    return 0.5 * (edges[:-1] + edges[1:]), idx


def _binmean(v, idx, n):
    out = np.array([v.ravel()[idx == i].mean() if (idx == i).any() else np.nan
                    for i in range(n)])
    good = ~np.isnan(out)
    return np.interp(np.arange(n), np.flatnonzero(good), out[good])


def layer_table(t, every: int = 4):
    """A readable slice of the binned transmural profile."""
    return [dict(r=float(t["r"][i]), s_rr=float(t["sig_rr"][i]),
                 s_tt=float(t["sig_tt"][i]), s_zz=float(t["sig_zz"][i]),
                 lam_e=float(t["lam_e"][i]))
            for i in list(range(0, len(t["r"]), every)) + [len(t["r"]) - 1]]



def draw(out, tables, geo, x_before, xc, ang, alpha):
    """Two panels: where the residual stress is, and what it does."""
    from prestress.plotstyle import save, txt, use

    use(quiet=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))

    a = ax[0]
    for tag, ls in (("loaded", "-"), ("unloaded", "--")):
        t = tables[tag]
        a.plot(t["r"], t["sig_tt"], ls, color="black",
               label=txt(tag + r"  $\sigma_{\theta\theta}$"))
    a.axhline(0.0, color="0.7", lw=0.6)
    a.set_xlabel(txt("radius in that configuration  ") + r"$[\mathrm{mm}]$")
    a.set_ylabel(r"$\sigma_{\theta\theta}$" + txt("  ") + r"$[\mathrm{kPa}]$")
    a.legend(loc="center right")
    a.set_title(txt("transmural hoop stress"))
    # the unloaded curve is two orders down, so it needs its own scale
    b = a.twinx()
    t = tables["unloaded"]
    b.plot(t["r"], t["sig_tt"], "--", color="#c0392b")
    b.set_ylabel(txt("unloaded  ") + r"$[\mathrm{kPa}]$", color="#c0392b")
    b.tick_params(axis="y", colors="#c0392b")
    a.lines[1].set_visible(False)
    a.legend([a.lines[0], b.lines[0]],
             [txt("loaded (left axis)"), txt("unloaded (right axis)")],
             loc="center right")

    a = ax[1]
    for x, col, lab in ((x_before, "0.75", txt("unloaded, closed")),
                        (xc, "black", txt("unloaded, cut"))):
        P = _midwall_outline(geo, x)
        a.plot(P[:, 0], P[:, 1], color=col, lw=1.6, label=lab)
    a.set_aspect("equal")
    a.set_xlabel(r"$x$" + txt("  ") + r"$[\mathrm{mm}]$")
    a.set_ylabel(r"$y$" + txt("  ") + r"$[\mathrm{mm}]$")
    a.legend(loc="lower center", fontsize=7)
    a.set_title(txt(f"opening angle {ang['opening_deg']:.1f}")
                + r"$^{\circ}$"
                + txt(f"  (thin-ring estimate {alpha:.1f}")
                + r"$^{\circ}$" + txt(")"), fontsize=8)
    fig.tight_layout()
    path = save(fig, Path(out) / "opening_angle.pdf", png=True)
    plt.close(fig)
    print(f"  figure {path} (+ .png)")


def _midwall_outline(geo, x):
    nt, nr, nz = geo.n_theta, geo.n_r, geo.n_z
    iz = nz // 2
    n_closed = nt * (nr + 1) * (nz + 1)

    def nid(it, ir):
        return ((iz * (nr + 1)) + ir) * nt + (it % nt)

    pts = [x[[nid(it, ir) for ir in range(nr + 1)]].mean(axis=0)
           for it in range(nt)]
    if len(x) > n_closed:
        pts.append(x[[n_closed + (iz * (nr + 1) + ir)
                      for ir in range(nr + 1)]].mean(axis=0))
    else:
        pts.append(pts[0])
    return np.asarray(pts)[:, :2]


# ---------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="implied",
                    help="cylinder material; 'implied' is c_e = 260 kPa, the "
                         "value the manuscript's own numbers imply")
    ap.add_argument("--npz", default="output/cyl_v3_aim_e/aim_e_final.npz",
                    help="AIM fixed point; recomputed when missing")
    ap.add_argument("--out", default="output/opening_angle")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--n-bin", type=int, default=24,
                    help="radial stations the transmural profile is binned "
                         "onto before the moment is integrated")
    ap.add_argument("--n-r", type=int, default=None,
                    help="radial elements; the default is the manuscript's 3. "
                         "The bending moment is a first moment through the "
                         "wall, so it is worth refining and watching the "
                         "angle settle -- the AIM is then recomputed.")
    ap.add_argument("--lam-dep", type=float, default=None,
                    help="fibre deposition stretch, overriding the preset's "
                         "1.1. What opens a cut ring is the mismatch between "
                         "the constituents' own natural configurations, so "
                         "this is the knob the angle should answer to; the "
                         "AIM is recomputed for it.")
    ap.add_argument("--plot", action="store_true",
                    help="draw the transmural stress and the released ring")
    ap.add_argument("--no-cut", action="store_true",
                    help="stop after the estimate, without the FE release")
    args = ap.parse_args()

    from prestress import PRESETS, CylinderGeometry
    from prestress.febio import _as_model
    from prestress.growth import mbe_reference_maps
    from prestress.mesh import build_cylinder_mesh

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mat = PRESETS[args.preset]
    geo = CylinderGeometry()
    if args.lam_dep is not None:
        mat = mat.with_(lam_dep=args.lam_dep)
        args.npz = "/nonexistent"      # sigma_h changed, so has the reference
        print(f"  lam_dep = {mat.lam_dep}; the AIM is recomputed for it")
    if args.n_r is not None and args.n_r != geo.n_r:
        geo = dataclasses.replace(geo, n_r=args.n_r)
        args.npz = "/nonexistent"      # the reference belongs to the old mesh
        print(f"  refined to n_r = {geo.n_r}; the AIM is recomputed for it")
    mesh = build_cylinder_mesh(geo)
    model = _as_model(mesh)
    x_ivo = mesh.nodes
    circ, axial, radial = cylinder_frame(x_ivo)
    fibers = [circ]
    families = [dict(c1=mat.c1, c2=mat.c2, lam_dep=mat.lam_dep,
                     phi=mat.phi_per_family)]

    npz = Path(args.npz)
    if npz.is_file():
        X = np.load(npz)["X"]
        print(f"  AIM reference from {npz}")
    else:
        from prestress.aim import make_mbe_solver, run_aim
        solve = make_mbe_solver(model, mat, mat.pressure, out / "aim",
                                fibers, n_steps=5)
        aim = run_aim(mesh, solve, max_iter=18, verbose=False)
        X = aim.configs[-1]
        print(f"  AIM recomputed: {aim.iterations} it, "
              f"residual {aim.residual[-1]:.3e} mm")

    J_ref, lam_o = mbe_reference_maps(model, X, x_ivo, fibers)
    feb_kw = dict(auto_step=True)

    # --- step 1: the two states -------------------------------------------
    print("\n--- unloading ---")
    states = {}
    for tag, p_mmhg in (("loaded", mat.pressure_mmHg), ("unloaded", 0.0)):
        p_kpa = dataclasses.replace(mat, pressure_mmHg=p_mmhg).pressure
        xs = solve_at(model, mat, X, fibers, families, J_ref, lam_o, p_kpa,
                      out / tag, args.n_steps, feb_kw)
        r = np.hypot(xs[:, 0], xs[:, 1])
        states[tag] = xs
        print(f"  {tag:9s} p = {p_mmhg:5.1f} mmHg   "
              f"r_i {r.min():.5f}  h {r.max() - r.min():.5f}  "
              f"L {xs[:, 2].max():.5f} mm"
              + (f"   max|x - x_ivo| {np.abs(xs - x_ivo).max():.2e} mm"
                 if tag == "loaded" else ""))

    # --- step 2: transmural stress and the estimate -----------------------
    print("\n--- transmural stress [kPa], from radial equilibrium ---")
    tables = {}
    for tag, xs in states.items():
        rn = np.hypot(xs[:, 0], xs[:, 1])
        t = transmural(model, geo, X, xs, J_ref, lam_o, mat, families, fibers,
                       n_bin=args.n_bin,
                       surfaces=(float(rn.min()), float(rn.max())))
        tables[tag] = t
        want = (0.0 if tag == "unloaded"
                else -dataclasses.replace(mat,
                                          pressure_mmHg=mat.pressure_mmHg).pressure)
        print(f"  {tag}:   sigma_rr at the lumen {t['check_inner']:+8.4f}, "
              f"should be {want:+8.4f} kPa")
        print("     r [mm]   sigma_rr   sigma_tt   sigma_zz   lam_e")
        for row in layer_table(t):
            print(f"    {row['r']:7.4f}  {row['s_rr']:9.3f}  "
                  f"{row['s_tt']:9.3f}  {row['s_zz']:9.3f}  {row['lam_e']:7.4f}")

    t = tables["unloaded"]
    r_s, s_s = t["r"], t["sig_tt"]
    a, b = r_s.min(), r_s.max()
    R, h = 0.5 * (a + b), b - a
    # bending moment per unit axial length, about the mid-wall
    M = float(np.trapezoid(s_s * (r_s - R), r_s))
    N = float(np.trapezoid(s_s, r_s))
    E = _plane_strain_modulus(model, geo, X, states["unloaded"], J_ref,
                              lam_o, mat, families, fibers)
    I = h ** 3 / 12.0
    alpha = float(np.degrees(2.0 * np.pi * R * M / (E * I)))
    print(f"\n  unloaded ring: a {a:.5f}  b {b:.5f}  R {R:.5f}  h {h:.5f} mm")
    print(f"  net circumferential force (should vanish)  N = {N:.4g} kPa mm")
    print(f"  bending moment about the mid-wall          M = {M:.6g} kPa mm^2")
    print(f"  plane-strain tangent modulus               E* = {E:.4g} kPa")
    print(f"  thin-ring estimate                     alpha = {alpha:.2f} deg")

    result = dict(preset=args.preset, R=float(R), h=float(h),
                  a=float(a), b=float(b), M=float(M), E_star=float(E),
                  alpha_estimate_deg=float(alpha),
                  N=N, layers={k: layer_table(v, 1) for k, v in tables.items()},
                  unloaded=dict(r_i=float(np.hypot(*states["unloaded"][:, :2].T).min()),
                                h=float(np.ptp(np.hypot(*states["unloaded"][:, :2].T))),
                                L=float(states["unloaded"][:, 2].max())),
                  in_vivo=dict(r_i=geo.r_inner, h=geo.thickness, L=geo.length))

    # --- step 3: the cut ---------------------------------------------------
    if not args.no_cut:
        print("\n--- releasing a radial cut ---")
        cmodel, seam, dup = cut_mesh(geo, mesh)
        pad = lambda f: np.vstack([f, f[seam]])
        cfib = [pad(f) for f in fibers]
        before = arc_angles(cmodel, geo, cmodel.nodes)
        print(f"  uncut check: sector {before['sector_deg']:.3f} deg "
              f"(360 means the walk is right)")
        xc = solve_at(cmodel, mat, pad(X), cfib, families, J_ref, lam_o,
                      0.0, out / "cut", args.n_steps, feb_kw)
        ang = arc_angles(cmodel, geo, xc)
        print(f"  sector angle      {ang['sector_deg']:8.2f} deg "
              f"(360 = still closed)")
        print(f"  opening angle     {ang['opening_deg']:8.2f} deg "
              f"(360 - sector)")
        print(f"  tip-to-tip angle  {ang['tip_to_tip_deg']:8.2f} deg "
              f"(what a photograph measures)")
        print(f"  gap between tips  {ang['gap_mm']:8.4f} mm")
        result["cut"] = ang
        if args.plot:
            draw(out, tables, geo, states["unloaded"], xc, ang, alpha)
        result["cut_check_sector_deg"] = before["sector_deg"]
        np.savez_compressed(out / "cut_config.npz", x=xc,
                            X=pad(X), elements=cmodel.elements)

    (out / "opening_angle.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "states.npz", X=X, **states)
    print(f"\nwrote {out / 'opening_angle.json'}")


def _plane_strain_modulus(model, geo, X, x, J_ref, lam_o, mat, families,
                          fibers, d=1e-4):
    """``d(sigma_tt - sigma_rr)/d(ln lambda_t)`` at the unloaded mid-wall.

    Bending stretches one side circumferentially and compresses the other at
    fixed axial stretch, with the radial direction taking up the volume.  The
    modulus that resists it is therefore this one, not a uniaxial Young's
    modulus -- for an incompressible neo-Hookean of shear modulus ``mu`` it
    is ``4 mu`` at zero strain, and the 1545 kPa it returns here against
    ``mu_e = 2 phi_e c_e = 348`` kPa is that, plus the fibres.
    """
    from prestress.elements import element_for
    from prestress.febio import _gp_directions
    from prestress.kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    M = [_gp_directions(model, f) for f in fibers]
    fams = [dict(f, lam_o=lo) for f, lo in zip(families, lam_o)]

    N = element_for(model.elem_type).values()
    pos = np.einsum("gn,eni->egi", N, x[model.elements])
    r = np.hypot(pos[..., 0], pos[..., 1])
    er = np.stack([pos[..., 0] / r, pos[..., 1] / r, np.zeros_like(r)], -1)
    et = np.stack([-pos[..., 1] / r, pos[..., 0] / r, np.zeros_like(r)], -1)
    ez = np.zeros_like(er); ez[..., 2] = 1.0

    def dsig(eps):
        a_, b_ = np.exp(eps), np.exp(-eps)
        G = (np.einsum("egi,egj->egij", et, et) * a_
             + np.einsum("egi,egj->egij", er, er) * b_
             + np.einsum("egi,egj->egij", ez, ez))
        s, _, _ = mixture_dev(np.einsum("egij,egjk->egik", G, F),
                                 J_ref, M, mat, fams)
        return (np.einsum("egi,egij,egj->eg", et, s, et)
                - np.einsum("egi,egij,egj->eg", er, s, er))

    E = (dsig(d) - dsig(-d)) / (2.0 * d)
    return float(E.mean())


if __name__ == "__main__":
    main()
