"""Growth & remodelling started from an imperfectly prestressed configuration.

After Gebauer et al. (BMMB 2023): a prestressing algorithm is only ever run to
a finite tolerance, so the prestressed state is not exactly in mechanobiological
equilibrium.  Running growth & remodelling with unchanged loading then produces
a small, spurious adaptation.  Here that adaptation is measured as a function of
the residual at which the AIM was stopped.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import warnings

import numpy as np

from .febio import (read_node_log, read_node_log_all, run_febio,
                    write_cmm_feb, write_elastin_feb)
from .kinematics import prestretch_maps
from .mesh import CylinderMesh
from .params import MaterialParams

__all__ = ["GrowthResult", "run_growth", "equilibrated_residual"]


@dataclass
class GrowthResult:
    """Trajectory of a G&R run started from a prestressed configuration."""

    times: np.ndarray            # (n_step,)
    drift: np.ndarray            # max |x(t) - x_ivo| [mm]
    drift_rms: np.ndarray        # RMS nodal distance from x_ivo [mm]
    r_inner: np.ndarray          # inner radius [mm]
    thickness: np.ndarray        # wall thickness [mm]
    length: np.ndarray           # length [mm]
    t_gr: float
    prestress_residual: float    # AIM residual of the configuration used
    completed: bool = True       # False if the solver stopped early

    @property
    def drift_loaded(self) -> float:
        """Residual displacement right after loading, before any G&R."""
        i = int(np.argmin(np.abs(self.times - self.t_gr)))
        return float(self.drift[i])

    @property
    def drift_final(self) -> float:
        return float(self.drift[-1])

    def drift_at(self, t: float) -> float:
        """Spurious displacement at (the output step closest to) time ``t``."""
        return float(self.drift[int(np.argmin(np.abs(self.times - t)))])


def run_growth(
    mesh: CylinderMesh,
    p: MaterialParams,
    X: np.ndarray,
    workdir: str | Path,
    prestress_residual: float = np.nan,
    k_d: float = 1.0,
    K_sigma: float = 1.0,
    t_gr: float = 1.0,
    t_end: float = 11.0,
    n_steps: int = 20,
    gr_step: float = 0.05,
    plot: bool = False,
    timeout: float = 900.0,
) -> GrowthResult:
    """Load the prestressed mesh ``X`` to the in vivo pressure and let it adapt.

    ``X`` is a stress-free elastin configuration produced by the AIM.  The
    in vivo pressure is reached at ``t_gr``; growth & remodelling then run until
    ``t_end`` with the loading held constant, so any further motion is spurious.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    x = mesh.nodes
    lam_ref, J_ref = prestretch_maps(mesh, X, x)

    feb = write_cmm_feb(
        workdir / "growth.feb", mesh, p, p.pressure, X,
        lam_ref=lam_ref, J_ref=J_ref, phi_c=p.phi_ef,
        k_d=k_d, K_sigma=K_sigma, t_gr=t_gr, t_end=t_end,
        n_steps=n_steps, gr_step=gr_step, plot=plot,
    )
    completed = True
    try:
        run_febio(feb, plugin=True, timeout=timeout)
    except (RuntimeError, subprocess.TimeoutExpired):
        # The G&R problem can lose stability (see docs/corrections.md); FEBio
        # then stops, but everything written up to that point is still valid.
        completed = False
    xs, ts = read_node_log_all(workdir / "growth_pos.txt", mesh.n_node)
    if len(xs) == 0:
        raise RuntimeError(f"no output written for {feb}")

    d = xs - x[None]
    rad = np.linalg.norm(xs[..., :2], axis=-1)
    return GrowthResult(
        times=ts,
        drift=np.abs(d).max(axis=(1, 2)),
        drift_rms=np.sqrt((np.linalg.norm(d, axis=-1) ** 2).mean(axis=1)),
        r_inner=rad.min(axis=1),
        thickness=rad.max(axis=1) - rad.min(axis=1),
        length=xs[..., 2].max(axis=1) - xs[..., 2].min(axis=1),
        t_gr=t_gr,
        prestress_residual=prestress_residual,
        completed=completed,
    )


def equilibrated_residual(
    mesh: CylinderMesh,
    p: MaterialParams,
    X: np.ndarray,
    workdir: str | Path,
    n_steps: int = 5,
) -> tuple[float, np.ndarray]:
    """Residual displacement of the mechanobiologically equilibrated state.

    No time stepping is needed to answer "how far does an imperfectly
    prestressed vessel sit from the imaged geometry".  At mechanobiological
    equilibrium every turning-over constituent is back at its deposition
    stretch by definition, so its Cauchy stress is the prescribed homeostatic
    one and the fibre family acts as a *constant* prestress.  What remains is a
    single nonlinear elastic solve: elastin at the prestretch the AIM produced,
    the fibre at ``sigma_h``, the true in vivo pressure.

    This is the equilibrated constrained mixture of Latorre & Humphrey (2018)
    with the mass held fixed.  Letting the mass adjust as well needs one further
    a priori quantity -- the homeostatic tissue-level stress that mediates
    production -- because at equilibrium the constituent-level stimulus vanishes
    identically and no longer pins the mass.  It adds a first-order correction
    whose gain depends on that stimulus; in the transient runs here the fibre
    mass moved by less than 1e-4 in relative terms, so it is negligible for the
    cylinder, but that is an observation rather than a general result.

    Returns ``(max |x - x_ivo|, x)``.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    lam_ref, J_ref = prestretch_maps(mesh, X, mesh.nodes)
    feb = write_cmm_feb(
        workdir / "equil.feb", mesh, p, p.pressure, X,
        lam_ref=lam_ref, J_ref=J_ref, phi_c=p.phi_ef, k_d=0.0,
        n_steps=n_steps,
    )
    run_febio(feb, plugin=True)
    x = read_node_log(workdir / "equil_pos.txt", mesh.n_node)
    return float(np.abs(x - mesh.nodes).max()), x


def mbe_reference_maps(model, X, x, fibers):
    """Where the homeostatic state sits, as the ``prestress_mbe`` maps.

    ``F_o = dx/dX`` carries the AIM iterate ``X`` onto the imaged geometry
    ``x``.  The material needs only two things from it per integration point:
    ``det(F_o)``, which converts a mass fraction referred to the in vivo
    configuration into one referred to ``X``, and ``|F_o M_f|`` per family,
    which makes the elastic fibre stretch ``G_f |F M_f| / |F_o M_f|`` equal
    the deposition stretch exactly when the solve sits on the image.

    ``fibers`` are direction fields on the reference mesh, either nodal, the
    convention :func:`prestress.kinematics.convect_directions` uses, or
    already at the integration points.

    Returns ``(J_ref, [lam_o per family])``, each ``(n_elem, n_gp)``.
    """
    from .kinematics import deformation_gradients
    from .febio import _gp_directions

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    J_ref = np.linalg.det(F)
    if not np.all(J_ref > 0.0):
        n = int((J_ref <= 0.0).sum())
        raise InvertedReference(
            f"{n} integration points have det(F_o) <= 0; the map from the AIM "
            "iterate onto the imaged geometry is inverted there")

    lam_o = []
    for f in fibers:
        # the direction field at the integration points, then pushed forward
        M = _gp_directions(model, f)
        lam_o.append(np.linalg.norm(np.einsum("egij,egj->egi", F, M), axis=-1))
    return J_ref, lam_o


def pull_back_directions(model, X, x, n_gp):
    """Reference directions whose push-forward by ``F_o`` is ``n_gp``.

    The material directions live on the AIM reference and the forward model
    convects them, ``n = F M / |F M|``.  What is known is the other end: the
    in vivo angle, measured on the imaged geometry.  So what the solve needs
    is the pull-back, ``M ~ F_o^-1 n``, and because ``F_o = dx/dX`` moves
    with the iterate, so does ``M``.

    Approximating ``F_o`` by one homogenised ``diag(G_t, G_z, G_r)`` is only
    exact where the wall actually deforms by that amount.  On a thick wall
    it does not: ``lam_theta`` runs from 2.19 at the lumen to 1.68 at the
    adventitia against a thin-wall 1.90, so a single pull-back lands the in
    vivo angle on its target at mid-wall and misses by three degrees either
    side -- six and a half degrees across the wall for the mouse DTA.  That
    is a modelling error, not a discretisation one, and refining the mesh
    does not touch it.

    ``n_gp`` is ``(n_elem, n_gp, 3)``, the wanted directions in the imaged
    configuration, which does not move.  Returns the same shape.
    """
    from .kinematics import deformation_gradients

    F = deformation_gradients(X, x, model.elements, model.elem_type)
    M = np.linalg.solve(F, np.asarray(n_gp, dtype=float)[..., None])[..., 0]
    return M / np.linalg.norm(M, axis=-1, keepdims=True)


class InvertedReference(RuntimeError, ValueError):
    """An AIM iterate whose map onto the image is inverted somewhere.

    A RuntimeError, so ``run_aim`` backtracks on it as on a failed FEBio
    solve: the quasi-Newton step that proposed it was too long.  On
    Latorre's cylinder started from the image, Anderson's first secant step
    extrapolates fifty-fold -- the residual barely changes between the first
    two iterates, because the stiff fibres hold the forward solution at the
    image whatever X is -- and inverted every element.  Still a ValueError
    for anything that caught it as one before.
    """


def mbe_residual(
    model, p, X: np.ndarray, x_target: np.ndarray, fibers, workdir,
    families=None, growth: bool = True, mass_balance: bool = True,
    n_steps: int = 10, start: str = "ramp", release: str = "jump",
    on_failure: str = "raise", release_rtol: float | None = None,
    **feb_kw,
) -> tuple[float, np.ndarray, dict]:
    """Equilibrate one AIM iterate with the ``prestress_mbe`` material.

    One monotone pressure ramp of the constrained mixture built on ``X``,
    or, with ``start="image"``, the same load reached with every node held
    at ``x_target`` and then released, so that the solve settles on the
    equilibrium nearest the image (see :func:`prestress.febio.write_mbe_feb`).
    ``start="forward"`` holds the nodes where the mixture with every family
    carried constitutively comes to rest on ``X`` instead, which for an AIM
    iterate is the state the AIM itself solved for.  ``release="fade"``
    lets go of the hold gradually, which carries iterates far from the
    fixed point; ``"jump"`` lets go at once.

    ``on_failure="return"`` reports a solve that stops short instead of
    raising: the last state it converged to, with ``info["converged"]``
    false and ``info["time"]`` saying how far it got (1 is full load and
    the hold, 2 the end of the release).

    ``release_rtol`` sets the release step's convergence floor relative to
    the load: ``release_rtol`` times the initial residual of the hold's
    first step, a load step.  FEBio's rtol is relative to each step's own
    initial residual, and a release step starts many orders below a load
    step, at a level round-off then never gets under (the aorta stalls at
    1e-11, the cylinder's mass-balance law at 1e-16 to 5e-15 against a
    start of 2.7e-12).  An absolute ``release_min_residual`` cannot serve
    every geometry: it has to clear the aorta's round-off yet stay below
    the cylinder's first Newton iterate.  Relative to the load, the same
    1e-15 the load steps use does both.
    ``growth`` picks the mixture: off, every family is carried
    constitutively and the solve rests at the equilibrated state; on, every
    family sits at its deposition stretch carrying sigma_h, which is
    mechanobiological equilibrium, and ``mass_balance`` then decides whether
    mass may follow the volume change.  Calling this twice, with ``growth``
    on and ``mass_balance`` off and then on, brackets how much a G&R
    simulation started from ``X`` would grow.

    This is the same question :func:`equilibrated_forces_residual` answers,
    asked of a constitutive model inside the solver rather than of a
    fixed-point loop in Python.

    Returns ``(max |x - x_target|, x, info)``.
    """
    from .febio import read_node_log_all, run_febio, write_mbe_feb

    from .febio import holding_forces, read_node_log

    if start not in ("ramp", "image", "forward"):
        raise ValueError(f"start must be 'ramp', 'image' or 'forward', "
                         f"not {start!r}")
    if release not in ("jump", "fade"):
        raise ValueError(f"release must be 'jump' or 'fade', not {release!r}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    J_ref, lam_o = mbe_reference_maps(model, X, x_target, fibers)
    kw = dict(J_ref=J_ref, lam_o=lam_o, fibers=fibers, families=families,
              growth=growth, mass_balance=mass_balance, n_steps=n_steps,
              **feb_kw)

    x0 = forces = None
    if start == "image":
        x0 = x_target
    elif start == "forward":
        _, x0, _ = mbe_residual(model, p, X, x_target, fibers,
                                workdir / "forward", families=families,
                                growth=False, mass_balance=False,
                                n_steps=n_steps, **feb_kw)
    if x0 is not None and (release == "fade" or release_rtol is not None):
        hold = write_mbe_feb(workdir / "hold.feb", model, p, p.pressure, X,
                             start_at=x0, hold_only=True, **kw)
        run_febio(hold, plugin=True)
        if release == "fade":
            forces = holding_forces(
                read_node_log(workdir / "hold_react.txt", model.n_node),
                model)
        if release_rtol is not None:
            r0 = first_residual(workdir / "hold.log")
            kw["release_min_residual"] = float(release_rtol) * r0

    feb = write_mbe_feb(workdir / "mbe.feb", model, p, p.pressure, X,
                        start_at=x0, release_forces=forces, **kw)
    converged = True
    try:
        run_febio(feb, plugin=True)
    except RuntimeError:
        if on_failure != "return":
            raise
        converged = False

    pos = workdir / "mbe_pos.txt"
    xs, ts = (read_node_log_all(pos, model.n_node) if pos.is_file()
              else ([], []))
    if len(xs) == 0:
        raise RuntimeError(f"no output written for {feb}")
    d = np.abs(xs - x_target[None]).max(axis=(1, 2))

    x = xs[-1]
    info = dict(times=[float(v) for v in ts],
                drift=[float(v) for v in d],
                converged=converged, time=float(ts[-1]),
                release_min_residual=kw.get("release_min_residual"))
    return float(np.abs(x - x_target).max()), x, info


def first_residual(log: Path) -> float:
    """Initial residual norm of the first Newton iteration in a FEBio log."""
    import re
    m = re.search(r"^\s*residual\s+([0-9.eE+-]+)\s", Path(log).read_text(),
                  re.M)
    if m is None:
        raise RuntimeError(f"no residual in {log}")
    return float(m.group(1))


def equilibrated_forces_residual(
    model, p, X: np.ndarray, x_target: np.ndarray, fibers, workdir,
    sigma: float | "Sequence[float]" | None = None,
    n_steps: int = 10, max_iter: int = 12,
    tol: float = 1e-6, verbose: bool = True, **feb_kw,
) -> tuple[float, np.ndarray, list[float]]:
    """Equilibrated constrained mixture, solved as a black box on any mesh.

    At mechanobiological equilibrium every turning-over constituent is back at
    its deposition stretch *by definition*, so each fibre family carries the
    prescribed homeostatic Cauchy stress ``sigma_h`` along its own direction.
    No time stepping and no mass-production parameters are needed -- see
    ``docs/growth.md``.

    The difference from the AIM's ``nodal`` variant is that here the fibre
    stress is a **follower** load rather than a dead one.  The AIM may compute
    its nodal forces once, on the imaged geometry, because at its own fixed
    point the configuration *is* the imaged geometry.  The equilibrated state
    is a different question -- where does this prestressed wall actually come
    to rest? -- and the answer has the fibres convected and the forces
    integrated over the deformed volume.  So the forces are recomputed on the
    current configuration and the solve repeated until they stop moving it.

    This needs no plugin and no constrained-mixture material: the solver still
    sees only an isotropic solid, a follower pressure and nodal loads.  The
    one approximation is that the mass is held fixed, which is the same one
    :func:`equilibrated_residual` makes.

    ``fibers`` is a sequence of (n_node, 3) direction fields, one per family.
    Returns ``(max |x - x_target|, x, history)``.
    """
    from .kinematics import (convect_directions, deformation_gradients,
                             nodal_forces_from_stress, stress_from_gp_directions)
    from .material import fiber_cauchy_stress

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    sig = fiber_cauchy_stress(p) if sigma is None else sigma
    # one homeostatic stress per family: the myocardium of Gebauer et al.
    # (2023) mixes myocytes and collagen, which sit at different deposition
    # stretches and so carry different stresses
    sigs = ([float(sig)] * len(fibers) if np.ndim(sig) == 0
            else [float(v) for v in sig])
    if len(sigs) != len(fibers):
        raise ValueError(f"{len(sigs)} homeostatic stresses for "
                         f"{len(fibers)} fibre families")

    x = np.asarray(X, dtype=float).copy()
    history: list[float] = []
    for it in range(1, max_iter + 1):
        F = deformation_gradients(X, x, model.elements, model.elem_type)
        S = stress_from_gp_directions(
            [(sg, convect_directions(f, F, model.elements, model.elem_type))
             for sg, f in zip(sigs, fibers)])
        forces = nodal_forces_from_stress(x, model.elements, model.elem_type, S)

        feb = write_elastin_feb(workdir / f"equil_{it:03d}.feb", model, p,
                                p.pressure, coords=X, nodal_forces=forces,
                                n_steps=n_steps, **feb_kw)
        run_febio(feb)
        x_new = read_node_log(workdir / f"equil_{it:03d}_pos.txt", model.n_node)

        move = float(np.abs(x_new - x).max())
        x = x_new
        r = float(np.abs(x - x_target).max())
        history.append(r)
        if verbose:
            print(f"    equil {it:3d}:  moved {move:.4e} mm   "
                  f"residual {r:.6e} mm")
        if move < tol:
            break
    else:
        # Stopping here is not a converged equilibrium, and the residual it
        # returns carries whatever the fixed point had left to move.  That
        # would show up in a threshold ladder as a floor, and be read as a
        # property of the method rather than of this loop -- so say so.
        warnings.warn(
            f"equilibration stopped at the cap of {max_iter} iterations with "
            f"the configuration still moving {move:.3e} mm per step "
            f"(tol {tol:.1e}); the returned residual {r:.3e} mm is an upper "
            f"bound, not an equilibrium",
            RuntimeWarning, stacklevel=2)
    return float(np.abs(x - x_target).max()), x, history
