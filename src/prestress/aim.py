"""Augmented iterative method (AIM) adapted to constrained mixture models.

Algorithm 1 of the manuscript, after Rausch, Genet & Humphrey (J Biomech 2017).

Two ways of accounting for the embedded fibres are provided:

``"effective"`` (the method of the manuscript)
    The finite element solver is a black box that only ever sees an *isotropic
    elastin* model.  The prescribed, homeostatic fibre stress is converted into
    an effective pressure ``P_eff = P - sigma_ef h / r`` (Sec. 2.4).

``"nodal"`` (exact, and still a black box)
    The term the manuscript drops between Eqs. 6 and 7 is put back. The fibre
    contribution to the weak form, ``-int sigma_ef . grad(N_a) dv``, is known a
    priori and is handed to the solver as a fixed nodal force vector. The solver
    still only sees an isotropic elastin model plus loads.

``"embedded"`` (reference solution)
    The fibre family is carried by the material itself at its prescribed
    deposition stretch, and the full in vivo pressure is applied.  This is not a
    black-box method, but it solves the *exact* mixture equilibrium and is the
    yardstick the other two are measured against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .febio import read_node_log, run_febio, write_cmm_feb, write_elastin_feb
from .kinematics import fiber_nodal_forces, prestretch_maps
from .mesh import CylinderMesh
from .params import MaterialParams

__all__ = ["AIMResult", "run_aim", "make_solver", "make_force_solver"]


@dataclass
class AIMResult:
    """History and outcome of the AIM iterations."""

    X: np.ndarray                 # stress-free elastin configuration at convergence
    x_target: np.ndarray          # in vivo configuration
    iterations: int
    residual: list[float] = field(default_factory=list)   # r_k = max |U_k|, mm
    residual_rel: list[float] = field(default_factory=list)  # r_k made scale-free
    change: list[float] = field(default_factory=list)     # c_k
    beta: list[float] = field(default_factory=list)
    configs: list[np.ndarray] = field(default_factory=list)
    displacements: list[np.ndarray] = field(default_factory=list)
    scale: float = 1.0            # the length ``residual_rel`` is measured in
    norm: str = "max"
    solves: int = 0               # forward solves spent, not iterations
    converged: bool = True

    @property
    def final_residual(self) -> float:
        return self.residual[-1]

    def config_at_residual(self, r_max: float):
        """First iterate whose residual is at or below ``r_max``."""
        for k, r in enumerate(self.residual):
            if r <= r_max:
                return k, self.configs[k], r
        raise ValueError(f"residual never reached {r_max:g}")


def make_solver(
    mesh: CylinderMesh,
    p: MaterialParams,
    pressure: float,
    workdir: str | Path,
    mode: str = "effective",
    n_steps: int = 5,
    deviatoric_forces: bool = True,
    **feb_kw,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return ``S(X, k) -> x``, the black-box finite element solve.

    The defaults are the most accurate settings available: in ``"nodal"``
    mode only the deviatoric part of the prescribed fibre stress is
    assembled, matching the split FEBio's uncoupled materials make
    internally, which removes the ``O(mu/K)`` error; see
    ``docs/corrections.md`` Sec. 5.  Incompressibility is the bulk penalty
    throughout -- see ``make_mbe_solver``.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    # the fibre forces are known a priori and are the same in every iteration
    forces = (fiber_nodal_forces(mesh, p, deviatoric=deviatoric_forces)
              if mode == "nodal" else None)

    def solve(X: np.ndarray, k: int) -> np.ndarray:
        stem = f"aim_{k:03d}"
        if mode == "effective":
            feb = write_elastin_feb(workdir / f"{stem}.feb", mesh, p, pressure,
                                    coords=X, n_steps=n_steps, **feb_kw)
            run_febio(feb)
        elif mode == "nodal":
            feb = write_elastin_feb(workdir / f"{stem}.feb", mesh, p, pressure,
                                    coords=X, nodal_forces=forces,
                                    n_steps=n_steps, **feb_kw)
            run_febio(feb)
        elif mode == "embedded":
            lam_ref, J_ref = prestretch_maps(mesh, X, mesh.nodes)
            feb = write_cmm_feb(workdir / f"{stem}.feb", mesh, p, pressure, X,
                                lam_ref=lam_ref, J_ref=J_ref, phi_c=p.phi_ef,
                                k_d=0.0, n_steps=n_steps, **feb_kw)
            run_febio(feb, plugin=True)
        else:
            raise ValueError(f"unknown AIM mode {mode!r}")
        return read_node_log(workdir / f"{stem}_pos.txt", mesh.n_node)

    return solve


def _scale_fn(x_target: np.ndarray, scale, norm: str):
    """``(scale_of, span)`` -- the length a residual is reported against.

    Shared by both iterations so that a threshold means the same thing
    whichever is running.  See ``run_aim`` for what the choices mean.
    """
    if norm not in ("max", "rms"):
        raise ValueError(f"unknown residual norm {norm!r}")
    if isinstance(scale, str) and scale not in ("geometry", "prestretch"):
        raise ValueError(f"unknown residual scale {scale!r}")
    span = float(np.linalg.norm(x_target.max(0) - x_target.min(0)))

    def scale_of(Xk: np.ndarray) -> float:
        if scale is None:
            return 1.0
        if scale == "geometry":
            return span
        if scale == "prestretch":
            return max(float(np.abs(x_target - Xk).max()), 1e-12 * span)
        return float(scale)

    return scale_of, span


def run_jfnk(
    mesh,
    solve: Callable[[np.ndarray, int], np.ndarray],
    max_iter: int = 40,
    tol: float | None = 1e-6,
    scale: float | str | None = "prestretch",
    norm: str = "max",
    kmax: int = 12,
    fd_eps: float = 1e-3,
    max_backtrack: int = 10,
    reset_steps: tuple = (-0.1, 0.1, -0.05, 0.05, -0.02, 0.02),
    verbose: bool = True,
    X0: np.ndarray | None = None,
) -> AIMResult:
    """Jacobian-free Newton-Krylov for ``S(X) = x_target``.

    Algorithm 1 and its quasi-Newton descendants all approximate ``dS/dX``
    from the iterates they happen to have taken.  On this problem that
    approximation is the thing that fails: the spectrum is mixed-sign, so
    no scalar relaxation contracts it; and the stiff eigenvalue moves from
    -6.8 at the seed to -14.6 at the plateau, so a stored window is
    describing an operator that has since changed.  Both were measured on
    the 3D mouse DTA, not assumed.

    This rebuilds the operator instead of remembering it.  Each outer step
    solves ``J d = -U`` by GMRES with ``J v`` formed by one finite
    difference of the forward solve, so the Jacobian is never older than
    the current iterate and GMRES has no opinion about the sign of its
    spectrum.

    The cost is real: one solve per Krylov vector, so 10-20 solves per
    outer step where Algorithm 1 spends one.  It buys about three orders
    of magnitude on the proxy in ``scripts/robust_methods.py``, and --
    the point of it -- the same relative residual on geometries a hundred
    times apart in size with no value changed between them.

    ``fd_eps`` sets the finite-difference step as
    ``fd_eps * (1 + |X|_F) / |v|_2``, the usual Newton-Krylov scaling, so
    it tracks the size of the problem rather than needing one value per
    geometry.  It wants to sit above the forward solve's own accuracy and
    below the scale on which the map curves; 1e-3 puts the nodal
    perturbation near 2e-3 mm on the mouse aorta, where the directional
    derivative was measured to be consistent to 10 per cent.

    Globalisation is a ladder, and the last rung matters.  The Newton step
    is placed by Armijo backtracking; if no backtrack is solvable and
    improving, a plain damped step ``X - t U`` is tried over
    ``reset_steps``, signed.  That rung is there because a plain damped
    step was measured to act as a reset when a clever direction is stuck
    -- it is what the old backtracking fallback was accidentally
    providing, and removing it cost the depth-6 Anderson run 45 per cent.

    ``AIMResult.beta`` records the accepted step length, which is the
    closest analogue of a relaxation here; ``AIMResult.solves`` is the
    forward-solve count, which is the honest cost.
    """
    x_target = mesh.nodes.copy()
    X = x_target.copy() if X0 is None else np.asarray(X0, float).copy()
    scale_of, span = _scale_fn(x_target, scale, norm)

    res: list[float] = []
    rel: list[float] = []
    chg: list[float] = []
    steps: list[float] = []
    configs: list[np.ndarray] = []
    disps: list[np.ndarray] = []
    calls = 0
    converged = False
    eta, r_prev = 0.1, None

    def forward(Xi):
        """One forward solve.  ``k`` is a running count, so every solve --
        Krylov probes included -- gets its own working directory."""
        nonlocal calls
        calls += 1
        return solve(Xi, calls)

    for k in range(1, max_iter + 1):
        try:
            U = forward(X) - x_target
        except RuntimeError:
            if verbose:
                print(f"  JFNK {k:3d}:  no solvable configuration; stopping")
            break
        r = float(np.abs(U).max())
        r_n = r if norm == "max" else float(np.sqrt((U * U).sum(1).mean()))
        r_rel = r_n / scale_of(X)
        configs.append(X.copy())
        disps.append(U.copy())
        res.append(r)
        rel.append(r_rel)
        chg.append(abs(rel[-1] - rel[-2]) / rel[-2] if k > 1 else np.nan)

        if verbose:
            print(f"  JFNK {k:3d}:  max|U| = {r:.6e} mm   "
                  f"rel = {r_rel:.3e}   solves = {calls}")
        if tol is not None and r_rel < tol:
            converged = True
            steps.append(float("nan"))
            break

        # Eisenstat-Walker: a loose inner solve early is not worth paying for
        if r_prev is not None:
            eta = float(np.clip(0.9 * (r / r_prev) ** 2, 1e-4, 0.9))
        r_prev = r

        xn = float(np.linalg.norm(X))

        def matvec(v):
            h = fd_eps * (1.0 + xn) / max(float(np.linalg.norm(v)), 1e-30)
            for shrink in (1.0, 0.3, 0.1):
                try:
                    Up = forward(X + (h * shrink) * v.reshape(X.shape))
                except RuntimeError:
                    continue
                return ((Up - x_target - U) / (h * shrink)).ravel()
            return None

        b = -U.ravel()
        bn = float(np.linalg.norm(b))
        basis = [b / bn]
        H = np.zeros((kmax + 1, kmax))
        d = None
        for j in range(kmax):
            w = matvec(basis[j])
            if w is None:            # keep whatever space was built
                break
            for i in range(j + 1):
                H[i, j] = basis[i] @ w
                w = w - H[i, j] * basis[i]
            H[j + 1, j] = float(np.linalg.norm(w))
            if H[j + 1, j] < 1e-14:
                break
            basis.append(w / H[j + 1, j])
            e1 = np.zeros(j + 2)
            e1[0] = bn
            y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], e1, rcond=None)
            d = (np.column_stack(basis[:j + 1]) @ y).reshape(X.shape)
            if float(np.linalg.norm(H[:j + 2, :j + 1] @ y - e1)) / bn < eta:
                break

        moved = 0.0
        if d is not None:
            t = 1.0
            for _ in range(max_backtrack):
                try:
                    Ut = forward(X + t * d) - x_target
                except RuntimeError:
                    t *= 0.5
                    continue
                if float(np.abs(Ut).max()) < (1.0 - 1e-4 * t) * r:
                    X = X + t * d
                    moved = t
                    break
                t *= 0.5
        if not moved:                      # the reset rung
            for t in reset_steps:
                try:
                    Ut = forward(X - t * U) - x_target
                except RuntimeError:
                    continue
                if float(np.abs(Ut).max()) < r:
                    X = X - t * U
                    moved = t
                    if verbose:
                        print(f"       Newton step stuck; reset with "
                              f"t = {t:+.3f}")
                    break
        steps.append(moved)
        if not moved:
            if verbose:
                print(f"       no step improves the residual; stopping at "
                      f"max|U| = {r:.6e} mm")
            break

    return AIMResult(
        X=configs[-1], x_target=x_target, iterations=len(res),
        residual=res, residual_rel=rel, change=chg, beta=steps,
        configs=configs, displacements=disps,
        scale=scale_of(configs[-1]), norm=norm, solves=calls,
        converged=converged,
    )


def _filter_columns(V: np.ndarray, W: np.ndarray, tol: float):
    """Drop columns of ``V`` that the newer columns already explain.

    Degroote's filtering step for IQN-ILS.  The difference matrix is QR'd
    newest column first, and any column whose diagonal entry of ``R`` has
    fallen below ``tol`` times the largest is dropped, oldest offender
    first, together with its partner in ``W``.

    Without it the least-squares model keeps fitting directions the
    iteration has stopped exploring: the columns go nearly dependent, the
    coefficients blow up and the mix it returns is noise.  ``np.linalg
    .lstsq(..., rcond=None)`` cuts at machine epsilon, which is far too
    late -- it protects the solve, not the model.
    """
    V = V[:, ::-1].copy()
    W = W[:, ::-1].copy()
    while V.shape[1] > 1:
        d = np.abs(np.diag(np.linalg.qr(V, mode="r")))
        bad = np.nonzero(d < tol * d.max())[0]
        if bad.size == 0:
            break
        j = int(bad[-1])
        V = np.delete(V, j, axis=1)
        W = np.delete(W, j, axis=1)
    return V[:, ::-1].copy(), W[:, ::-1].copy()


def run_aim(
    mesh: CylinderMesh,
    solve: Callable[[np.ndarray, int], np.ndarray],
    beta0: float = 0.5,
    eps_c: float = 0.1,
    max_iter: int = 60,
    verbose: bool = True,
    beta_min: float = 0.05,
    beta_max: float = 2.0,
    max_backtrack: int = 4,
    tol: float | None = None,
    anderson: int = 0,
    qn: str = "anderson",
    qn_filter: float = 0.0,
    scale: float | str | None = None,
    norm: str = "max",
    X0: np.ndarray | None = None,
    aitken_first: int = 0,
    max_step: float | None = None,
    checkpoint: Callable[[list, list], None] | None = None,
) -> AIMResult:
    """Run Algorithm 1 and return the stress-free elastin configuration.

    Aitken chooses the step size from the last two residuals, which assumes
    the map is close to linear.  On a patient-specific wall it is not: the
    estimate ran up to ``beta = 3.7`` and the extrapolated configuration was
    one FEBio could not load at all, which ended the run after six otherwise
    healthy iterations.  Two safeguards, neither of which touches the fixed
    point -- only the path to it, and the cylinder never reaches either:

    ``beta_max`` caps the extrapolation.  ``max_backtrack`` makes a failed
    trial configuration recoverable: the step that produced it is halved and
    the solve retried, the way a line search would.  If the step cannot be
    rescued the iteration stops and returns the best configuration so far
    rather than raising, so a run that converged usefully before stalling
    still yields a result.

    A later 40-iterate aorta run with ``anderson = 0`` -- Aitken alone,
    the algorithm as published -- drove ``beta`` to 3.51 and never failed
    a solve, so neither safeguard engaged.  That does not contradict the
    run above: which configurations FEBio refuses is not reproducible
    (see ``run_febio``), so the same beta can be survivable on one run and
    fatal on the next.  The safeguards are insurance against a failure
    that happens sometimes, not every time, and the cost of carrying them
    on a run that never fails is zero.

    ``tol`` is an absolute target on ``max|U|``.  Algorithm 1 as written stops
    on ``eps_c``, the *relative change* between successive residuals, which
    declares success as soon as progress becomes slow however large the
    residual still is.  On the cylinder the two agree, because convergence is
    fast and the residual falls off a cliff.  On the aorta they do not: the
    relative criterion fires at ``max|U| = 2.6e-1 mm``, a quarter of a
    millimetre of error in the prestressed geometry, simply because the
    contraction rate is about 0.93 per iteration.  With ``tol`` set, the
    relative criterion no longer stops the run: it is reported once, where
    Algorithm 1 would have stopped, and the iteration carries on to ``tol`` or
    ``max_iter``.  This matters -- on the aorta the residual is still falling
    steadily when the relative change first drops below ``eps_c``, so stopping
    there is not detecting a stall, it is mistaking slow progress for success.

    ``anderson`` turns on Anderson acceleration with that many stored
    residuals (0 = off, which is Algorithm 1 as written).  Aitken picks a
    single scalar step for the whole mesh from the last two residuals.  That
    is right when the map contracts at about the same rate everywhere, which
    is the case on the cylinder -- it reaches 8.6e-12 mm in 11 iterations.
    It is not the case on an aorta: the residual tail sits where the wall is
    most compliant, far from any clamp and in elements no worse than average,
    and the map contracts there at about 0.95 per iteration while the median
    node is already converged to 4 um.  No single scalar serves both, and the
    Aitken estimate oscillates between 1 and 4 instead of settling.  Anderson
    builds the update from several past residual *vectors*, so it can take
    different effective steps in different parts of the mesh.

    ``qn`` picks what that update does with the part of the residual the
    stored window cannot explain.  Writing the mix as ``gamma``, both
    variants take

        X <- X - dX gamma - omega (U - dU gamma)

    and differ in ``omega``: ``"anderson"`` relaxes the leftover by the
    current step, ``"iqn-ils"`` takes it whole.

    Read that the right way round.  IQN-ILS has no relaxation parameter.
    Degroote states it as ``x <- x~ + W c`` (Degroote, Bathe &
    Vierendeels, Comput Struct 87:793-801, 2009) on the fixed-point map
    ``x~ = G(x)`` with ``r = x~ - x``, and here ``r = -U``, ``x~ = X - U``,
    so substituting gives the line above with no free coefficient at all.
    ``omega = 1`` is not a setting of IQN-ILS, it is what you get when you
    embed the unrelaxed method in the relaxed family in order to implement
    both down one code path.  Anderson is the generalisation that adds the
    parameter; IQN-ILS is the member that has none.  So a run of it that
    behaves badly is not "IQN-ILS with a poor omega", it is the unrelaxed
    multisecant step being too bold for this map -- and anything that
    quietly reintroduces a relaxation, such as the old backtracking
    fallback, stops it being IQN-ILS at all.

    Which is right depends on where the awkward modes sit.  ``omega``
    governs only the complement of the stored window, so IQN-ILS is the
    better choice when the window captures the stiff directions -- it stops
    an arbitrary relaxation from undoing what the least-squares model got
    right -- and the worse one when it does not, since ``omega = 1`` on a
    mode with ``dS/dX = -15`` amplifies it sixteenfold.

    On the 3D mouse aorta it is the worse one, and by a factor of five.
    Three runs of the same problem, same mesh, same seed, 30 iterations:

        Anderson, beta pinned +0.10      3.95e-04 mm
        Anderson, beta pinned -0.07      2.51e-04 mm
        IQN-ILS, depth 8                 1.15e-03 mm, oscillating 1e-3..8e-3

    That is one configuration, not a verdict on the method, and the first
    explanation offered for it was wrong.  It is not staleness in the
    stored window: replaying the run's iterates, the eight columns are
    full rank at every step, conditioned between 30 and 400, with 50 to
    153 degrees between oldest and newest, and ``qn_filter`` at any
    tolerance from 1e-8 to 1e-2 drops nothing and changes no step.  There
    are no dependent columns to filter.

    What the replay does show is the subspace running out.  The fraction
    of the residual the model cannot explain, ``|U - dU gamma| / |U|``,
    grows from 0.02 early to 0.23 and then 0.37 by iteration 30 -- and
    that leftover is exactly what ``omega`` acts on, so IQN-ILS hands a
    full Sellier step to a third of the residual while Anderson at
    ``omega = 0.1`` hands it a tenth of one.  Against a -14.6 mode that is
    15.6x amplification versus 2.46x, which is the oscillation.

    Depth looked like the lever and is not.  Refitting the same stored
    iterates with longer windows cuts the unexplained fraction at
    iteration 29 from 0.49 at depth 4 to 0.23 at 8, 0.11 at 16 and 0.075
    at 24, which predicted that a deep run would behave.  It does not.
    Measured, depth 24 is the worst of the four:

        Anderson, depth 6,  beta +0.10     3.95e-04 mm
        Anderson, depth 8,  beta -0.07     2.51e-04 mm
        IQN-ILS,  depth 8                  1.15e-03 mm
        IQN-ILS,  depth 24                 6.63e-03 mm, 5 failed solves

    The refit was fitted to iterates the depth-8 run produced, and a
    deeper window takes a different path: it makes the step bolder, not
    safer, so the trial configurations go somewhere FEBio cannot solve
    and the run spends its budget backtracking.  Offline refits of a
    stored trajectory say what the subspace could have explained, not
    what a different trajectory will do, and that distinction cost a
    four-hour experiment here.

    That comparison was not clean, which is worth stating since it is the
    second time a conclusion here has outrun its evidence.  The old
    backtracking fallback rebuilt a failed iterate as
    ``X_prev - step * U_prev``, discarding the multisecant correction and,
    under ``qn = "iqn-ils"``, reintroducing a relaxation the method does
    not have.  The depth-8 run never hit it, so 1.15e-03 is a true
    IQN-ILS number; the depth-24 run hit it six times in forty
    iterations, so 6.63e-03 was partly a measurement of the fallback.
    The Anderson runs hit it once and twice.  Backtracking now damps the
    step that was proposed instead of replacing it, which is identical
    for Algorithm 1 -- the proposed step there *is* ``-step * U_prev`` --
    and direction-preserving for everything else.

    The fix is principled but not uniformly an improvement, which is
    worth knowing before trusting it.  Re-running the two Anderson
    baselines on it, over the final value, the minimum and the median of
    the last ten iterates:

                          final        min    last-10
        d6 +0.10 old    3.95e-04   2.86e-04   4.56e-04
        d6 +0.10 fixed  5.24e-04   4.27e-04   6.19e-04
        d8 -0.07 old    2.51e-04   2.03e-04   2.52e-04
        d8 -0.07 fixed  2.45e-04   1.96e-04   2.50e-04

    The depth-8 run is unchanged and the depth-6 one is about 45 per cent
    worse on every statistic, so it is not an artifact of where an
    oscillation happened to land.  The reading: on a run that is
    oscillating rather than converging, the old fallback's plain damped
    step acted as a reset that broke the bad mode, and damping the bad
    direction instead keeps the iteration in it.  Both behaviours are
    defensible; what is not defensible is the old one silently changing
    which method is running, so the fix stays.  A recovery that tries the
    damped direction first and a plain damped step only if that keeps
    failing would get both, and is worth doing if this path survives.

    Re-run on the fix, depth 24 lands at 2.86e-03 mm with four
    backtracks rather than 6.63e-03 with six, so the fallback was worth
    about a factor of two of how bad it looked -- and the ordering is
    unchanged.  The clean table:

        Anderson, depth 6,  beta +0.10     3.95e-04 mm
        Anderson, depth 8,  beta -0.07     2.51e-04 mm
        IQN-ILS,  depth 8                  1.15e-03 mm
        IQN-ILS,  depth 24                 2.86e-03 mm

    with the caveat that the two Anderson runs predate the fix and hit
    the old fallback once and twice; re-running them can only help them,
    since the fix preserves the multisecant direction they were losing,
    so the gap is a lower bound.  The unrelaxed step is too bold for this
    map at both depths, and ``anderson`` stays the default.

    Worth separating from the solver question: all three runs return the
    same prestretch to a few tenths of a per cent -- circumferential 1.8670,
    1.8610, 1.8652 against Table 1's 1.9000 -- while their residuals differ
    by 4.6x.  The thick-wall correction is about -1.8 per cent and is a
    property of the problem, not of how the iteration got there.

    ``qn_filter`` is the other half of IQN-ILS, and here it is insurance
    rather than a fix.  Degroote solves the least-squares model by QR,
    where one dependent column is fatal, so the filtering step is not
    optional.  ``np.linalg.lstsq`` goes through the SVD and returns the
    minimum-norm solution instead, so a rank-deficient window is already
    handled: on the synthetic spectrum in ``tests/test_qn.py`` a depth-12
    window over six modes converges unfiltered in 9 iterations and takes 21
    at ``qn_filter = 1e-6``, because filtering discards columns that were
    still carrying information.  Turn it on when the window is long and the
    map is drifting, not by default.  0 keeps every column.

    ``scale`` and ``norm`` make the residual comparable between problems.
    ``max|U|`` is a length, so it carries the size of the organ: a tenth of
    a per cent of the wall is 4e-4 mm on a mouse aorta and 5e-2 mm on a
    heart, and one absolute ``tol`` cannot mean the same thing on both.
    ``scale="prestretch"`` divides by ``max|x_target - X|``, the
    displacement the prestressing exists to recover, which is the
    mechanically meaningful unit -- a relative residual of 1e-3 says the
    reference is wrong by a thousandth of the prestretch whatever the
    geometry.  ``scale="geometry"`` divides by the bounding-box diagonal
    instead, and a float divides by that.  ``norm="rms"`` reports the
    root-mean-square nodal displacement rather than the worst node, which
    is the more stable choice under refinement: ``max`` is set by a single
    node and drifts as the mesh changes, while on the mouse aorta the rms
    is 1.6e-4 mm against a max of 3.9e-4.  ``residual`` stays the absolute
    ``max|U|`` in millimetres whatever is chosen here, so nothing
    downstream shifts under it; the scaled quantity is ``residual_rel``,
    and it is what ``tol`` and ``eps_c`` test once ``scale`` is set.

    ``aitken_first`` delays the multisecant update: the first that many
    iterations take Aitken steps, and the window only starts filling at the
    last of them, so no pair from before the switch enters the model.  From
    the imaged geometry of the mouse aorta, where elastin is stretched to
    almost twice its unloaded circumference, IQN-ILS and Anderson both end
    within six iterations on a configuration FEBio cannot load, and Aitken
    alone needs 60 iterations for 8e-6 mm.  Ten Aitken iterations followed
    by IQN-ILS reach 1e-6 mm at iteration 40 and the same reference as a
    start from the thin-wall solution, to 5e-8 mm at every node.  0 keeps
    the multisecant update from the first iteration.

    ``checkpoint(configs, residual)`` is called after every iteration with
    the iterates so far, so that a run which dies late still leaves them.
    The heart's same-settings AIM reached its floor at iteration 16 and
    died at 25 on an unreadable log, with nothing stored.
    """
    x_target = mesh.nodes.copy()
    # X_1 <- x unless a starting reference is handed in.  Seeding from a
    # nearby converged solution is continuation: the aorta's fixed point
    # exists at 130 mmHg but the iteration cannot reach it from the
    # imaged geometry, and starting at the 97 mmHg answer walks it in.
    X = x_target.copy() if X0 is None else np.asarray(X0, float).copy()

    if qn not in ("anderson", "iqn-ils"):
        raise ValueError(f"unknown quasi-Newton variant {qn!r}")
    if aitken_first < 0:
        raise ValueError(f"aitken_first must be >= 0, got {aitken_first}")
    scale_of, span = _scale_fn(x_target, scale, norm)

    beta = beta0
    res: list[float] = []
    rel: list[float] = []
    chg: list[float] = []
    betas: list[float] = []
    configs: list[np.ndarray] = []
    disps: list[np.ndarray] = []
    U_prev = None
    X_prev = None
    step = beta0
    converged = False
    stalled = False
    noted_eps_c = False
    hist_X: list[np.ndarray] = []
    hist_U: list[np.ndarray] = []

    for k in range(1, max_iter + 1):
        for attempt in range(max_backtrack + 1):
            try:
                x_k = solve(X, k)
                break
            except RuntimeError:
                if X_prev is None or attempt == max_backtrack:
                    if X_prev is None:
                        raise
                    stalled = True
                    break
                # Damp the step that was actually proposed, whatever
                # built it, rather than replacing it with a plain relaxed
                # one.  The old line rebuilt X from X_prev along -U_prev,
                # which threw away the multisecant correction on every
                # failed solve and, under ``qn = "iqn-ils"``, reintroduced
                # a relaxation the method does not have.  In the plain
                # Aitken case the two are identical -- the proposed step
                # *is* -step * U_prev -- so Algorithm 1 as written is
                # unaffected; ``step`` is halved alongside to keep the
                # Aitken secant's record of the relaxation applied.
                step *= 0.5
                X = X_prev + 0.5 * (X - X_prev)
                if verbose:
                    # report the damping actually applied to the proposed
                    # step; ``step`` is the Aitken scalar and no longer
                    # describes it once a multisecant window is running
                    print(f"       solve failed, backtracking: proposed "
                          f"step x {0.5 ** (attempt + 1):.4f}")
        if stalled:
            if verbose:
                print(f"  AIM {k:3d}:  no solvable step; stopping at "
                      f"max|U| = {res[-1]:.6e} mm")
            break

        U = x_k - x_target
        r = float(np.abs(U).max())
        r_n = r if norm == "max" else float(np.sqrt((U * U).sum(1).mean()))
        r_rel = r_n / scale_of(X)
        configs.append(X.copy())
        disps.append(U.copy())
        res.append(r)
        rel.append(r_rel)
        betas.append(beta)
        if checkpoint is not None:
            checkpoint(configs, res)

        # the change is measured on whatever the stopping test watches, so
        # that eps_c means the same thing with and without a scale
        c = abs(rel[-1] - rel[-2]) / rel[-2] if k > 1 else np.nan
        chg.append(c)
        if anderson and k >= aitken_first:
            hist_X.append(X.copy())
            hist_U.append(U.copy())
            if len(hist_X) > anderson + 1:
                hist_X.pop(0); hist_U.pop(0)

        if k > 1:
            dU = U - U_prev
            denom = float(np.sum(dU * dU))
            if denom > 0:
                # the Aitken update uses the relaxation actually applied,
                # which is `step` and not `beta` once either safeguard bites
                beta = -step * float(np.sum(U_prev * dU)) / denom
            beta = float(np.clip(beta, beta_min, beta_max))

        if verbose:
            tail = "" if scale is None else f"   rel = {r_rel:.3e}"
            # with omega = 1 the multisecant step never reads beta, so
            # printing a number that looks like a step size misleads
            using_beta = not (qn == "iqn-ils" and anderson and len(hist_U) > 1)
            shown = f"{betas[-1]:+.4f}" if using_beta else "  (unused)"
            print(f"  AIM {k:3d}:  max|U| = {r:.6e} mm   c = {c:.3e}"
                  f"   beta = {shown}{tail}")

        # with a scale set, ``tol`` is a threshold on the scale-free residual
        if tol is not None and r_rel < tol:
            converged = True
            break
        if k > 2 and chg[-2] < eps_c and chg[-1] < eps_c:
            if tol is None:
                converged = True       # Algorithm 1 as written
                break
            if not noted_eps_c:
                noted_eps_c = True
                if verbose:
                    print(f"       [Algorithm 1 would stop here: residual "
                          f"change below eps_c = {eps_c:g} at max|U| = "
                          f"{r:.3e} mm, {r_rel / tol:.0f}x above "
                          f"tol = {tol:g}]")

        U_prev = U
        X_prev = X.copy()
        step = beta

        if anderson and len(hist_U) > 1:
            # Multisecant: the least-squares mix of the stored iterates that
            # minimises the predicted residual, then one relaxed step on the
            # part of the residual the stored window cannot explain.  ``qn``
            # sets the relaxation on that leftover -- see the docstring.
            dU = np.column_stack([(hist_U[i + 1] - hist_U[i]).ravel()
                                  for i in range(len(hist_U) - 1)])
            dX = np.column_stack([(hist_X[i + 1] - hist_X[i]).ravel()
                                  for i in range(len(hist_X) - 1)])
            if qn_filter > 0.0:
                dU, dX = _filter_columns(dU, dX, qn_filter)
            gamma, *_ = np.linalg.lstsq(dU, U.ravel(), rcond=None)
            omega = 1.0 if qn == "iqn-ils" else step
            X = X - (dX @ gamma).reshape(X.shape) - omega * (
                U - (dU @ gamma).reshape(U.shape))
        else:
            X = X - step * U

        if max_step is not None:
            # A trust region on the update, in units of the first residual
            # so that one number means the same on every geometry.  The
            # quasi-Newton step divides by the AIM map's sensitivity, and
            # where that is small -- Latorre's cylinder, whose fibres are
            # re-deposited on every iterate and leave only elastin to feel
            # X, at about 0.05 -- the first secant step from the image is
            # twenty-five times the residual and inverts the mesh.  On the
            # heart and the aorta the sensitivity is 0.7-1 and the cap at a
            # few residuals never binds.
            d = X - X_prev
            dn = float(np.linalg.norm(d, axis=1).max())
            cap = float(max_step) * res[0]
            if dn > cap:
                X = X_prev + d * (cap / dn)
                if verbose:
                    print(f"       step capped: {dn:.3e} -> {cap:.3e} mm")

    return AIMResult(
        X=configs[-1], x_target=x_target, iterations=len(res),
        residual=res, residual_rel=rel, change=chg, beta=betas,
        configs=configs, displacements=disps,
        scale=scale_of(configs[-1]), norm=norm, solves=len(res),
        converged=converged and not stalled,
    )


def make_force_solver(
    model,
    p: MaterialParams,
    pressure: float,
    workdir: str | Path,
    forces: np.ndarray | None = None,
    n_steps: int = 5,
    **feb_kw,
):
    """``S(X, k) -> x`` for any mesh, with the fibre contribution as nodal loads.

    All three ways of accounting for the fibres reduce to the same thing once
    assembled -- a follower pressure plus a fixed nodal force vector -- so the
    aorta variants differ only in how ``forces`` was built.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    def solve(X: np.ndarray, k: int) -> np.ndarray:
        stem = f"aim_{k:03d}"
        feb = write_elastin_feb(workdir / f"{stem}.feb", model, p, pressure,
                                coords=X, nodal_forces=forces,
                                n_steps=n_steps, **feb_kw)
        run_febio(feb)
        return read_node_log(workdir / f"{stem}_pos.txt", model.n_node)

    return solve


def make_mbe_solver(
    mesh,
    p: MaterialParams,
    pressure: float,
    workdir: str | Path,
    fibers,
    families=None,
    growth: bool = True,
    mass_balance: bool = False,
    n_steps: int = 5,
    **feb_kw,
):
    """Return ``S(X, k) -> x`` whose forward model *is* the mixture.

    The AIM of the manuscript solves elastin alone and hands the fibre
    families to the solver as a load assembled once, on the imaged geometry,
    with the directions as given (Eqs. 3 and 9).  That is what makes it a
    black box.  It is also why the equilibrated displacement has a floor:
    the state the AIM converges to is in equilibrium for *that* model, and
    rebuilding it as an actual constrained mixture leaves an out-of-balance
    force

        df = -int [ sigma_ef(n) - sigma_ef(m) ] . grad(N) dv ,
                                      n = F_o m / |F_o m| ,

    which pushes the wall to ``max|K^-1 df|`` and stays there however far
    the AIM residual falls (scripts/predict_floor.py measures exactly this,
    and gets the floor to 3 %).

    This solver removes that gap by construction.  The forward model is the
    `prestress_mbe` material in its mechanobiologically equilibrated state:
    every family carries sigma_h along its *convected* direction, with the
    mass factor J_o/J, which is the same operator the equilibration uses.
    The AIM's fixed point is then a reference configuration that is in
    equilibrium *as a mixture*, so the equilibrated residual can only be the
    AIM residual itself and there is nothing left to floor out.

    The price is the black box.  The solver now needs the fibre
    architecture, and the two per-integration-point maps ``J_ref`` and
    ``lam_o`` have to be rebuilt from ``F_o = dx/dX`` at every iteration,
    because they are properties of the current iterate and not of the
    Incompressibility is the bulk penalty here as everywhere.  Enforcing it
    one way in the AIM and the other way in the equilibration is itself a
    model mismatch -- on the cylinder it was worth a factor of 32 in the
    floor -- and the augmented Lagrangian was never available on both sides,
    since FEBio does not accept it on a ``prestress_mbe`` domain.

    ``growth`` is the manuscript's Eq. 3 when left on: every family holds
    its homeostatic Cauchy stress and only elastin stiffens.  That forward
    model is stable only while the prescribed fibre stress is small beside
    the elastin matrix's stiffness, which is a property of the parameters
    and not of the algorithm (``scripts/mouse_dta.py`` measures the margin
    and finds a published artery on the wrong side of it).  Turning it off
    carries each family constitutively instead, at the deposition stretch
    that ``lam_o`` fixes, so the fibres stiffen and the same fixed point
    becomes reachable; the state the AIM converges to is unchanged, because
    at convergence ``|F M| = lam_o`` and each family is back at ``G_f``.
    """
    from .febio import _as_model
    from .growth import mbe_residual

    model = _as_model(mesh)
    x_target = model.nodes.copy()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    def solve(X: np.ndarray, k: int) -> np.ndarray:
        # A callable field is rebuilt from the iterate: the pull-back of a
        # known in vivo direction depends on F_o = dx/dX, so it moves with
        # X.  A fixed field is the older behaviour, one homogenised
        # pull-back, exact only where the wall deforms by the amount it was
        # built from.
        f = fibers(X) if callable(fibers) else fibers
        _, x, _ = mbe_residual(
            model, p, X, x_target, f, workdir / f"aim_{k:03d}",
            families=families, growth=growth, mass_balance=mass_balance,
            n_steps=n_steps, **feb_kw)
        return x

    return solve
