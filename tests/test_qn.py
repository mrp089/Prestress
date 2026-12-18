"""The quasi-Newton variants in ``run_aim``, on a map we know the spectrum of.

    python tests/test_qn.py

The 3D mouse-aorta AIM stalls on a mode whose ``dS/dX`` was measured at
-14.6 while other modes are mildly positive.  That spectrum is what defeats
a scalar relaxation, so the checks below build a synthetic solver with the
measured eigenvalues in it and ask which variant survives.  No FEBio, a
fraction of a second, and the answer does not depend on a mesh.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prestress.aim import _filter_columns, run_aim, run_jfnk

#: measured on the 3D mouse DTA (-14.6 at the stall, -6.8 at the seed) plus
#: the mildly positive modes the 2-DOF reduction shows.
SPECTRUM = np.array([-14.6, -6.8, 0.534, 0.080, 0.25, -2.0])


def _problem(spectrum=SPECTRUM, seed=0, nonlinear=0.0):
    """A solver whose Jacobian ``dS/dX`` has exactly ``spectrum``.

    ``x_target`` is the "imaged" configuration and ``X_star`` the reference
    that reproduces it, so the AIM's job is to find ``X_star`` knowing only
    that ``S(X_star) == x_target``.
    """
    rng = np.random.default_rng(seed)
    n = spectrum.size
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(spectrum) @ Q.T

    nodes = rng.standard_normal((n, 3))
    mesh = SimpleNamespace(nodes=nodes, n_node=n)
    X_star = nodes + 0.05 * rng.standard_normal((n, 3))

    def solve(X, k):
        e = X - X_star
        y = A @ e                       # acts down the node axis
        if nonlinear:
            y = y + nonlinear * np.sign(y) * y ** 2
        return nodes + y

    return mesh, solve, X_star


def _run(**kw):
    mesh, solve, X_star = _problem(**kw.pop("problem", {}))
    kw.setdefault("max_iter", 200)
    kw.setdefault("tol", 1e-10)
    kw.setdefault("verbose", False)
    kw.setdefault("X0", mesh.nodes.copy())
    r = run_aim(mesh, solve, **kw)
    return r, X_star


def test_scalar_relaxation_cannot_do_a_mixed_sign_spectrum():
    """No single beta, of either sign, converges this map.

    |1 - beta*lambda| < 1 needs beta*lambda in (0, 2), so beta has to share
    the sign of every eigenvalue at once.  With both signs present there is
    nothing to pick, which is the whole reason the 3D run needed more.
    """
    assert SPECTRUM.min() < 0 < SPECTRUM.max()
    for beta in (-1.0, -0.15, -0.07, 0.05, 0.1, 0.5, 1.0, 2.0):
        factors = np.abs(1.0 - beta * SPECTRUM)
        assert factors.max() > 1.0, f"beta={beta} would have converged"

    # and the iteration agrees with the algebra
    for beta in (-0.07, 0.1):
        res, _ = _run(beta0=beta, beta_min=beta, beta_max=beta, max_iter=40)
        assert not res.converged, f"beta={beta} converged, unexpectedly"


def test_multisecant_converges_where_the_scalar_cannot():
    """A stored window gets there; a single relaxation does not."""
    plain, _ = _run(beta0=0.1, max_iter=60)
    assert not plain.converged

    res, X_star = _run(beta0=0.1, anderson=6, qn="iqn-ils", max_iter=60)
    assert res.converged
    assert np.abs(res.X - X_star).max() < 1e-8


def test_iqn_ils_does_not_care_how_beta_was_chosen():
    """omega = 1 takes beta out of the part of the step that matters.

    Anderson relaxes the unexplained residual by the current step, so its
    convergence still rides on the beta policy -- and the policy it fails
    under is the shipped default, Aitken clipped to [0.05, 2].  IQN-ILS
    takes that residual whole and converges in the same 11 iterations
    whatever beta does.  This is the practical argument for the variant,
    and it is the opposite of a free lunch: see the caveat in run_aim's
    docstring about what omega = 1 does to a strongly negative mode.
    """
    policies = (
        {},                                                 # Aitken, clipped
        dict(beta_min=0.1, beta_max=0.1),                   # pinned small
        dict(beta0=1.0, beta_min=1.0, beta_max=1.0),        # pinned one
        dict(beta_min=-10.0, beta_max=10.0),                # Aitken, free
    )
    counts = []
    for kw in policies:
        kw = dict(kw)
        res, _ = _run(beta0=kw.pop("beta0", 0.1), anderson=6, qn="iqn-ils",
                      max_iter=60, **kw)
        assert res.converged, kw
        counts.append(res.iterations)
    assert max(counts) - min(counts) <= 1, counts

    # Anderson under the shipped default is the row that does not make it
    slow, _ = _run(beta0=0.1, anderson=6, qn="anderson", max_iter=60)
    assert not slow.converged


def test_the_two_branches_agree_when_the_relaxation_is_one():
    """An implementation check, not a claim that IQN-ILS has a knob.

    IQN-ILS carries no relaxation parameter; ``omega = 1`` is what the
    unrelaxed method looks like once it is embedded in the relaxed family
    so both can share a code path.  Pinning beta to 1 makes the two
    branches arithmetically identical, so their iterates must agree to
    round-off -- which is what makes the embedding safe to rely on.
    """
    a, _ = _run(beta0=1.0, beta_min=1.0, beta_max=1.0, anderson=6,
                qn="anderson", max_iter=40)
    b, _ = _run(beta0=1.0, beta_min=1.0, beta_max=1.0, anderson=6,
                qn="iqn-ils", max_iter=40)
    assert a.iterations == b.iterations
    assert np.allclose(np.array(a.residual), np.array(b.residual), rtol=1e-10)

    # and they genuinely part company once beta is free to be anything else
    c, _ = _run(beta0=0.1, beta_min=0.1, beta_max=0.1, anderson=6,
                qn="anderson", max_iter=40)
    d, _ = _run(beta0=0.1, beta_min=0.1, beta_max=0.1, anderson=6,
                qn="iqn-ils", max_iter=40)
    assert not np.allclose(np.array(c.residual[:5]),
                           np.array(d.residual[:5]), rtol=1e-6)


def test_filtering_drops_dependent_columns():
    rng = np.random.default_rng(3)
    V = rng.standard_normal((50, 4))
    V[:, 0] = V[:, 3] + 1e-14 * rng.standard_normal(50)   # oldest is redundant
    W = rng.standard_normal((50, 4))
    Vf, Wf = _filter_columns(V, W, 1e-8)
    assert Vf.shape[1] < 4
    assert Wf.shape[1] == Vf.shape[1]
    # an independent set is left alone
    Vg, _ = _filter_columns(rng.standard_normal((50, 4)), W, 1e-8)
    assert Vg.shape[1] == 4


def test_filtering_is_a_safety_net_not_a_fix_here():
    """Rank deficiency is already handled, so filtering only costs.

    With depth 12 on a six-mode map the stored differences cannot be
    independent.  In Degroote's formulation that is fatal -- the model is
    solved by QR, and a dependent column makes the coefficients blow up,
    which is why IQN-ILS carries the filtering step.  ``np.linalg.lstsq``
    solves by SVD and returns the minimum-norm solution instead, so the
    unfiltered run is fine and filtering, by discarding columns that were
    carrying information, is slower.  Worth knowing before reaching for it:
    it is insurance against a failure mode this implementation does not
    have.
    """
    plain, _ = _run(beta0=0.1, anderson=12, qn="iqn-ils", max_iter=60)
    assert plain.converged

    for filt in (1e-6, 1e-3):
        kept, _ = _run(beta0=0.1, anderson=12, qn="iqn-ils", qn_filter=filt,
                       max_iter=60)
        assert kept.converged, filt
        assert kept.iterations >= plain.iterations, filt


def test_scale_makes_two_sizes_read_alike():
    """The same problem at two sizes gives the same relative residual.

    This is the point of ``scale``: a cylinder, an aorta and a heart differ
    by two orders of magnitude in ``max|U|`` at identical accuracy, and an
    absolute ``tol`` therefore asks much more of the small one.
    """
    out = {}
    for size in (1.0, 100.0):
        mesh, solve, X_star = _problem()
        # rebind rather than scale in place: ``solve`` closes over the
        # original node array and keeps working in the original units
        mesh = SimpleNamespace(nodes=mesh.nodes * size, n_node=mesh.n_node)

        def scaled(X, k, _s=size, _solve=solve):
            return _solve(X / _s, k) * _s

        res = run_aim(mesh, scaled, beta0=0.1, anderson=6, qn="iqn-ils",
                      max_iter=40, tol=1e-9, verbose=False,
                      scale="prestretch", X0=mesh.nodes.copy())
        out[size] = res

    small, big = out[1.0], out[100.0]
    # absolute residuals are a hundred times apart ...
    ratio = big.residual[0] / small.residual[0]
    assert 50 < ratio < 200, ratio
    # ... and the scale-free ones are the same number
    assert np.allclose(big.residual_rel[:6], small.residual_rel[:6], rtol=1e-6)
    assert big.iterations == small.iterations


def test_absolute_residual_is_untouched_by_scale():
    """``residual`` stays mm whatever ``scale`` and ``norm`` are set to."""
    a, _ = _run(beta0=0.1, anderson=6, max_iter=30)
    b, _ = _run(beta0=0.1, anderson=6, max_iter=30, scale="geometry")
    assert np.allclose(a.residual[:5], b.residual[:5], rtol=1e-12)
    assert b.scale > 1.0 and a.scale == 1.0

    c, _ = _run(beta0=0.1, anderson=6, max_iter=30, norm="rms")
    assert np.allclose(a.residual[:5], c.residual[:5], rtol=1e-12)
    assert c.residual_rel[0] <= c.residual[0] + 1e-15


def test_rejects_nonsense():
    for kw in ({"qn": "newton"}, {"norm": "l1"}, {"scale": "wall"}):
        try:
            _run(max_iter=1, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} should have been rejected")


def _failing_problem(fail_at_iter, n_fail, **kw):
    """The synthetic problem, but ``solve`` refuses the first ``n_fail``
    configurations offered at iteration ``fail_at_iter``, and records every
    configuration it was asked for."""
    mesh, solve, X_star = _problem(**kw)
    seen = []

    def recording(X, k):
        seen.append((k, X.copy()))
        if k == fail_at_iter and sum(1 for kk, _ in seen if kk == k) <= n_fail:
            raise RuntimeError("synthetic solve failure")
        return solve(X, k)

    return mesh, recording, X_star, seen


def test_backtracking_damps_the_step_it_proposed():
    """A failed solve halves the proposed step, keeping its direction.

    The old fallback rebuilt X from X_prev along -U_prev, discarding the
    multisecant correction on every failure -- which under iqn-ils also
    smuggled back a relaxation the method does not have.  Six of the
    forty iterations of the depth-24 3D run went through that path, so
    the direction has to be preserved for the run to be a test of the
    method at all.
    """
    mesh, solve, _, seen = _failing_problem(4, 2)
    run_aim(mesh, solve, beta0=0.1, anderson=6, qn="iqn-ils", max_iter=6,
            tol=1e-10, verbose=False, X0=mesh.nodes.copy())

    tries = [X for k, X in seen if k == 4]
    assert len(tries) == 3, len(tries)
    X_prev = [X for k, X in seen if k == 3][-1]
    full = tries[0] - X_prev
    for i, frac in enumerate((0.5, 0.25), start=1):
        got = tries[i] - X_prev
        assert np.allclose(got, frac * full, rtol=1e-12, atol=1e-15), i


def test_backtracking_is_unchanged_for_algorithm_1():
    """With no multisecant window the retry is the old formula exactly.

    Algorithm 1 proposes X_prev - step * U_prev, so damping that step and
    rebuilding it from U_prev give the same point.  This is what makes the
    fix safe for every existing cylinder, aorta and heart run.
    """
    mesh, solve, _, seen = _failing_problem(4, 2)
    res = run_aim(mesh, solve, beta0=0.3, anderson=0, max_iter=6,
                  tol=1e-10, verbose=False, X0=mesh.nodes.copy())

    tries = [X for k, X in seen if k == 4]
    X_prev = [X for k, X in seen if k == 3][-1]
    U_prev = res.displacements[2]
    for X_try in tries:
        d = (X_try - X_prev).ravel()
        u = U_prev.ravel()
        cos = float(d @ u / (np.linalg.norm(d) * np.linalg.norm(u)))
        assert cos < -0.999999, cos          # exactly antiparallel to U_prev


def test_backtracking_direction_differs_once_a_window_exists():
    """The multisecant retry is not along -U_prev, which is the whole point."""
    mesh, solve, _, seen = _failing_problem(5, 1)
    res = run_aim(mesh, solve, beta0=0.1, anderson=6, qn="iqn-ils",
                  max_iter=7, tol=1e-10, verbose=False, X0=mesh.nodes.copy())
    tries = [X for k, X in seen if k == 5]
    X_prev = [X for k, X in seen if k == 4][-1]
    d = (tries[0] - X_prev).ravel()
    u = res.displacements[3].ravel()
    cos = abs(float(d @ u / (np.linalg.norm(d) * np.linalg.norm(u))))
    assert cos < 0.99, cos


def test_jfnk_converges_on_the_mixed_sign_map():
    """What no scalar relaxation can do, and the window methods do slowly."""
    mesh, solve, X_star = _problem()
    res = run_jfnk(mesh, solve, max_iter=30, tol=1e-10, verbose=False,
                   scale=None, X0=mesh.nodes.copy())
    assert res.converged
    assert np.abs(res.X - X_star).max() < 1e-8
    assert res.solves > res.iterations        # many solves per outer step


def test_jfnk_reads_the_same_on_geometries_100x_apart():
    """The property the three examples need: one setting, any size.

    Anderson's absolute residual scales with the organ, so an absolute
    threshold asks far more of the mouse aorta than of the heart.  With
    scale="prestretch" JFNK should take the same path and land on the
    same relative residual whatever the units.
    """
    out = {}
    for size in (1.0, 100.0):
        mesh, solve, _ = _problem()
        big = SimpleNamespace(nodes=mesh.nodes * size, n_node=mesh.n_node)

        def scaled(X, k, _s=size, _solve=solve):
            return _solve(X / _s, k) * _s

        out[size] = run_jfnk(big, scaled, max_iter=30, tol=1e-8,
                             scale="prestretch", verbose=False,
                             X0=big.nodes.copy())
    a, b = out[1.0], out[100.0]
    assert a.converged and b.converged
    assert a.iterations == b.iterations
    assert a.solves == b.solves
    assert np.allclose(a.residual_rel, b.residual_rel, rtol=1e-6)
    # and the absolute residuals really are a hundred times apart
    assert 50 < b.residual[0] / a.residual[0] < 200


def test_jfnk_resets_when_the_newton_step_is_refused():
    """The last rung of the ladder has to fire, or a refusal is a stall.

    A plain damped step is what the old backtracking fallback was
    providing by accident, and removing it cost the depth-6 Anderson run
    45 per cent.  Here every configuration beyond a small ball is refused,
    so the Newton step is unplaceable and only the reset can move.
    """
    mesh, solve, X_star = _problem()
    target = mesh.nodes

    def picky(X, k):
        if np.abs(X - target).max() > 0.02:
            raise RuntimeError("no solvable step")
        return solve(X, k)

    res = run_jfnk(mesh, picky, max_iter=12, tol=1e-12, verbose=False,
                   scale=None, X0=target.copy())
    assert res.iterations > 1                 # it did not stall immediately
    assert res.residual[-1] < res.residual[0]
    assert any(abs(b) < 0.2 for b in res.beta if b == b)


def test_jfnk_rejects_nonsense():
    mesh, solve, _ = _problem()
    for kw in ({"norm": "l1"}, {"scale": "wall"}):
        try:
            run_jfnk(mesh, solve, max_iter=1, verbose=False, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} should have been rejected")


def test_aitken_first_follows_aitken_then_converges():
    """The first iterations are Aitken's, the end is the multisecant's."""
    K = 6
    plain, _ = _run(max_iter=K, tol=1e-30)
    mixed, X_star = _run(anderson=6, qn="iqn-ils", aitken_first=K)
    # identical while the window is empty: same steps, same residuals
    assert np.allclose(plain.residual, mixed.residual[:K], rtol=0, atol=0), \
        (plain.residual, mixed.residual[:K])
    # and the scalar alone cannot do this spectrum (see the first test)
    assert mixed.residual[-1] < 1e-10, mixed.residual[-1]
    assert np.abs(mixed.X - X_star).max() < 1e-8


def test_aitken_first_rejects_a_negative_count():
    mesh, solve, _ = _problem()
    try:
        run_aim(mesh, solve, aitken_first=-1, verbose=False)
    except ValueError:
        return
    raise AssertionError("aitken_first=-1 was accepted")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
