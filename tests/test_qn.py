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

from prestress.aim import _filter_columns, run_aim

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


def test_iqn_ils_is_anderson_with_omega_one():
    """The two differ only in the relaxation on the unexplained residual.

    Pinning beta to 1 makes ``omega`` identical in both branches, so the
    iterates must agree to round-off.  That is the claim in the docstring,
    checked rather than asserted.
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


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
