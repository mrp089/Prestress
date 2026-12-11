"""Candidate iteration methods against the pathologies we measured.

EXPERIMENT, not production.  This picks the iteration the AIM should use
so that one set of flags serves the mouse aorta, the in vivo aorta and
the heart with nothing tuned per geometry.  Run it with

    PYTHONPATH=src python scripts/robust_methods.py


Four things make the 3D prestress map hard, all measured this session on
the mouse DTA, and a proxy has to carry all four or it will flatter a
method the way the last two proxies did:

  1. mixed-sign spectrum        -14.6, -6.8, +0.53, +0.08
  2. eigenvalues drift with X   -6.8 at the seed, -14.6 at the plateau
  3. bold steps are unsolvable  WRONG -- see MEASURED FAILURES below
  4. S is accurate to ~5e-7 mm  reproducible, but not to machine precision

and the three geometries differ in size by ~100x, so a method that needs
an absolute tolerance is already disqualified.

MEASURED FAILURES.  Pathology 3 as modelled here -- refuse any X further
than ``fail_at`` from the imaged mesh -- is now known to be wrong.  It is
kept only because the other three are worth running.  Reading the FEBio
logs of all six genuine failures in output/:

  * every configuration handed to FEBio was a valid mesh.  Zero inverted
    elements, and min|J| within one per cent of neighbours that solve.
  * the inversion happens inside FEBio's own Newton iteration: a trial
    step inverts ~1000 elements, the auto-stepper cuts dt by up to 21x,
    and after six retries it gives up.
  * failures sit anywhere in the load ramp, t = 0.13 to 0.99, so there is
    no one bad load level to avoid.
  * a node move of 1.0e-03 mm, 0.08 per cent of the geometry, is enough
    to flip a solve from working to failing.  Measured on three
    independent runs, which agree within 20 per cent on that figure.

So refusal does not correlate with how bold the outer step is, and no
outer strategy -- trust region, line search, damping -- can steer around
a set that thin.  It also explains why backtracking policy moved final
residuals so erratically: halving a step responds to something that was
never about step length.  The levers that remain are FEBio's own solver
settings (lstol 0.9, max_retries 6, max_ups 10) and treating a refusal
as noise rather than as information.

Consequence for the table below: the "tight failure region" case, the
one where JFNK shows no advantage over Anderson, is its least
trustworthy row.  Do not weight it.

WHAT HAPPENED IN 3D.  This proxy predicted three orders of magnitude
for JFNK.  Run on the mouse DTA it delivered none.  Against forward
solves, the only honest axis since JFNK spends 10-20 per outer step:

   solves   Anderson d6   Anderson d8          JFNK
        1     7.889e-03     7.889e-03     7.889e-03
        7     3.020e-03     1.043e-03     5.387e-03
       10     1.196e-03     1.665e-03     1.398e-03
       22     5.650e-04     2.503e-04     2.844e-04
       30     5.241e-04     2.145e-04             .
       36            --            --     2.628e-04
   best      4.273e-04     1.956e-04     2.628e-04

The hand-tuned depth-8 Anderson is still ahead at fewer solves.  This
is the fourth proxy built from this problem's own measurements to
confirm the hypothesis that built it, and MEASURED FAILURES above shows
why this one did: pathology 3 was measured wrong.

The run is still worth what it cost, for two reasons.

JFNK got within 35 per cent of the best hand-tuned Anderson with
nothing tuned at all -- no beta, no depth, default flags -- which is
the property that was actually being asked for.

And every method lands in the same band: 1.96e-4, 2.63e-4, 4.27e-4, a
factor of two apart from four very different iterations, while the
forward solve reproduces to 4.8e-7, five hundred times below.  JFNK
stopped because no step improved the residual -- ten Armijo backtracks
on the Newton direction and six signed damped steps, none downhill.
That is a local minimum of |U|, not a method out of ideas.

So the question is no longer which iteration to use.  It is whether
x_target lies in the range of S at all.

MEASURED, AND IT IS NOT THAT.  Built a 24-dimensional Krylov space of J
at the stalled configuration and watched the GMRES residual.  A range
deficiency shows up as a plateau: some part of U that no step removes,
however many directions are added.  There is no plateau.

   dim    1    4    8   12   16   20   24
   rel  0.99 0.95 0.87 0.78 0.73 0.56 0.49

Fitted log-linearly the last ten directions fall at -0.051 per
direction against -0.029 over all 24, so the reduction is accelerating,
not stopping.  U is reachable.  The hypothesis was wrong.

What it is instead is conditioning, and the numbers are unforgiving.
Extrapolating that rate:

   90 per cent of U removed    45 directions   1.5 h per Newton step
   99 per cent                 91 directions   3.0 h
   99.9 per cent              136 directions   4.5 h

at two minutes a solve.  And JFNK ran with kmax = 10, which buys a 21.8
per cent reduction -- a "Newton" step that leaves 78 per cent of the
residual in place.  That is why it stalled, and it is not a bug in the
globalisation: the step it was placing was barely a descent direction.
Anderson at depth 8 is building a rank-8 model of the same operator and
lands in the same place for the same reason.

So no outer iteration fixes this.  The spectrum has no clustering for a
Krylov method to exploit, and buying directions costs a forward solve
each.  The lever is a preconditioner -- something that approximates
dS/dX cheaply and analytically, which the thin-wall inverse already in
analytic_reference() is a candidate for.  Until there is one, the ~2e-4
mm band is what any method costing tens of solves will reach.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# --------------------------------------------------------------- problem ---
class Problem:
    def __init__(self, n=24, size=1.0, drift=True, fail_at=0.35,
                 noise=5e-7, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.size = n, size
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        self.Q = Q
        # the measured spectrum, padded out with benign modes
        base = [-14.6, -6.8, 0.534, 0.080, 0.25, -2.0, 1.4, -0.9]
        self.lam0 = np.array(base + list(rng.uniform(0.2, 1.2, n - len(base))))
        self.lam_far = self.lam0.copy()
        self.lam_far[0] = -6.8          # drifts to -14.6 as the residual falls
        self.drift = drift
        self.nodes = rng.standard_normal((n, 3)) * size
        self.X_star = self.nodes + 0.05 * size * rng.standard_normal((n, 3))
        self.fail_at = fail_at * size
        self.noise = noise * size
        self._noise_field = rng.standard_normal((n, 3))
        self.calls = 0

    def mesh(self):
        return SimpleNamespace(nodes=self.nodes.copy(), n_node=self.n)

    def _lam(self, e):
        if not self.drift:
            return self.lam0
        r = np.abs(e).max() / (8.0e-3 * self.size)
        t = float(np.clip(r, 0.0, 1.0))
        return self.lam0 + t * (self.lam_far - self.lam0)

    def solve(self, X, k=0):
        self.calls += 1
        e = X - self.X_star
        # FEBio refuses a reference that has been pushed too far from the
        # imaged configuration, not one far from the answer: it is the
        # boldness of the step that kills it, so bold methods must pay.
        if np.abs(X - self.nodes).max() > self.fail_at:
            raise RuntimeError("no solvable step")
        A = self.Q @ np.diag(self._lam(e)) @ self.Q.T
        y = A @ e
        if self.noise:
            # Deterministic and reproducible, accurate to self.noise, not
            # smooth, and never zero.  Two solves at the same X agree
            # exactly, as FEBio's do; at nearby X the error is unrelated.
            # A smooth model lets finite-difference matvecs converge
            # through the floor, and a quantised one lets the residual
            # reach exactly zero -- both flatter anything Newton-like.
            import zlib
            cell = np.round(X / (10.0 * self.noise)).astype(np.int64)
            h = np.random.default_rng(zlib.crc32(cell.tobytes()))
            y = y + self.noise * h.standard_normal(y.shape)
        return self.nodes + y


# --------------------------------------------------------------- methods ---
def _norm(U):
    return float(np.abs(U).max())


def run_anderson(p, depth=6, beta=0.1, max_iter=60, tol=1e-6, X0=None):
    """What the repo does today: multisecant, fixed relaxation."""
    from prestress.aim import run_aim
    mesh = p.mesh()
    r = run_aim(mesh, lambda X, k: p.solve(X, k), beta0=beta, beta_min=beta,
                beta_max=beta, anderson=depth, max_iter=max_iter, tol=tol,
                verbose=False, scale="prestretch",
                X0=p.nodes.copy() if X0 is None else X0)
    return r.converged, r.iterations, r.residual[-1], p.calls


def run_linesearch(p, depth=8, max_iter=60, tol=1e-6, X0=None,
                   trials=(1.0, 0.5, -0.5, -1.0, 0.25, -0.25, 0.1, -0.1)):
    """Multisecant direction, then a SIGNED line search on |U|.

    No relaxation to choose: the sign and the length are discovered by
    trying, which is the part that was being tuned per geometry.  A failed
    solve is just a trial that scores infinity.
    """
    X = p.nodes.copy() if X0 is None else X0.copy()
    target = p.nodes
    hX, hU = [], []
    scale = max(float(np.abs(target - X).max()), 1e-30)
    for k in range(1, max_iter + 1):
        try:
            U = p.solve(X, k) - target
        except RuntimeError:
            return False, k, np.inf, p.calls
        r = _norm(U)
        scale = max(float(np.abs(target - X).max()), 1e-30)
        if r / scale < tol:
            return True, k, r, p.calls
        hX.append(X.copy()); hU.append(U.copy())
        if len(hX) > depth + 1:
            hX.pop(0); hU.pop(0)

        if len(hU) > 1:
            dU = np.column_stack([(hU[i+1]-hU[i]).ravel() for i in range(len(hU)-1)])
            dX = np.column_stack([(hX[i+1]-hX[i]).ravel() for i in range(len(hX)-1)])
            g, *_ = np.linalg.lstsq(dU, U.ravel(), rcond=None)
            d = -(dX @ g).reshape(X.shape) - (U - (dU @ g).reshape(U.shape))
        else:
            d = -U

        best = None
        for t in trials:
            try:
                Ut = p.solve(X + t * d, k) - target
            except RuntimeError:
                continue
            if best is None or _norm(Ut) < best[1]:
                best = (t, _norm(Ut))
            if best[1] < r:                 # first improvement is enough
                break
        if best is None or best[1] >= r:
            return False, k, r, p.calls
        X = X + best[0] * d
    return False, max_iter, r, p.calls


def run_jfnk(p, max_iter=40, tol=1e-6, X0=None, kmax=20, eps=1e-4):
    """Jacobian-free Newton-Krylov: GMRES on J d = -U, FD matvecs.

    Rebuilds the operator at every outer step, so drift cannot make it
    stale, and GMRES does not care about the sign of the spectrum.  The
    forcing term is Eisenstat-Walker, so early steps buy few matvecs.
    """
    X = p.nodes.copy() if X0 is None else X0.copy()
    target = p.nodes
    eta = 0.1
    r_prev = None
    for k in range(1, max_iter + 1):
        try:
            U = p.solve(X, k) - target
        except RuntimeError:
            return False, k, np.inf, p.calls
        r = _norm(U)
        scale = max(float(np.abs(target - X).max()), 1e-30)
        if r / scale < tol:
            return True, k, r, p.calls
        if r_prev is not None:                       # Eisenstat-Walker
            eta = float(np.clip(0.9 * (r / r_prev) ** 2, 1e-4, 0.9))
        r_prev = r

        def matvec(v):
            h = eps * max(1.0, np.abs(X).max()) / max(np.abs(v).max(), 1e-30)
            try:
                Up = p.solve(X + h * v.reshape(X.shape), k) - target
            except RuntimeError:
                return None
            return ((Up - U) / h).ravel()

        # GMRES, built by hand so a failed matvec can stop it cleanly
        b = -U.ravel()
        bn = np.linalg.norm(b)
        Qb = [b / bn]
        H = np.zeros((kmax + 1, kmax))
        d = None
        for j in range(kmax):
            w = matvec(Qb[j])
            if w is None:
                break
            for i in range(j + 1):
                H[i, j] = Qb[i] @ w
                w = w - H[i, j] * Qb[i]
            H[j+1, j] = np.linalg.norm(w)
            if H[j+1, j] < 1e-14:
                j += 1
                break
            Qb.append(w / H[j+1, j])
            e1 = np.zeros(j + 2); e1[0] = bn
            y, *_ = np.linalg.lstsq(H[:j+2, :j+1], e1, rcond=None)
            res = np.linalg.norm(H[:j+2, :j+1] @ y - e1) / bn
            d = (np.column_stack(Qb[:j+1]) @ y).reshape(X.shape)
            if res < eta:
                break
        if d is None:
            return False, k, r, p.calls

        # Armijo backtracking on |U|, which also absorbs unsolvable trials
        t, ok = 1.0, False
        for _ in range(8):
            try:
                Ut = p.solve(X + t * d, k) - target
            except RuntimeError:
                t *= 0.5
                continue
            if _norm(Ut) < (1.0 - 1e-4 * t) * r:
                ok = True
                break
            t *= 0.5
        if not ok:
            return False, k, r, p.calls
        X = X + t * d
    return False, max_iter, r, p.calls


# ------------------------------------------------------------------ main ---
if __name__ == "__main__":
    cases = [
        ("cylinder-like, size 1",   dict(size=1.0)),
        ("aorta-like,    size 10",  dict(size=10.0)),
        ("heart-like,    size 100", dict(size=100.0)),
        ("no drift",                dict(size=1.0, drift=False)),
        ("tight failure region",    dict(size=1.0, fail_at=0.12)),
        ("noise-free",              dict(size=1.0, noise=0.0)),
    ]
    methods = [
        ("Anderson d6 b+0.1", lambda p: run_anderson(p, 6, 0.1)),
        ("Anderson d8 b-0.07", lambda p: run_anderson(p, 8, -0.07)),
        ("multisecant + line search", lambda p: run_linesearch(p)),
        ("JFNK", lambda p: run_jfnk(p)),
    ]
    print(f"{'case':26s} {'method':28s} {'conv':5s} {'iters':>5s} "
          f"{'solves':>7s} {'residual':>11s}")
    for name, kw in cases:
        for mname, fn in methods:
            p = Problem(**kw)
            try:
                conv, it, res, calls = fn(p)
            except Exception as exc:                       # noqa: BLE001
                conv, it, res, calls = False, -1, float('nan'), p.calls
                mname = f"{mname} [{type(exc).__name__}]"
            print(f"{name:26s} {mname:28s} {str(conv):5s} {it:5d} "
                  f"{calls:7d} {res:11.3e}")
        print()


def run_jfnk2(p, max_iter=40, tol=1e-6, X0=None, kmax=12, eps=1e-2):
    """JFNK with a globalisation ladder that cannot be refused into a stall.

    Three changes over run_jfnk, all aimed at the failure region:
      * a refused matvec shrinks the FD step rather than abandoning GMRES,
        and if it still fails the Krylov space built so far is used;
      * if Armijo cannot place the Newton step, a plain damped Sellier
        step is tried, signed -- the "reset" the depth-6 regression showed
        a plain step provides when a clever direction is stuck;
      * only an outer step where every one of those fails stops the run.
    """
    X = p.nodes.copy() if X0 is None else X0.copy()
    target = p.nodes
    eta, r_prev = 0.1, None
    for k in range(1, max_iter + 1):
        try:
            U = p.solve(X, k) - target
        except RuntimeError:
            return False, k, np.inf, p.calls
        r = _norm(U)
        scale = max(float(np.abs(target - X).max()), 1e-30)
        if r / scale < tol:
            return True, k, r, p.calls
        if r_prev is not None:
            eta = float(np.clip(0.9 * (r / r_prev) ** 2, 1e-4, 0.9))
        r_prev = r

        def matvec(v):
            base = eps * max(1.0, np.abs(X).max()) / max(np.abs(v).max(), 1e-30)
            for shrink in (1.0, 0.3, 0.1):
                h = base * shrink
                try:
                    Up = p.solve(X + h * v.reshape(X.shape), k) - target
                except RuntimeError:
                    continue
                return ((Up - U) / h).ravel()
            return None

        b = -U.ravel(); bn = np.linalg.norm(b)
        Qb = [b / bn]; H = np.zeros((kmax + 1, kmax)); d = None
        for j in range(kmax):
            w = matvec(Qb[j])
            if w is None:
                break
            for i in range(j + 1):
                H[i, j] = Qb[i] @ w
                w = w - H[i, j] * Qb[i]
            H[j+1, j] = np.linalg.norm(w)
            if H[j+1, j] < 1e-14:
                break
            Qb.append(w / H[j+1, j])
            e1 = np.zeros(j + 2); e1[0] = bn
            y, *_ = np.linalg.lstsq(H[:j+2, :j+1], e1, rcond=None)
            d = (np.column_stack(Qb[:j+1]) @ y).reshape(X.shape)
            if np.linalg.norm(H[:j+2, :j+1] @ y - e1) / bn < eta:
                break

        moved = False
        if d is not None:                       # Armijo on the Newton step
            t = 1.0
            for _ in range(10):
                try:
                    Ut = p.solve(X + t * d, k) - target
                except RuntimeError:
                    t *= 0.5; continue
                if _norm(Ut) < (1.0 - 1e-4 * t) * r:
                    X = X + t * d; moved = True; break
                t *= 0.5
        if not moved:                           # the reset
            for t in (-0.1, 0.1, -0.05, 0.05, -0.02, 0.02):
                try:
                    Ut = p.solve(X - t * U, k) - target
                except RuntimeError:
                    continue
                if _norm(Ut) < r:
                    X = X - t * U; moved = True; break
        if not moved:
            return False, k, r, p.calls
    return False, max_iter, r, p.calls


def run_jfnk3(p, max_iter=40, tol=1e-6, X0=None, kmax=12, eps=1e-2):
    """JFNK with a trust region instead of a pure line search.

    A line search reacts to a refused configuration after paying for it; a
    trust region stops proposing one.  The radius is carried in units of
    the prestretch displacement, so it is scale-free and needs no value
    chosen per geometry.
    """
    X = p.nodes.copy() if X0 is None else X0.copy()
    target = p.nodes
    eta, r_prev = 0.1, None
    delta = 0.3                      # fraction of |x_target - X|
    for k in range(1, max_iter + 1):
        try:
            U = p.solve(X, k) - target
        except RuntimeError:
            return False, k, np.inf, p.calls
        r = _norm(U)
        scale = max(float(np.abs(target - X).max()), 1e-30)
        if r / scale < tol:
            return True, k, r, p.calls
        if r_prev is not None:
            eta = float(np.clip(0.9 * (r / r_prev) ** 2, 1e-4, 0.9))
        r_prev = r

        geom = max(float(np.abs(X).max()), 1e-30)   # never zero, unlike scale

        def matvec(v):
            base = eps * geom / max(np.abs(v).max(), 1e-30)
            for shrink in (1.0, 0.3, 0.1):
                try:
                    Up = p.solve(X + base * shrink * v.reshape(X.shape), k) - target
                except RuntimeError:
                    continue
                return ((Up - U) / (base * shrink)).ravel()
            return None

        b = -U.ravel(); bn = np.linalg.norm(b)
        Qb = [b / bn]; H = np.zeros((kmax + 1, kmax)); d = None
        for j in range(kmax):
            w = matvec(Qb[j])
            if w is None:
                break
            for i in range(j + 1):
                H[i, j] = Qb[i] @ w
                w = w - H[i, j] * Qb[i]
            H[j+1, j] = np.linalg.norm(w)
            if H[j+1, j] < 1e-14:
                break
            Qb.append(w / H[j+1, j])
            e1 = np.zeros(j + 2); e1[0] = bn
            y, *_ = np.linalg.lstsq(H[:j+2, :j+1], e1, rcond=None)
            d = (np.column_stack(Qb[:j+1]) @ y).reshape(X.shape)
            if np.linalg.norm(H[:j+2, :j+1] @ y - e1) / bn < eta:
                break
        if d is None:
            d = -U

        moved = False
        for _ in range(8):
            # radius relative to the residual, not to |x_target - X|:
            # the latter is zero when the run starts on the imaged mesh
            cap = delta * r
            dn = float(np.abs(d).max())
            step = d * (cap / dn) if dn > cap else d
            try:
                Ut = p.solve(X + step, k) - target
            except RuntimeError:
                delta *= 0.5; continue
            if _norm(Ut) < r:
                X = X + step
                moved = True
                delta = min(delta * 2.0, 1.0) if dn <= cap else delta
                break
            delta *= 0.5
        if not moved:
            return False, k, r, p.calls
    return False, max_iter, r, p.calls
