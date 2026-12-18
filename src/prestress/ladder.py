"""Running a threshold ladder as three phases instead of one serial loop.

The AIM is a sequential fixed point -- iterate k+1 needs iterate k -- but the
equilibration that follows is not.  Each one starts from its own stored
configuration ``X_k`` and shares nothing with the others, so the ladder is

    phase "aim"      one job:   run the AIM once, store every iterate
    phase "equil"    an array:  one task per iterate, in parallel
    phase "collect"  one job:   merge the rows into summary.json

Run serially (``--phase all``) a heart ladder is one AIM plus eight
equilibrations back to back, about fifteen hours.  Fanned out it is one AIM
plus the *longest single* equilibration, about three.

The phases talk to each other through files, so they can be separate Slurm
jobs chained with ``--dependency``:

    jid=$(sbatch --parsable ... --wrap "... --phase aim")
    aid=$(sbatch --parsable --dependency=afterok:$jid --array=1-8 ...
                 --wrap "... --phase equil --iterate \\$SLURM_ARRAY_TASK_ID")
    sbatch --dependency=afterok:$aid ... --wrap "... --phase collect"
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PHASES = ("all", "aim", "equil", "collect")


def iterates_file(outdir: Path) -> Path:
    return Path(outdir) / "iterates.npz"


def rows_dir(outdir: Path) -> Path:
    return Path(outdir) / "rows"


def save_iterates(outdir: Path, configs, residual) -> Path:
    """Store every AIM iterate so the equilibrations can be farmed out."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p = iterates_file(outdir)
    # written beside and moved into place, so that a run killed while the
    # AIM checkpoints every iteration leaves the last complete file
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, residual=np.asarray(residual, float),
                        **{f"X{k:03d}": np.asarray(X, float)
                           for k, X in enumerate(configs, start=1)})
    tmp.replace(p)
    return p


def load_iterates(outdir: Path):
    """``(configs, residual)`` as written by :func:`save_iterates`."""
    p = iterates_file(outdir)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} not found -- run the 'aim' phase before 'equil'")
    z = np.load(p)
    res = z["residual"]
    keys = sorted(k for k in z.files if k.startswith("X"))
    return [z[k] for k in keys], [float(v) for v in res]


def write_row(outdir: Path, k: int, row: dict) -> Path:
    d = rows_dir(outdir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"it{k:03d}.json"
    p.write_text(json.dumps(row, indent=2))
    return p


def collect_rows(outdir: Path) -> list[dict]:
    """Merge the per-iterate rows into one ladder, ordered by iterate.

    Missing rows are simply absent: an array task that failed leaves a gap
    rather than a wrong answer, and the gap is visible in the summary.
    """
    d = rows_dir(outdir)
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("it*.json"))]
    rows.sort(key=lambda r: r["iteration"])
    (Path(outdir) / "summary.json").write_text(json.dumps(rows, indent=2))
    return rows


def selected_iterates(residual, max_stop_residual: float) -> list[int]:
    """1-based iterates worth equilibrating from, loosest first."""
    return [k for k, r in enumerate(residual, start=1)
            if r <= max_stop_residual]


def best_fit_rigid(A: np.ndarray, B: np.ndarray, w: np.ndarray | None = None):
    """Kabsch: the rotation and translation minimising ``|R A + t - B|``."""
    if w is None:
        w = np.ones(len(A), dtype=bool)
    a, b = A[w], B[w]
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def residual_metrics(x_img, x_eq, elements, elem_type,
                     mask: np.ndarray | None = None, chunk: int = 20000):
    """How far the equilibrated state really is from the imaged one.

    ``max |u|`` alone is a poor answer.  It mixes the body drifting as a
    whole -- which is not a prestressing error at all -- with the tissue
    sitting at the wrong stretch, and on a model held by springs rather than
    clamps those are very different things.  So this reports, alongside it:

    * ``max |u|`` with the best-fit rigid motion removed, and what share of
      the squared displacement that motion accounted for;
    * ``max |lambda - 1|`` between the imaged and equilibrated
      configurations, which no rigid motion can change and which is a strain
      rather than a length, so it does not scale with the model.

    ``mask`` restricts the judgement to the nodes that were actually
    prestressed; an element counts when all of its nodes are in it.
    """
    from .kinematics import deformation_gradients

    x_img = np.asarray(x_img, float)
    x_eq = np.asarray(x_eq, float)
    sel = np.ones(len(x_img), dtype=bool) if mask is None else np.asarray(mask)

    u = x_eq - x_img
    n = np.linalg.norm(u, axis=1)
    R, t = best_fit_rigid(x_img, x_eq, sel)
    nr = np.linalg.norm(x_eq - (x_img @ R.T + t), axis=1)
    ss = (n[sel] ** 2).sum()
    share = 0.0 if ss <= 0 else 1.0 - (nr[sel] ** 2).sum() / ss

    lam = []
    for a in range(0, len(elements), chunk):
        el = elements[a:a + chunk]
        F = deformation_gradients(x_img, x_eq, el, elem_type)
        s = np.linalg.svd(F.reshape(-1, 3, 3), compute_uv=False)
        lam.append(np.abs(s - 1.0).max(axis=1).reshape(len(el), -1).max(axis=1))
    lam = np.concatenate(lam)
    emask = (np.ones(len(elements), bool) if mask is None
             else sel[elements].all(axis=1))
    lam = lam[emask]

    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return dict(
        max_u=float(n[sel].max()),
        rms_u=float(np.sqrt((n[sel] ** 2).mean())),
        max_u_rigid_removed=float(nr[sel].max()),
        rigid_share=float(share),
        rigid_translation=float(np.linalg.norm(t)),
        rigid_rotation_deg=ang,
        max_stretch=float(lam.max()),
        p99_stretch=float(np.percentile(lam, 99)),
        median_stretch=float(np.median(lam)),
    )
