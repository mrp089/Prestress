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
    np.savez_compressed(p, residual=np.asarray(residual, float),
                        **{f"X{k:03d}": np.asarray(X, float)
                           for k, X in enumerate(configs, start=1)})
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
