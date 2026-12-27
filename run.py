"""Command-line entry point for the HIPV reproducibility package.

No network access is required for the `verify`, `quick` and `figures` tasks.
Scripts run in a staging directory assembled from `src/`, `data/` and
`reference/`; regenerated figures are copied to `output/figures/`.
"""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
FIG = OUT / "figures"
RES = OUT / "results"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def integrity():
    sums = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for row in sums:
        if not row.strip():
            continue
        digest, rel = row.split("  ", 1)
        path = ROOT / rel
        if not path.is_file() or sha256(path) != digest:
            raise SystemExit("Missing or changed file: " + rel)
    print("Verified %d files." % len([r for r in sums if r.strip()]), flush=True)


def stage():
    work = OUT / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for p in sorted((ROOT / "src").glob("*.py")):
        shutil.copy2(p, work / p.name)
    for base in ("data", "reference"):
        for p in sorted((ROOT / base).rglob("*")):
            if p.is_file():
                dst = work / p.relative_to(ROOT / base)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
    return work


def run_scripts(names):
    work = stage()
    before = {}
    for p in work.rglob("*"):
        if p.is_file():
            before[p.relative_to(work).as_posix()] = sha256(p)
    env = dict(os.environ)
    env.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    generated = []
    for name in names:
        script = work / name
        if not script.is_file():
            raise SystemExit("Unknown script: " + name)
        print("Running", name, flush=True)
        subprocess.run([sys.executable, str(script)], cwd=str(work), env=env, check=True)
    for p in sorted(work.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(work).as_posix()
        if before.get(rel) == sha256(p):
            continue
        if p.suffix.lower() in (".png", ".pdf"):
            dst = FIG / p.relative_to(work)
        else:
            dst = RES / p.relative_to(work)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        generated.append(dst.relative_to(ROOT).as_posix())
    shutil.rmtree(work, ignore_errors=True)
    for rel in generated:
        print("Wrote", rel, flush=True)
    print("PASS:", ",".join(names), flush=True)


QUICK = ["hipv_linthr_fig.py", "hipv_pattern_fig.py", "hipv_prcc_r1r2_plot.py"]
FIGURES = QUICK + [
    "hipv_threshold_1d_surfaces.py",
    "au_thrmap_fig.py",
    "au_hipv_control_plots.py",
    "au_roc_fig.py",
    "au_cost_robust_fig.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="check archived files against SHA256SUMS")
    sub.add_parser("quick", help="run the fast cached-reference and linear checks")
    sub.add_parser("figures", help="run the offline figure scripts")
    p_script = sub.add_parser("script", help="run one script from src/ in a staged directory")
    p_script.add_argument("name", help="script filename in src/, e.g. hipv_linthr_fig.py")
    args = parser.parse_args()

    integrity()
    if args.command == "verify":
        return
    if args.command == "quick":
        run_scripts(QUICK)
    elif args.command == "figures":
        run_scripts(FIGURES)
    elif args.command == "script":
        run_scripts([args.name])


if __name__ == "__main__":
    main()
