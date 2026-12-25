"""Launch preserved research scripts from an organised source tree."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_DIRS = (
    "core", "simulations/models", "simulations/experiments",
    "simulations/legacy", "simulations/figures",
    "fmri/preprocessing", "fmri/group_analysis", "fmri/figures", "examples",
)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", nargs="?", help="Script path relative to repository root")
    parser.add_argument("--list", action="store_true", help="List available source scripts")
    parser.add_argument("--cwd", default="outputs", help="Working directory (default: outputs)")
    args = parser.parse_args()
    scripts = {str(p.relative_to(ROOT).as_posix()): p
               for d in SOURCE_DIRS for p in (ROOT / d).glob("*.py")}
    if args.list:
        print("\n".join(sorted(scripts)))
        return 0
    if args.script not in scripts:
        parser.error("Choose a script listed by python run.py --list")
    env = os.environ.copy()
    paths = [str(ROOT / d) for d in SOURCE_DIRS]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    cwd = (ROOT / args.cwd).resolve()
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.call([sys.executable, str(scripts[args.script])], cwd=cwd, env=env)

if __name__ == "__main__":
    raise SystemExit(main())
