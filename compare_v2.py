"""Train one DAgger seed and evaluate old/new checkpoints on two paired splits."""
import argparse
from pathlib import Path
import subprocess
import sys
from shutil import copyfile
from prepare import ROOT


def run_seed(seed):
    out = ROOT/"results/v2"
    for method in ("preview_dagger", "route_dagger"):
        folder = f"{method}-{seed}"
        opts = [sys.executable, "-u", str(ROOT/"run.py"), "--method", method, "--seed", str(seed)]
        target = out/folder
        target.mkdir(parents=True, exist_ok=True)
        if method == "route_dagger":
            copyfile(ROOT/"results/main"/folder/"policy.pt", target/"policy.pt")
            opts += ["--evaluate-only"]
        subprocess.run([*opts, "--output", str(out)], check=True)
        if method == "route_dagger" and (target/"eval.csv").read_bytes() != (ROOT/"results/main"/folder/"eval.csv").read_bytes():
            raise ValueError("Baseline replay differs from the original")
        extra = out/"extra"/folder
        extra.mkdir(parents=True, exist_ok=True)
        copyfile(target/"policy.pt", extra/"policy.pt")
        subprocess.run([*opts, "--output", str(extra.parent), "--evaluate-only",
                        "--episodes", "12", "--eval-seed", "9351"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0,1,2))
    args = parser.parse_args()
    for seed in (range(3) if args.seed is None else [args.seed]):
        run_seed(seed)
