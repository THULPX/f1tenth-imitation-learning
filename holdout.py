"""Fresh, paired evaluation: 16 starts per track with a new perturbation seed."""
import subprocess
import sys
from shutil import copyfile
from prepare import ROOT


def holdout(seed):
    root = ROOT/"results/v2"
    for method in ("route_dagger", "preview_dagger", "guarded_dagger"):
        name = f"{method}-{seed}"
        dst = root/"holdout"/name
        dst.mkdir(parents=True, exist_ok=True)
        copyfile(root/name/"policy.pt", dst/"policy.pt")
        subprocess.run([sys.executable, str(ROOT/"run.py"), "--method", method, "--seed", str(seed),
                        "--episodes", "16", "--eval-seed", "13117", "--evaluate-only",
                        "--output", str(dst.parent)], check=True)


if __name__ == "__main__":
    for seed in ([int(sys.argv[1])] if len(sys.argv)>1 else range(3)):
        holdout(seed)
