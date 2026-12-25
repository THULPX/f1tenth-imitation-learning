"""Test the inference speed cap on the exact same preview network weights."""
from prepare import ROOT
import sys
from shutil import copyfile
import subprocess


def evaluate_guard(seed):
    root = ROOT/"results/v2"
    for dst, episodes, evaluation in ((root, 8, 7326), (root/"extra", 12, 9351)):
        folder = dst/f"guarded_dagger-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        copyfile(root/f"preview_dagger-{seed}/policy.pt", folder/"policy.pt")
        subprocess.run([sys.executable, str(ROOT/"run.py"), "--seed", str(seed),
                        "--method", "guarded_dagger", "--evaluate-only",
                        "--output", str(dst), "--episodes", str(episodes), "--eval-seed", str(evaluation)], check=True)


if __name__ == "__main__":
    for seed in ([int(sys.argv[1])] if len(sys.argv)>1 else range(3)):
        evaluate_guard(seed)
