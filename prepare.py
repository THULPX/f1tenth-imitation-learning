"""Fetch the exact upstream simulator and imitation-learning code."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream" / "f1tenth_il"
URL = "https://github.com/mlab-upenn/f1tenth_il.git"
REVISION = "1852432f56db6a7cb8419b3196b6656bc8b92820"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def verify_source(path):
    revision = git("-C", path, "rev-parse", "HEAD")
    if revision != REVISION:
        raise RuntimeError(f"Expected upstream {REVISION}, found {revision} at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    args = parser.parse_args()
    path = args.upstream.resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".source-", dir=path.parent) as directory:
            checkout = Path(directory) / "checkout"
            git("init", checkout)
            git("-C", checkout, "fetch", "--depth", "1", URL, REVISION)
            git("-C", checkout, "checkout", "--detach", "FETCH_HEAD")
            verify_source(checkout)
            checkout.rename(path)
    verify_source(path)
    print(path)


if __name__ == "__main__":
    main()
