"""Run a dataset, an attack, the five heterophilous graphs, or all 50 conditions."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8"))


def conditions(suite):
    """Yield each supported dataset, attack and ratio exactly once."""
    for dataset, settings in DATASETS.items():
        clean_only = settings.get("clean_only", False)
        selected = suite in ("all", dataset) or (suite == "heterophily" and clean_only)
        if selected or suite == "clean":
            yield dataset, "clean", None
        if clean_only:
            continue
        for attack in ("PGD", "PRBCD"):
            if selected or suite == attack:
                for ratio in (0.1, 0.2, 0.3, 0.4):
                    yield dataset, attack, ratio


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Additional options such as --seeds and --device are passed to evaluate.py.",
        allow_abbrev=False,
    )
    parser.add_argument("suite", choices=["all", "heterophily", *DATASETS, "clean", "PGD", "PRBCD"])
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running them"
    )
    args, extra = parser.parse_known_args()
    for option in extra:
        flag = option.partition("=")[0]
        if flag in {"--dataset", "--attack", "--ratio", "--output"}:
            parser.error(f"Use evaluate.py for a single evaluation with {flag}")

    for dataset, attack, ratio in conditions(args.suite):
        cmd = [sys.executable, str(ROOT / "evaluate.py"), "--dataset", dataset, "--attack", attack]
        if ratio is not None:
            cmd.extend(["--ratio", str(ratio)])
        cmd.extend(extra)
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
