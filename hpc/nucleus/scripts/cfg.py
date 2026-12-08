"""Tiny config reader for the bash stage scripts:  python hpc/nucleus/scripts/cfg.py <dotted.key>  -> prints the value.

Lists are printed space-separated, booleans as true/false. Exit 1 if the key is missing.
CORNEA_TASK in the environment overrides `task` (e.g. sbatch --export=ALL,CORNEA_TASK=condition).
"""

import os
import sys
from pathlib import Path

import yaml

CFG = Path(os.environ.get("CORNEA_HPC_CONFIG", Path(__file__).resolve().parents[1] / "config" / "nucleus_experiment.yaml"))


def main() -> int:
    data = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    if os.environ.get("CORNEA_TASK"):
        data["task"] = os.environ["CORNEA_TASK"]
    node = data
    for part in sys.argv[1].split("."):
        if not isinstance(node, dict) or part not in node:
            print(f"missing config key: {sys.argv[1]}", file=sys.stderr)
            return 1
        node = node[part]
    if isinstance(node, list):
        print(" ".join(str(v) for v in node))
    elif isinstance(node, bool):
        print("true" if node else "false")
    else:
        print(node)
    return 0


if __name__ == "__main__":
    sys.exit(main())
