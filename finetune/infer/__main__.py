"""Use the existing inference CLI, with optional task adapters."""

import argparse
import sys

from finetune import _runtime  # noqa: F401

# isort: split

from infer import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    main(device=args.device)
