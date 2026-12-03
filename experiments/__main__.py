"""Run the experiment suite with `python -m experiments`."""

import sys

from main import main

if __name__ == "__main__":
    raise SystemExit(main(["experiments", *sys.argv[1:]], experiment_prog="python -m experiments"))
