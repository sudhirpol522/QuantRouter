#!/usr/bin/env python3
"""Run the Phase-0 profiling sweep (prompts x lanes -> records.jsonl).

Usage: python scripts/run_profiling.py --config configs/profiling.yaml
Equivalent to the installed `quantroute-profile` console script.
"""

import sys

from quantroute.cli import profile_main

if __name__ == "__main__":
    raise SystemExit(profile_main(sys.argv[1:]))
