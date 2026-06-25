#!/usr/bin/env python3
"""Aggregate records into the cost-quality table + per-prompt good-enough labels.

Usage: python scripts/build_table.py --config configs/profiling.yaml
Equivalent to the installed `quantroute-table` console script.
"""

import sys

from quantroute.cli import table_main

if __name__ == "__main__":
    raise SystemExit(table_main(sys.argv[1:]))
