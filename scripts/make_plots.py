#!/usr/bin/env python3
"""Render the cost-vs-quality Pareto plot (pareto.png).

Usage: python scripts/make_plots.py --config configs/profiling.yaml
Equivalent to the installed `quantroute-plots` console script.
"""

import sys

from quantroute.cli import plots_main

if __name__ == "__main__":
    raise SystemExit(plots_main(sys.argv[1:]))
