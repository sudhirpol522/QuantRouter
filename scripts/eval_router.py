#!/usr/bin/env python3
"""Evaluate the Phase-1 router: tau sweep + baselines -> Pareto curve, plot, summary.

Usage: python scripts/eval_router.py --config configs/router.yaml
Equivalent to the installed `quantroute-route-eval` console script.
"""

import sys

from quantroute.cli import route_eval_main

if __name__ == "__main__":
    raise SystemExit(route_eval_main(sys.argv[1:]))
