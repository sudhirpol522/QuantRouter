#!/usr/bin/env python3
"""Train the Phase-2 learned difficulty classifier.

Usage: python scripts/train_classifier.py --config configs/classifier.yaml
Equivalent to the installed `quantroute-train-classifier` console script.
"""

import sys

from quantroute.cli import train_classifier_main

if __name__ == "__main__":
    raise SystemExit(train_classifier_main(sys.argv[1:]))
