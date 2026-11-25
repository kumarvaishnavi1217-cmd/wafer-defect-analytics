"""wafervision prepare | baseline | cnn | evaluate | report | all"""
from __future__ import annotations

import argparse

from . import pipeline


def main(argv=None):
    p = argparse.ArgumentParser(prog="wafervision", description=__doc__)
    p.add_argument("stage", choices=["prepare", "baseline", "cnn", "evaluate", "report", "all"])
    p.add_argument("--ensemble-size", type=int, default=pipeline.ENSEMBLE_SIZE)
    p.add_argument("--epochs", type=int, default=pipeline.CNN_EPOCHS)
    a = p.parse_args(argv)
    stages = ["prepare", "baseline", "cnn", "evaluate", "report"] if a.stage == "all" else [a.stage]
    for s in stages:
        if s == "prepare":
            pipeline.stage_prepare()
        elif s == "baseline":
            pipeline.stage_baseline()
        elif s == "cnn":
            pipeline.stage_cnn(a.ensemble_size, a.epochs)
        elif s == "evaluate":
            pipeline.stage_evaluate()
        elif s == "report":
            from .report import build_report
            build_report()


if __name__ == "__main__":
    main()
