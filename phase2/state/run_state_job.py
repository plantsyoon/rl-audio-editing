# -*- coding: utf-8 -*-
"""REINFORCE job (algos/reinforce/run_job.py, unchanged) with a different state representation.
  python run_state_job.py --state TSC <run_job args...>
build_fold is wrapped so the featurizer is the common one (fit on outer_train) re-sliced/extended by StateFeat.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "algos", "reinforce")); sys.path.insert(0, HERE)

argv = sys.argv[1:]
k = argv.index("--state"); STATE = argv[k + 1]; del argv[k:k + 2]
sys.argv = [sys.argv[0]] + argv

import run_job  # noqa: E402
from rl.evaluate import build_fold as _bf  # noqa: E402
from statefeat import StateFeat, parse_state  # noqa: E402


def build_fold(tab, fold, arms, **kw):
    feat, R, r_max = _bf(tab, fold, arms, **kw)
    fit_idx = tab.idx(tab.split_ids("outer_train", fold))
    return StateFeat(feat, tab, fit_idx, parse_state(STATE)), R, r_max


run_job.build_fold = build_fold

if __name__ == "__main__":
    run_job.main()
