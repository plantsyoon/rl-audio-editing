# -*- coding: utf-8 -*-
"""Generate the fixed logged datasets D ONCE per (fold, coverage) with the known behaviour policy
pi_beta = (1-eps) rule_cascade + eps Uniform(A(s)).
  train: 20,000 transitions on inner_train clips   (the ONLY data the offline agents learn from)
  val  :  5,000 transitions on inner_val clips     (OPE-based selection study; never trained on)
  ot   :  5,000 transitions on outer_test clips    (OPE accuracy check only; never trained/selected on)
coverage 'wide' eps=0.5 (spec), 'narrow' eps=0.05 (extrapolation-error study [12 p.6-8]).
Usage: python gen_logs.py  (all folds, both coverages; skips existing files)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x6lib as L  # noqa: E402

COV = {"wide": 0.5, "narrow": 0.05}
SIZES = {"train": ("inner_train", 20000), "val": ("inner_val", 5000), "ot": ("outer_test", 5000)}


def main():
    tab = L.Table()
    out = os.path.join(L.HERE, "logs_data"); os.makedirs(out, exist_ok=True)
    for fold in range(5):
        ctx = L.Ctx(tab, fold)
        for cov, eps in COV.items():
            for part, (split, n) in SIZES.items():
                f = os.path.join(out, "f%d_%s_%s.npz" % (fold, cov, part))
                if os.path.exists(f):
                    continue
                t0 = time.time()
                seed = 20261127 + 100 * fold + 10 * list(COV).index(cov) + list(SIZES).index(part)
                D = L.generate_log(ctx, split, n, eps, seed)
                np.savez_compressed(f, **D, eps=eps, fold=fold, split=split, mu=ctx.mu, B=ctx.B)
                print("fold %d %-6s %-5s n=%d episodes=%d  mean G=%.4f  (%.1fs)" % (
                    fold, cov, part, len(D["a"]), D["ep"].max() + 1,
                    D["r"].sum() / (D["ep"].max() + 1), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
