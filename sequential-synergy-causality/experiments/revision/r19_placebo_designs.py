"""R19 (round 2, Reviewer 2 points 2.2 and 2.3).
Two placebo designs on the same random hypotheses:
  'Yshift'  : the target Y is circularly shifted relative to (A, B, Z)  [design used so far]
  'ABshift' : the sources (A, B) are shifted jointly, (Y, Z) stay aligned
              -> keeps the Y-Z dependence, destroys only the A,B -> Y link.
Each design is run with the default base model and with an enriched base model
(HAR-type weekly and monthly means of Y and Z added to every forecaster).
Real (unshifted) data are run with both base models as well."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_master_scan as R5
from ante_v2 import run_errors, bounded_score, normalise, bet_process, MODELS
from common import RES, rate_ci
from multiprocessing import Pool
np.seterr(all="ignore")
TEST = R5.TEST
SETTINGS = [("etf16", "tail", "lag1"), ("stocks13", "tail", "lag1"), ("hourly12", "tail", "lag1"),
            ("crypto10", "ret", "lag1"), ("crypto10", "vol", "lag1"),
            ("etf16", "ret", "contemp"), ("stocks13", "vol", "contemp"), ("etf16", "vol", "lag1"),
            ("stocks13", "ret", "lag1")]
MODES = {"lag1": (1, False), "contemp": (1, True)}
NH = 150


def maxE(Y, A, B, Zc, p, ct, har):
    pred, _ = run_errors(Y, A, B, cond=[Zc], p=p, contemp=ct, forget=TEST["forget"], ridge=TEST["ridge"],
                         feat_clip=TEST["feat_clip"], har=har)
    s, b = bounded_score(Y, pred, MODELS, "addjoint", cap=TEST["cap"])
    E, _ = bet_process(normalise(s, b), TEST["gamma"], TEST["warmup"], start=p)
    return float(E.max())


def one(args):
    Z, cond_i, p, ct, ci, ai, bi, shift = args
    Y, A, B, Zc = Z[:, ci], Z[:, ai], Z[:, bi], Z[:, cond_i]
    out = {}
    for har in (False, True):
        k = "har" if har else "base"
        out[f"real_{k}"] = maxE(Y, A, B, Zc, p, ct, har)
        out[f"Yshift_{k}"] = maxE(np.roll(Y, shift), A, B, Zc, p, ct, har)
        out[f"ABshift_{k}"] = maxE(Y, np.roll(A, shift), np.roll(B, shift), Zc, p, ct, har)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(19)
    res = {}
    for panel, target, mode in SETTINGS:
        p, ct = MODES[mode]
        Z, cols, cond, idx = R5.build_matrix(panel, target, mode)
        cond_i = cols.index(cond)
        H = R5.hypotheses(cols, cond)
        T = Z.shape[0]
        sel = rng.choice(len(H), min(NH, len(H)), replace=False)
        jobs = [(Z, cond_i, p, ct, cols.index(H[i][0]), cols.index(H[i][1]), cols.index(H[i][2]),
                 int(rng.integers(252, T - 252))) for i in sel]
        with Pool(4) as pool:
            r = pool.map(one, jobs, chunksize=4)
        row = {}
        for key in r[0]:
            row[key] = rate_ci(np.array([x[key] for x in r]) >= 20)
        res[f"{panel}_{target}_{mode}"] = row
        print(panel, target, mode, {k: v["k"] for k, v in row.items()}, flush=True)
        json.dump(res, open(os.path.join(RES, "r19_placebo_designs.json"), "w"), indent=2)
    L = ["# R19: placebo designs (Y shifted vs (A,B) shifted jointly) and enriched (HAR) base model",
         "", f"{NH} random hypotheses per setting; raw rejection = running max E >= 20", "",
         "| setting | real base | Y-shift base | AB-shift base | real HAR | Y-shift HAR | AB-shift HAR |", "|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        f = lambda key: f"{v[key]['k']}/{v[key]['n']} ({v[key]['rate']:.3f})"
        L.append(f"| {k} | {f('real_base')} | {f('Yshift_base')} | {f('ABshift_base')} | {f('real_har')} | {f('Yshift_har')} | {f('ABshift_har')} |")
    open(os.path.join(RES, "r19_placebo_designs_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
