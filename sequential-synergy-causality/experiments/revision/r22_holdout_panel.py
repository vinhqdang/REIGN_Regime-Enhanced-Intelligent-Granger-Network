"""R22 (round 2, Reviewer 2 point 2.7). Holdout check on a panel of 12 daily assets never used in
earlier analyses or in choosing the tuning constants (EFA, EEM, IWM, VNQ, LQD, IEF, SLV, DBA, FXE,
FXY, XBI, SMH; conditioner SPY; Dec 2016 - Dec 2026).  Full families (660 hypotheses each) for
returns and volatility, lag 1 and contemporaneous, with the unchanged tuning constants, plus both
placebo designs on 150 random hypotheses per family."""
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
MODES = {"lag1": (1, False), "contemp": (1, True)}


def maxfin(Y, A, B, Zc, p, ct):
    pred, _ = run_errors(Y, A, B, cond=[Zc], p=p, contemp=ct, forget=TEST["forget"], ridge=TEST["ridge"],
                         feat_clip=TEST["feat_clip"])
    s, b = bounded_score(Y, pred, MODELS, "addjoint", cap=TEST["cap"])
    E, _ = bet_process(normalise(s, b), TEST["gamma"], TEST["warmup"], start=p)
    return float(E.max()), float(E[-1])


def one(args):
    Z, ci, ai, bi, si, p, ct, shift = args
    Y, A, B, Zc = Z[:, ci], Z[:, ai], Z[:, bi], Z[:, si]
    r = {"real": maxfin(Y, A, B, Zc, p, ct)}
    if shift:
        r["Yshift"] = maxfin(np.roll(Y, shift), A, B, Zc, p, ct)
        r["ABshift"] = maxfin(Y, np.roll(A, shift), np.roll(B, shift), Zc, p, ct)
    return r


if __name__ == "__main__":
    rng = np.random.default_rng(22)
    out = {}
    for target in ("ret", "vol"):
        for mode, (p, ct) in MODES.items():
            Z, cols, cond, idx = R5.build_matrix("holdout12", target, mode)
            si = cols.index(cond)
            H = R5.hypotheses(cols, cond)
            T = Z.shape[0]
            plac = set(rng.choice(len(H), 150, replace=False).tolist())
            jobs = [(Z, cols.index(C), cols.index(A), cols.index(B), si, p, ct,
                     int(rng.integers(252, T - 252)) if i in plac else 0) for i, (C, A, B) in enumerate(H)]
            with Pool(4) as pool:
                res = pool.map(one, jobs, chunksize=6)
            m = len(H)
            mx = np.array([r["real"][0] for r in res]); fin = np.array([r["real"][1] for r in res])
            row = dict(m=m, raw=rate_ci(mx >= 20), fw=int((mx >= m / 0.05).sum()),
                       max_log10E=float(np.log10(mx.max())), median_final_log10E=float(np.median(np.log10(fin))))
            for k in ("Yshift", "ABshift"):
                v = np.array([r[k][0] for r in res if k in r])
                row[f"placebo_{k}"] = rate_ci(v >= 20)
            out[f"holdout12_{target}_{mode}"] = row
            print(target, mode, row["raw"]["k"], row["fw"], row["placebo_Yshift"]["k"], row["placebo_ABshift"]["k"], flush=True)
    json.dump(out, open(os.path.join(RES, "r22_holdout_panel.json"), "w"), indent=2)
    L = ["# R22: holdout panel (12 assets never used before; unchanged tuning constants)", "",
         "| family | m | raw rejections | family-wise | max log10E | median final log10E | placebo Y-shift (150) | placebo AB-shift (150) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in out.items():
        L.append(f"| {k} | {v['m']} | {v['raw']['k']} | {v['fw']} | {v['max_log10E']:.2f} | {v['median_final_log10E']:.2f} | "
                 f"{v['placebo_Yshift']['k']}/150 | {v['placebo_ABshift']['k']}/150 |")
    open(os.path.join(RES, "r22_holdout_panel_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
