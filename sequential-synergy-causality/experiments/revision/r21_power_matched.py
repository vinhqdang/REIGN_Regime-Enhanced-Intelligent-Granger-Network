"""R21 (round 2, Reviewer 2 point 2.6). Variance-matched semi-synthetic power study.
Same 40 real triples per dataset as R6 (seed 0).  A lagged interaction beta*w(A)_{t-1}w(B)_{t-1}
is injected with beta chosen PER TRIPLE so that the injected term carries a fixed share s of the
variance of Y' (s in {0, 0.1, 0.2, 0.4}).  Three variants:
  default   : truncation c=3, feature winsorisation at +-5 (w = clip(z, -5, 5))
  relaxed   : truncation c=6, no winsorisation (w = z)
  gaussian  : the three real series are first replaced by their rank-Gaussian scores
              (light tails, same ranks and serial dependence pattern), then default settings.
Comparing default with relaxed at equal variance share isolates the robustness choices;
comparing default with gaussian isolates the tail effect."""
import os, sys, json
import numpy as np
from scipy.stats import norm, rankdata
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_master_scan import build_matrix, hypotheses
from ante_v2 import run_errors, bounded_score, normalise, bet_process, MODELS, predictable_standardise
from common import RES, rate_ci
from multiprocessing import Pool
np.seterr(all="ignore")
SHARES = [0.0, 0.1, 0.2, 0.4]
VARIANTS = {"default": (3.0, 5.0, False), "relaxed": (6.0, None, False), "gaussian": (3.0, 5.0, True)}
DATASETS = [("stocks13", "ret"), ("etf16", "vol")]
TH = {"p20": 20.0, "p660": 660 / 0.05, "p4400": 4400 / 0.05}


def gauss(x, warm=30):
    """Rank-Gaussian scores of the post-warm-up part (the warm-up rows stay 0)."""
    out = np.zeros(len(x))
    v = x[warm:]
    out[warm:] = norm.ppf(rankdata(v) / (len(v) + 1))
    return out


def run(args):
    share, var, zC, zA, zB, zS = args
    cap, fc, g = VARIANTS[var]
    if g:
        zC, zA, zB, zS = [gauss(v) for v in (zC, zA, zB, zS)]
    wa = zA if fc is None else np.clip(zA, -fc, fc)
    wb = zB if fc is None else np.clip(zB, -fc, fc)
    prod = np.zeros(len(zC)); prod[1:] = wa[:-1] * wb[:-1]
    if share > 0:
        beta = np.sqrt(share / (1 - share) * np.var(zC[30:]) / np.var(prod[30:]))
    else:
        beta = 0.0
    term = beta * prod
    Yp = zC + term
    real_share = float(np.var(term[30:]) / np.var(Yp[30:])) if share > 0 else 0.0
    Y = predictable_standardise(Yp, 30)
    pred, _ = run_errors(Y, zA, zB, [zS], 1, False, 0.995, 1e-2, fc)
    s, b = bounded_score(Y, pred, MODELS, "addjoint", cap)
    E, _ = bet_process(normalise(s, b), 0.9, 50, start=1)
    mx = float(E.max())
    return dict(share=share, var=var, real_share=real_share, **{k: bool(mx >= v) for k, v in TH.items()})


if __name__ == "__main__":
    out = {}
    with Pool(4) as pool:
        for panel, target in DATASETS:
            Z, cols, cond, _ = build_matrix(panel, target, "lag1")
            H = hypotheses(cols, cond)
            sel = np.sort(np.random.default_rng(0).choice(len(H), 40, replace=False))
            zS = Z[:, cols.index(cond)]
            jobs = []
            for i in sel:
                C, A, B = H[i]
                for share in SHARES:
                    for var in VARIANTS:
                        jobs.append((share, var, Z[:, cols.index(C)], Z[:, cols.index(A)], Z[:, cols.index(B)], zS))
            res = pool.map(run, jobs, chunksize=4)
            tab = {}
            for var in VARIANTS:
                for share in SHARES:
                    rr = [r for r in res if r["var"] == var and r["share"] == share]
                    tab[f"{var}_{share}"] = dict(variant=var, share=share,
                                                 mean_real_share=float(np.mean([r["real_share"] for r in rr])),
                                                 **{k: rate_ci([r[k] for r in rr]) for k in TH})
            out[f"{panel}_{target}"] = tab
            print(panel, target, "done", flush=True)
    json.dump(out, open(os.path.join(RES, "r21_power_matched.json"), "w"), indent=2)
    L = ["# R21: variance-matched semi-synthetic power (40 real triples per dataset)", "",
         "| dataset | variant | target share | realised share | P(E>=20) | P(E>=660/a) | P(E>=4400/a) |", "|---|---|---|---|---|---|---|"]
    for ds, tab in out.items():
        for k, v in tab.items():
            f = lambda key: f"{v[key]['rate']:.3f} [{v[key]['lo']:.2f},{v[key]['hi']:.2f}]"
            L.append(f"| {ds} | {v['variant']} | {v['share']} | {v['mean_real_share']:.3f} | {f('p20')} | {f('p660')} | {f('p4400')} |")
    open(os.path.join(RES, "r21_power_matched_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
