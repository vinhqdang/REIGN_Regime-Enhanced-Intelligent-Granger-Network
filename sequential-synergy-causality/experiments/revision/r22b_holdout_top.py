"""R22b: identify the hypotheses behind the holdout12 volatility (contemporaneous) family-wise rejection;
writes the per-hypothesis CSV of that family."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_master_scan as R5
from r22_holdout_panel import maxfin
from common import RES
from multiprocessing import Pool
np.seterr(all="ignore")


def one(a):
    Z, ci, ai, bi, si = a
    return maxfin(Z[:, ci], Z[:, ai], Z[:, bi], Z[:, si], 1, True)


if __name__ == "__main__":
    Z, cols, cond, idx = R5.build_matrix("holdout12", "vol", "contemp")
    H = R5.hypotheses(cols, cond); si = cols.index(cond)
    with Pool(2) as pool:
        r = pool.map(one, [(Z, cols.index(C), cols.index(A), cols.index(B), si) for C, A, B in H], chunksize=8)
    df = pd.DataFrame(H, columns=["C", "A", "B"])
    df["max_log10E"] = [np.log10(x[0]) for x in r]; df["final_log10E"] = [np.log10(x[1]) for x in r]
    df.sort_values("max_log10E", ascending=False).to_csv(os.path.join(RES, "r22b_holdout12_vol_contemp.csv"), index=False)
    print(df.sort_values("max_log10E", ascending=False).head(8).to_string())
