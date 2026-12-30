"""Paper figures, drawn from the saved JSON/CSV/NPZ results in the journal style:
sans-serif (Arial-metric Liberation Sans), 8-10 pt lettering at final size, no titles inside the
illustrations, panels denoted by lowercase letters (a), (b), ..., the same size as the text block.
Output: ../../manuscript/figures/*.png (300 dpi)."""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "..", "manuscript", "figures")
os.makedirs(FIG, exist_ok=True)
W = 4.9  # width of the text block in inches (figures are drawn at final size)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Nimbus Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
COL = {"addjoint": "#1f77b4", "four": "#d95f02", "legacy": "#7f7f7f"}
LAB = {"addjoint": "ANTE-SG (add-vs-joint)", "four": "four-model score", "legacy": "original clipped test"}
J = lambda n: json.load(open(os.path.join(RES, n + ".json")))


def tag(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(name):
    plt.savefig(os.path.join(FIG, name)); plt.close()


# ---- Fig 1: interventional Type-I (R11) ---------------------------------------
z = np.load(os.path.join(RES, "r11_curves.npz"))
t = np.arange(1, len(z["null_wald_p"]) + 1)
fig, axs = plt.subplots(1, 2, figsize=(W, 2.5))
ax = axs[0]
for key, col, lab in (("null_wald", "#c0392b", "repeated Wald test"), ("null_e2", "#1f77b4", "ANTE e-process")):
    ax.plot(t, z[key + "_p"], color=col, label=lab)
    ax.fill_between(t, z[key + "_lo"], z[key + "_hi"], color=col, alpha=0.2, lw=0)
ax.axhline(0.05, color="k", ls=":", lw=0.8, label=r"$\alpha=0.05$")
ax.set_xscale("log"); ax.set_xlabel("observations $t$"); ax.set_ylabel("P(rejected by $t$)")
ax.legend(loc="upper left", frameon=False, handlelength=1.4); tag(ax, "a")
ax = axs[1]
for sc, ls in (("switch", "-"), ("drift", "--")):
    for key, col, lab in (("ep", "#2ca02c", "one-sided"), ("e2", "#1f77b4", "two-sided")):
        ax.plot(t, z[f"{sc}_{key}_p"], ls, color=col, label=f"{sc}, {lab}")
        ax.fill_between(t, z[f"{sc}_{key}_lo"], z[f"{sc}_{key}_hi"], color=col, alpha=0.12, lw=0)
ax.axhline(0.05, color="k", ls=":", lw=0.8)
ax.set_xscale("log"); ax.set_xlabel("observations $t$")
ax.legend(loc="upper left", frameon=False, handlelength=1.4, fontsize=7.5); tag(ax, "b", x=-0.2)
plt.tight_layout(w_pad=1.0); save("fig_interv_typeI.png")

# ---- Fig 2: stress tests (R1) ---------------------------------------------------
nulls = J("r1_stress_typeI")["nulls"]
fig, ax = plt.subplots(figsize=(W, 2.6))
for j, m in enumerate(["addjoint", "four", "legacy"]):
    x = np.arange(len(nulls)) + (j - 1) * 0.25
    y = [n["methods"][m]["rate"] for n in nulls]
    lo = [n["methods"][m]["rate"] - n["methods"][m]["lo"] for n in nulls]
    hi = [n["methods"][m]["hi"] - n["methods"][m]["rate"] for n in nulls]
    ax.errorbar(x, y, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], fmt="o", color=COL[m], label=LAB[m], capsize=1.5, lw=0.8)
ax.axhline(0.05, color="red", ls="--", lw=0.8)
ax.set_xticks(range(len(nulls))); ax.set_xticklabels([n["id"] for n in nulls])
ax.set_ylabel("false-rejection rate"); ax.set_xlabel("null scenario")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
save("fig_stress.png")

# ---- Fig 3: power and detection time (R10) ------------------------------------
rows = J("r10_power_sweep")["rows"]
c = np.array([r["c"] for r in rows])
fig, ax = plt.subplots(figsize=(W, 3.0))
ax2 = ax.twinx()
for key, lab, col in (("legacy", "original clipped test", "#7f7f7f"), ("v2", "ANTE-SG (add-vs-joint)", "#1f77b4")):
    pw = np.array([r[key]["power"] for r in rows]); lo = np.array([r[key]["lo"] for r in rows]); hi = np.array([r[key]["hi"] for r in rows])
    ax.plot(c, pw, "o-", color=col, label=f"power, {lab}")
    ax.fill_between(c, lo, hi, color=col, alpha=0.15, lw=0)
    med = np.array([r[key]["detect_time"]["median"] for r in rows], float)
    dlo = np.array([r[key]["detect_time"]["lo"] for r in rows], float); dhi = np.array([r[key]["detect_time"]["hi"] for r in rows], float)
    ax2.plot(c, med, "s--", color=col, ms=3, label=f"detection time, {lab}")
    ax2.fill_between(c, dlo, dhi, color=col, alpha=0.08, lw=0)
ax.set_xlabel("interaction coefficient $c$"); ax.set_ylabel("power"); ax2.set_ylabel("median detection time")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)
save("fig_power.png")

# ---- Fig 4: correlated sources (R2) ---------------------------------------------
cells = J("r2_correlated_sources")["cells"]
fig = plt.figure(figsize=(W, 4.6))
gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.32)
for k, dgp in enumerate(["null", "syn"]):
    ax = fig.add_subplot(gs[0, k])
    cs = [c_ for c_ in cells if c_["dgp"] == dgp]
    rho = [c_["methods"]["realised_corr_mean"] for c_ in cs]
    for m in ["addjoint", "four", "legacy"]:
        r = np.array([c_["methods"][m]["rate"] for c_ in cs])
        lo = np.array([c_["methods"][m]["lo"] for c_ in cs]); hi = np.array([c_["methods"][m]["hi"] for c_ in cs])
        ax.plot(rho, r, "o-", color=COL[m], label=LAB[m]); ax.fill_between(rho, lo, hi, color=COL[m], alpha=0.15, lw=0)
    ax.set_xlabel("correlation of the two sources"); ax.set_ylabel("false-rejection rate" if dgp == "null" else "power")
    if dgp == "null": ax.axhline(0.05, color="red", ls="--", lw=0.8)
    tag(ax, "ab"[k], x=-0.22)
ax = fig.add_subplot(gs[1, :])
for dgp, ls in (("null", "--"), ("syn", "-")):
    cs = [c_ for c_ in cells if c_["dgp"] == dgp]
    rho = [c_["methods"]["realised_corr_mean"] for c_ in cs]
    for m in ["addjoint", "four"]:
        ax.plot(rho, [c_["methods"][m]["mean_raw_score"] for c_ in cs], "o" + ls, color=COL[m],
                label=f"{LAB[m]}, {'additive' if dgp == 'null' else 'interaction'}")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("correlation of the two sources"); ax.set_ylabel("mean raw score"); ax.set_ylim(-5.0, 1.8)
ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=7.5); tag(ax, "c", x=-0.07)
h, l = fig.axes[0].get_legend_handles_labels()
fig.axes[0].legend(h, l, loc="upper left", frameon=False, fontsize=7.5, handlelength=1.3)
save("fig_corr.png")

# ---- Fig 5: semi-synthetic power (R6) -------------------------------------------
d = J("r6_semisynthetic_power")
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
for i, (ax, (k, v)) in enumerate(zip(axs, d["datasets"].items())):
    tab = v["table"]
    x = [t_["mean_share"] for t_ in tab]
    for key, lab, col in (("power_per_hyp_20", "single hypothesis", "#1f77b4"), ("power_fw_m660", "$m=660$", "#d95f02"),
                          ("power_fw_m4400", "$m=4400$", "#2ca02c")):
        y = np.array([t_[key]["rate"] for t_ in tab]); lo = np.array([t_[key]["lo"] for t_ in tab]); hi = np.array([t_[key]["hi"] for t_ in tab])
        ax.plot(x, y, "o-", label=lab, color=col); ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
    ax.axhline(0.8, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("variance share of the injected term"); tag(ax, "ab"[i], x=-0.2 if i else -0.22)
axs[0].set_ylabel("power"); axs[0].legend(frameon=False, loc="upper left", handlelength=1.3)
plt.tight_layout(w_pad=0.8); save("fig_semisyn.png")

# ---- Fig 6: financial scan (R5) ---------------------------------------------------
rows = []
for f in sorted(glob.glob(os.path.join(RES, "r5_scan_*_lag1.csv"))):
    df = pd.read_csv(f)
    rows.append((df.panel[0], df.target[0], df["addjoint_max_log10E"].clip(upper=15).values, len(df)))
order = {"etf16": 0, "stocks13": 1, "world6": 2, "hourly12": 3, "crypto10": 4}
tord = {"ret": 0, "vol": 1, "tail": 2}
rows.sort(key=lambda r: (order[r[0]], tord[r[1]]))
fig, ax = plt.subplots(figsize=(W, 3.1))
for i, (p, t_, v, m) in enumerate(rows):
    ax.boxplot([v], positions=[i], widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#cfe2f3", lw=0.6), medianprops=dict(color="k", lw=0.8),
               whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.plot(i, v.max(), "v", color="#c0392b", ms=3.5)
    ax.plot([i - 0.35, i + 0.35], [np.log10(m / 0.05)] * 2, color="k", ls=":", lw=1)
ax.axhline(np.log10(20), color="k", ls="--", lw=0.7)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"{p} {t_}" for p, t_, _, _ in rows], rotation=60, ha="right")
ax.set_ylabel(r"running maximum $\log_{10}E$"); ax.set_ylim(-0.3, 15.5)
save("fig_scan.png")

# ---- Fig 7: placebo calibration (R15, R15b) ----------------------------------------
sets = {}
for fn in ("r15_placebo_calibration", "r15b_placebo_calibration"):
    if os.path.exists(os.path.join(RES, fn + ".json")):
        sets.update(J(fn)["settings"])
if sets:
    n = len(sets); cols = 3; rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(W, 1.55 * rws), squeeze=False)
    qs = [5, 25, 50, 75, 95, 100]
    for i, (ax, (k, v)) in enumerate(zip(axs.ravel(), sets.items())):
        ax.plot(qs, v["real_log10max_quantiles"], "o-", color="#c0392b", label="real")
        ax.plot(qs, v["placebo_log10max_quantiles"], "s--", color="#1f77b4", label="placebo")
        ax.set_xticks([5, 50, 100]); tag(ax, "abcdefghijk"[i], x=-0.42 if i % cols == 0 else -0.3, y=1.0)
        if i // cols == rws - 1: ax.set_xlabel("quantile (%)")
        if i % cols == 0: ax.set_ylabel(r"$\log_{10}$ max $E$")
    axs[0, 0].legend(frameon=False, loc="upper left", handlelength=1.3)
    for ax in axs.ravel()[n:]: ax.axis("off")
    plt.tight_layout(w_pad=0.8, h_pad=0.8); save("fig_placebo.png")
    json.dump(list(sets.keys()), open(os.path.join(FIG, "fig_placebo_panels.json"), "w"))

# ---- Fig 8: crisis trajectories (R13) -----------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(W, 4.4))
WIN = {"2018": ("2018-01-25", "2018-04-30"), "2020": ("2020-02-15", "2020-06-30"), "2022": ("2022-01-01", "2022-10-31")}
for i, (ax, (panel, target)) in enumerate(zip(axs, (("stocks13", "vol"), ("etf16", "ret")))):
    f = os.path.join(RES, f"r13_curves_{panel}_{target}.npz")
    if not os.path.exists(f): continue
    q = np.load(f)
    dates = pd.to_datetime(q["dates"])
    ax.plot(dates, q["med"], color="#1f77b4", label="median")
    ax.plot(dates, q["p95"], color="#d95f02", label="95th percentile")
    ax.plot(dates, q["mx"], color="#c0392b", lw=0.8, label="maximum")
    ax.axhline(np.log10(20), color="k", ls="--", lw=0.7)
    ax.axhline(np.log10(int(q["nhyp"]) / 0.05), color="k", ls=":", lw=0.8)
    for a_, b_ in WIN.values(): ax.axvspan(pd.Timestamp(a_), pd.Timestamp(b_), color="grey", alpha=0.18, lw=0)
    ax.set_ylabel(r"$\log_{10}E_t$"); tag(ax, "ab"[i], x=-0.1)
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if i == 0: ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=7.5)
plt.tight_layout(h_pad=0.8); save("fig_traj.png")
print(sorted(os.listdir(FIG)))
