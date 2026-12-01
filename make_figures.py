"""Figs. 2-4 from results_spectral_*.json and results_control.json."""
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import conveyor_sim as C
import extrusion_sim as X

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
                     "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False})
spec = {}
for f in glob.glob("results_spectral_*.json"):
    spec.update({int(k): v for k, v in json.load(open(f)).items()})
ctrl = {"extrusion": {}}
for f in sorted(glob.glob("results_control_*.json")):
    d = json.load(open(f)); ctrl["extrusion"].update(d["extrusion"])
    if "conveyor" in d: ctrl["conveyor"] = d["conveyor"]
SEEDS = sorted(spec)
STY = {"PLS-DA": ("#9A9A9A", "s", "--"), "SVM-RBF": ("#6E6E6E", "^", "--"), "CNN": ("#B9B9B9", "v", ":"),
       "CNN+PhysAug": ("#D08C2E", "D", "-."), "PL-TF": ("#6FA3D4", "o", "-"), "PL-CNN": ("#1F3F73", "o", "-")}
LBL = {"PL-TF": "PolyLoop-ID (TF)", "PL-CNN": "PolyLoop-ID (CNN)"}

# ---------------- Fig. 2 ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.78), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.42))
sev = [0, .2, .4, .6, .8]
for k, (c, mk, ls) in STY.items():
    M = np.array([spec[s]["sev"][k] for s in SEEDS]) * 100
    a.errorbar(sev, M.mean(0), yerr=M.std(0), color=c, marker=mk, ms=2.8, lw=0.9, ls=ls, capsize=1.2,
               elinewidth=0.5, label=LBL.get(k, k))
a.set_xlabel("contamination severity $s$"); a.set_ylabel("accuracy (%)")
a.set_ylim(35, 101); a.set_xticks(sev)
a.legend(fontsize=5.2, loc="lower left", handlelength=2.0, labelspacing=0.2, borderaxespad=0.1)
a.set_title("(a)", fontsize=7, loc="left", pad=2)
cm = np.sum([np.array(spec[s]["cm"]["PL-CNN"]) for s in SEEDS], 0).astype(float)
cm = cm / cm.sum(1, keepdims=True)
im = b.imshow(cm, cmap="Blues", vmin=0, vmax=1)
lab = ["PE", "PP", "PET", "PS", "PVC", "OTH"]
b.set_xticks(range(6)); b.set_yticks(range(6)); b.set_xticklabels(lab, rotation=90, fontsize=5.6)
b.set_yticklabels(lab, fontsize=5.6)
for i in range(6):
    for j in range(6):
        if cm[i, j] >= 0.02:
            b.text(j, i, f"{cm[i, j]*100:.0f}", ha="center", va="center", fontsize=4.6,
                   color="white" if cm[i, j] > 0.55 else "black")
b.set_xlabel("predicted", labelpad=1); b.set_ylabel("true", labelpad=1)
b.set_title("(b) T3, PolyLoop-ID", fontsize=7, loc="left", pad=2)
for sp in ["top", "right"]:
    b.spines[sp].set_visible(True)
fig.subplots_adjust(left=0.12, right=0.985, bottom=0.27, top=0.9)
fig.savefig("fig2_identification.png", dpi=600)

# ---------------- Fig. 3 ----------------
ex = ctrl["extrusion"]
fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.7), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.38))
s0 = str(SEEDS[0])
tr = ex[s0]["traj"]; seg = np.array(ex[s0]["traj_seg"])
cols = {"Fixed (tuned)": ("#9A9A9A", ":"), "PI": ("#6E6E6E", "--"), "MB-FB": ("#D08C2E", "-."),
        "PolyLoop-RL": ("#1F3F73", "-")}
t = np.arange(X.STEPS)
a.axhspan(X.ETA_TARGET / 1.25, X.ETA_TARGET * 1.25, color="#E8EEF6", lw=0)
for k, (c, ls) in cols.items():
    a.plot(t, tr[k]["eta"], color=c, ls=ls, lw=1.0, label=k)
for sw in np.where(np.diff(seg) != 0)[0]:
    a.axvline(sw + 0.5, color="#444444", lw=0.4, ls=(0, (1, 2)))
a.set_xlabel("time (min)"); a.set_ylabel(r"die viscosity $\eta$ (Pa s)")
a.set_ylim(480, 900)
a.legend(fontsize=5.2, loc="upper right", labelspacing=0.15, handlelength=1.8, ncol=1)
a.set_title("(a)", fontsize=7, loc="left", pad=2)
names = ["Fixed (tuned)", "PI", "MB-FB", "RL w/o FF", "RL w/o shield", "PolyLoop-RL"]
short = ["Fixed", "PI", "MB-FB", "–FF", "–shield", "PolyLoop"]
R = np.array([[ex[s]["ctrl"][n]["rmse_ln_eta"] for s in ex] for n in names])
V = np.array([[ex[s]["ctrl"][n]["violation"] * 100 for s in ex] for n in names])
x = np.arange(len(names))
b.bar(x, R.mean(1), yerr=R.std(1), color=["#B9B9B9", "#8C8C8C", "#D08C2E", "#8FB3D9", "#8FB3D9", "#1F3F73"],
      width=0.62, capsize=1.2, error_kw=dict(elinewidth=0.5))
b.set_xticks(x); b.set_xticklabels(short, rotation=55, fontsize=5.6, ha="right")
b.set_ylabel(r"RMSE of $\ln\eta$")
E = np.array([[ex[s]["ctrl"][n]["energy"] for s in ex] for n in names])
b2 = b.twinx(); b2.errorbar(x, E.mean(1), yerr=E.std(1), fmt="o-", color="#B03A2E", ms=2.6, lw=0.8, elinewidth=0.5, capsize=1)
b2.set_ylim(0.120, 0.142)
b2.set_ylabel("energy (kWh/kg)", color="#B03A2E", fontsize=6.4); b2.tick_params(axis="y", colors="#B03A2E", labelsize=6)
b2.spines["right"].set_visible(True); b2.spines["top"].set_visible(False)
b.set_title("(b)", fontsize=7, loc="left", pad=2)
fig.subplots_adjust(left=0.135, right=0.875, bottom=0.27, top=0.9)
fig.savefig("fig3_control.png", dpi=600)

# ---------------- Fig. 4 ----------------
cv = ctrl["conveyor"]
fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.62), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.62))
m = C.inflow(np.random.default_rng(3))
pk = int(np.argmax(m)); lo, hi = pk - 160, pk + 260
tt = (np.arange(lo, hi) - pk) * C.DT / 60
a2 = a.twinx()
a2.fill_between(tt, 0, m[lo:hi] * 60, color="#E3E3E3", lw=0)
a2.set_ylabel("inflow (kg/min)", fontsize=6.4, color="#777777"); a2.tick_params(axis="y", labelsize=6, colors="#777777")
a2.spines["right"].set_visible(True); a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
for p, c, ls in [("threshold", "#6E6E6E", "--"), ("proportional", "#D08C2E", "-."), ("ff_vision", "#1F3F73", "-")]:
    Bt, Vt = C.run(m, p, np.random.default_rng(103), trace=True)
    a.plot(tt, Bt[lo:hi], color=c, ls=ls, lw=0.8, label={"threshold": "level on/off", "proportional": "level-prop.",
                                                          "ff_vision": "vision FF"}[p])
a.set_xlabel("time from storm peak (min)"); a.set_ylabel("jaw backlog $B$ (kg)")
a.legend(fontsize=5.0, loc="upper left", labelspacing=0.15, handlelength=1.8)
a.set_title("(a)", fontsize=7, loc="left", pad=2)
pols = [("always", "always-on", "#B9B9B9", "s"), ("threshold", "level on/off", "#6E6E6E", "^"),
        ("proportional", "level-prop.", "#D08C2E", "D"), ("ff_vision", "vision FF", "#1F3F73", "o")]
for key, lab_, c, mk in pols:
    for cond, fill in [("nominal", True), ("stress", False)]:
        cap = np.array([r["capture"] for r in cv[cond][key]]) * 100
        e = np.array([r["Wh_per_kg"] for r in cv[cond][key]])
        b.errorbar(e.mean(), 100 - cap.mean(), xerr=e.std(), yerr=cap.std(), fmt=mk, ms=3.2, color=c,
                   mfc=c if fill else "white", elinewidth=0.5, capsize=1.0, label=lab_ if fill else None)
b.set_xscale("log"); b.set_xlabel("energy (Wh per kg captured)"); b.set_ylabel("mass lost (%)")
b.legend(fontsize=5.0, loc="upper right", labelspacing=0.15, handletextpad=0.2)
b.set_title("(b)", fontsize=7, loc="left", pad=2)
fig.subplots_adjust(left=0.11, right=0.985, bottom=0.27, top=0.9)
fig.savefig("fig4_capture.png", dpi=600)
print("figures ok")
