"""Aggregate results across seeds and run significance tests -> summary.json"""
import json, glob
import numpy as np
from scipy import stats

spec = {}
for f in glob.glob("results_spectral_*.json"):
    spec.update({int(k): v for k, v in json.load(open(f)).items()})
SEEDS = sorted(spec)
ctrl = {"extrusion": {}}
for f in sorted(glob.glob("results_control_*.json")):
    d = json.load(open(f)); ctrl["extrusion"].update(d["extrusion"])
    if "conveyor" in d: ctrl["conveyor"] = d["conveyor"]
METHODS = ["PLS-DA", "SVM-RBF", "CNN", "Transformer", "CNN+GenAug", "CNN+PhysAug", "CNN+CORAL",
           "PL-TF", "PL-CNN", "PL-CNN -head", "PL-CNN -CORAL", "PL-CNN GenAug"]
DOMS = ["S", "T1", "T2", "T3", "T4"]
out = {"seeds": SEEDS, "id": {}, "tests": {}, "select": {}, "contam": {}}


def ms(a):
    a = np.asarray(a, float); return [float(a.mean()), float(a.std(ddof=1))]


for m in METHODS:
    out["id"][m] = {}
    for d in DOMS:
        for k in ["acc", "f1", "pvc_leak", "po_purity", "false_reject"]:
            out["id"][m][f"{d}_{k}"] = ms([spec[s]["res"][m][d][k] for s in SEEDS])
    out["id"][m]["train_s"] = ms([spec[s]["timing"][m] for s in SEEDS]) if m in spec[SEEDS[0]]["timing"] else None
for s in SEEDS:
    out["select"][s] = spec[s]["res"]["_select"]
for m in ["PL-CNN", "PL-TF"]:
    c = [spec[s]["res"]["_contam"][m] for s in SEEDS]
    out["contam"][m] = {k: ms([x[k] for x in c]) for k in c[0]}

# paired t-tests (seed level) and pooled McNemar on T3, Holm-corrected
def mcnemar(a, b, y):
    a, b, y = map(np.asarray, (a, b, y))
    ca, cb = a == y, b == y
    n01 = int(np.sum(ca & ~cb)); n10 = int(np.sum(~ca & cb))
    chi = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return float(stats.chi2.sf(chi, 1)), n01, n10


comps = ["CNN+PhysAug", "PLS-DA", "SVM-RBF", "PL-TF", "PL-CNN -CORAL"]
raw = []
for c in comps:
    for d in ["T3", "T4"]:
        x = [spec[s]["res"]["PL-CNN"][d]["acc"] for s in SEEDS]; y_ = [spec[s]["res"][c][d]["acc"] for s in SEEDS]
        t = stats.ttest_rel(x, y_)
        diff = np.array(x) - np.array(y_)
        ci = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        rec = dict(comp=c, dom=d, mean_diff=float(diff.mean()), ci95=float(ci), p_t=float(t.pvalue),
                   dz=float(diff.mean() / (diff.std(ddof=1) + 1e-12)))
        if d == "T3":
            A = np.concatenate([spec[s]["res"]["PL-CNN"]["T3_pred"] for s in SEEDS])
            B = np.concatenate([spec[s]["res"][c]["T3_pred"] for s in SEEDS])
            Y = np.concatenate([spec[s]["res"]["_y_T3"] for s in SEEDS])
            rec["p_mcnemar"], rec["n01"], rec["n10"] = mcnemar(A, B, Y)
        raw.append(rec)
# Holm on seed-level t-tests
ps = np.array([r["p_t"] for r in raw]); order = np.argsort(ps); m_ = len(ps)
adj = np.empty(m_); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m_ - rank) * ps[i])); adj[i] = run
for r, a in zip(raw, adj):
    r["p_holm"] = float(a)
out["tests"]["id"] = raw

# control
ex = ctrl["extrusion"]; ks = sorted(ex)
names = list(ex[ks[0]]["ctrl"].keys())
out["ctrl"] = {n: {k: ms([ex[s]["ctrl"][n][k] for s in ks]) for k in ex[ks[0]]["ctrl"][n]} for n in names}
out["soft"] = {k: ms([ex[s]["soft_rmse"][k] for s in ks]) for k in ex[ks[0]]["soft_rmse"]}
out["T_fixed"] = [ex[s]["T_fixed"] for s in ks]
out["rl_train_s"] = ms([ex[s]["train_time_s"] for s in ks])
ct = []
for base in ["MB-FB", "PI", "RL w/o FF", "RL w/o shield", "RL + MLP sensor", "RL + physics-only"]:
    for k in ["rmse_ln_eta", "violation", "energy"]:
        x = [ex[s]["ctrl"]["PolyLoop-RL"][k] for s in ks]; y_ = [ex[s]["ctrl"][base][k] for s in ks]
        t = stats.ttest_rel(x, y_)
        ct.append(dict(comp=base, metric=k, mean_diff=float(np.mean(np.subtract(x, y_))), p_t=float(t.pvalue)))
out["tests"]["ctrl"] = ct
e2e_names = list(ex[ks[0]]["e2e"].keys())
out["e2e"] = {n: {k: ms([ex[s]["e2e"][n][k] for s in ks]) for k in ex[ks[0]]["e2e"][n]} for n in e2e_names}
cv = ctrl["conveyor"]
out["conveyor"] = {cond: {p: {k: ms([r[k] for r in cv[cond][p]]) for k in cv[cond][p][0]} for p in cv[cond]}
                   for cond in cv}
json.dump(out, open("summary.json", "w"), indent=1)
print(json.dumps({m: [round(out["id"][m][f"{d}_acc"][0] * 100, 1) for d in DOMS] for m in METHODS}, indent=0))
for r in raw:
    print(r)
print(json.dumps({n: {k: round(v[0], 4) for k, v in out["ctrl"][n].items()} for n in names}, indent=0))
print(out["soft"])
print(json.dumps({n: {k: round(v[0], 4) for k, v in out["e2e"][n].items()} for n in e2e_names}, indent=0))
print(json.dumps({c: {p: {k: round(v[0], 3) for k, v in out["conveyor"][c][p].items()} for p in out["conveyor"][c]} for c in out["conveyor"]}, indent=0))
for r in ct:
    print(r)
