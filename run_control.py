"""Experiments B and C: extrusion control (with sorter coupling) and conveyor control."""
import json, glob, sys, time
import numpy as np
import extrusion_sim as X
import conveyor_sim as C

SEEDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]


def load_spectral():
    out = {}
    for f in glob.glob("results_spectral_*.json"):
        out.update({int(k): v for k, v in json.load(open(f)).items()})
    return out


def routes_for(spec, seed):
    r = spec[seed]["res"]; y = r["_y_T3"]
    get = lambda m: X.route_matrix(r[m]["T3_pred"], r[m]["T3_rej"], y)
    return {"none": X.NO_SORT, "SVM-RBF": get("SVM-RBF"), "CNN+PhysAug": get("CNN+PhysAug"),
            "PolyLoop-ID": get("PL-CNN")}


def tune_fixed(batches):
    """Best single setpoint on the training batches (strong open-loop baseline)."""
    best, bT = 1e9, None
    for T in np.arange(190, 252, 2.0):
        errs = []
        for b in batches:
            for k in range(len(b["W"])):
                eta, *_ = X.plant(T, 50.0, b["W"][k], b["XI"][k]); errs.append(np.log(eta / X.ETA_TARGET) ** 2)
        if np.mean(errs) < best:
            best, bT = np.mean(errs), T
    return bT


def run_extrusion(spec):
    res = {}
    for seed in SEEDS:
        rng = np.random.default_rng(500 + seed)
        routes = routes_for(spec, seed)
        hist = X.historical_data(np.random.default_rng(700 + seed))
        sensors = {"phys+res": X.PhysicsSoftSensor().fit(hist),
                   "phys": X.PhysicsSoftSensor(residual=False),
                   "mlp": X.MLPSoftSensor(seed).fit(hist)}
        train = X.make_batches(rng, 60, routes["PolyLoop-ID"])
        test = X.make_batches(rng, 120, routes["PolyLoop-ID"])
        # soft-sensor accuracy on drain feed (held-out operating points)
        ss = {k: [] for k in sensors}
        for b in test[:40]:
            for k in range(len(b["W"])):
                T = rng.uniform(185, 250); N = rng.uniform(30, 70)
                eta, *_ = X.plant(T, N, b["W"][k], b["XI"][k])
                for n, s in sensors.items():
                    ss[n].append(s(T, N, b["W"][k], b["XI"][k]) - np.log(eta))
        r = {"soft_rmse": {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in ss.items()}}
        # fixed setpoint tuned on training batches (strong open-loop baseline)
        Tfix = tune_fixed(train)
        r["T_fixed"] = float(Tfix)
        ctrl_logs = {}
        ctrl_logs["Fixed (tuned)"] = [_fixed(b, Tfix, rng) for b in test]
        best = None
        for kp in [10.0, 20.0, 35.0, 50.0]:
            for ki in [2.0, 5.0, 10.0]:
                L = [X.simulate(b, "pi", None, (kp, ki, Tfix), rng=rng) for b in train]
                e = X.summarize(L)["rmse_ln_eta"]
                if best is None or e < best[0]:
                    best = (e, kp, ki)
        r["pi_gains"] = best[1:]
        ctrl_logs["PI"] = [X.simulate(b, "pi", None, (best[1], best[2], Tfix), rng=rng) for b in test]
        ctrl_logs["MB-FB"] = [X.simulate(b, "mbfb", sensors["phys+res"], rng=rng) for b in test]
        t0 = time.time()
        th, lam = X.train_policy(train, sensors["phys+res"], seed=seed)
        r["train_time_s"] = time.time() - t0
        ctrl_logs["PolyLoop-RL"] = [X.simulate(b, "rl", sensors["phys+res"], th, True, True, rng) for b in test]
        th_nf, _ = X.train_policy(train, sensors["phys+res"], seed=seed, use_ff=False)
        ctrl_logs["RL w/o FF"] = [X.simulate(b, "rl", sensors["phys+res"], th_nf, False, True, rng) for b in test]
        th_ns, _ = X.train_policy(train, sensors["phys+res"], seed=seed, use_shield=False, delta=1e9)
        ctrl_logs["RL w/o shield"] = [X.simulate(b, "rl", sensors["phys+res"], th_ns, True, False, rng) for b in test]
        th_m, _ = X.train_policy(train, sensors["mlp"], seed=seed)
        ctrl_logs["RL + MLP sensor"] = [X.simulate(b, "rl", sensors["mlp"], th_m, True, True, rng) for b in test]
        th_p, _ = X.train_policy(train, sensors["phys"], seed=seed)
        ctrl_logs["RL + physics-only"] = [X.simulate(b, "rl", sensors["phys"], th_p, True, True, rng) for b in test]
        r["ctrl"] = {k: X.summarize(v) for k, v in ctrl_logs.items()}
        # trajectory sample for figure
        r["traj"] = {k: {"eta": [float(e) for e in ctrl_logs[k][3]["eta"]],
                         "Tm": [float(e) for e in ctrl_logs[k][3]["Tm"]]}
                     for k in ["Fixed (tuned)", "PI", "MB-FB", "PolyLoop-RL"]}
        r["traj_seg"] = test[3]["seg"][:X.STEPS].tolist()
        # end-to-end: sorter x controller
        e2e = {}
        for sorter, ctrl in [("none", "Fixed (tuned)"), ("SVM-RBF", "MB-FB"), ("CNN+PhysAug", "MB-FB"),
                             ("PolyLoop-ID", "MB-FB"), ("PolyLoop-ID", "PolyLoop-RL")]:
            bt = X.make_batches(np.random.default_rng(900 + seed), 120, routes[sorter])
            if ctrl == "Fixed (tuned)":
                L = [_fixed(b, Tfix, rng) for b in bt]
            elif ctrl == "MB-FB":
                L = [X.simulate(b, "mbfb", sensors["phys+res"], rng=rng) for b in bt]
            else:
                L = [X.simulate(b, "rl", sensors["phys+res"], th, True, True, rng) for b in bt]
            s = X.summarize(L)
            W = np.concatenate([b["W"] for b in bt])
            s["po_purity"] = float(np.mean(W[:, 0] + W[:, 1])); s["pvc_frac"] = float(np.mean(W[:, 4]))
            e2e[f"{sorter} | {ctrl}"] = s
        r["e2e"] = e2e
        res[seed] = r
        print("extrusion seed", seed, {k: round(v["rmse_ln_eta"], 3) for k, v in r["ctrl"].items()}, flush=True)
    return res


def _fixed(b, T, rng):
    """Fixed-setpoint operation at tuned temperature (reuses plant)."""
    seg, W, XI = b["seg"], b["W"], b["XI"]
    Tlag = T
    log = dict(err=[], E=[], c=[], D=[], mfi=[], quarantine=0, eta=[], Tm=[])
    for t in range(X.STEPS):
        k = seg[t]; w, xi = W[k], XI[k]
        eta, Tm, D, P = X.plant(Tlag, 50.0, w, xi)
        log["err"].append(np.log(eta / X.ETA_TARGET)); log["E"].append(X.energy(T, 50.0, eta))
        log["c"].append(X.safety_cost(Tm, w, P)); log["D"].append(1 - D)
        log["mfi"].append(X.granule_mfi(w, xi, D)); log["eta"].append(eta); log["Tm"].append(Tm)
    return log


def run_conveyor():
    res = {p: [] for p in C.POLICIES}
    stress = {p: [] for p in C.POLICIES}
    example = None
    for s in range(10):
        m = C.inflow(np.random.default_rng(s))
        for p in C.POLICIES:
            res[p].append(C.run(m, p, np.random.default_rng(100 + s)))
            stress[p].append(C.run(m, p, np.random.default_rng(100 + s), recall=0.6, mass_err=0.5))
    return {"nominal": res, "stress": stress}


if __name__ == "__main__":
    spec = load_spectral()
    tag = "_".join(map(str, SEEDS))
    out = {"extrusion": run_extrusion(spec)}
    if 0 in SEEDS:
        out["conveyor"] = run_conveyor()
    json.dump(out, open(f"results_control_{tag}.json", "w"))
