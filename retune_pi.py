"""Re-tune the PI baseline on a wider gain grid (first grid optimum lay on its edge) and update results."""
import json, glob
import numpy as np
import extrusion_sim as X
import run_control as RC

spec = RC.load_spectral()
for f in sorted(glob.glob("results_control_*.json")):
    d = json.load(open(f))
    for s, r in d["extrusion"].items():
        seed = int(s)
        rng = np.random.default_rng(500 + seed)
        routes = RC.routes_for(spec, seed)
        train = X.make_batches(rng, 60, routes["PolyLoop-ID"]); test = X.make_batches(rng, 120, routes["PolyLoop-ID"])
        Tfix = r["T_fixed"]; best = None
        for kp in [20.0, 50.0, 100.0, 150.0]:
            for ki in [25.0, 40.0, 60.0, 90.0, 130.0]:
                e = X.summarize([X.simulate(b, "pi", None, (kp, ki, Tfix), rng=rng) for b in train])["rmse_ln_eta"]
                if best is None or e < best[0]:
                    best = (e, kp, ki)
        r["pi_gains"] = best[1:]
        r["ctrl"]["PI"] = X.summarize([X.simulate(b, "pi", None, (best[1], best[2], Tfix), rng=rng) for b in test])
        L = [X.simulate(b, "pi", None, (best[1], best[2], Tfix), rng=rng) for b in test[3:4]]
        r["traj"]["PI"] = {"eta": [float(e) for e in L[0]["eta"]], "Tm": [float(e) for e in L[0]["Tm"]]}
        print(seed, best, round(r["ctrl"]["PI"]["rmse_ln_eta"], 4), flush=True)
    json.dump(d, open(f, "w"))
