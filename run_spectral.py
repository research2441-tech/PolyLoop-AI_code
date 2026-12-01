"""Experiment A: contamination-robust polymer identification under domain shift."""
import json, sys, time
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, mean_absolute_error
import spectra_sim as S
import spectral_models as M

N_SRC, N_TU, N_TE = 300, 300, 150     # per class
SEEDS = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
EPOCHS = 30
PVC = S.CLASSES.index("PVC")


def flat_feats(X):
    return S.features(X).reshape(X.shape[0], -1)


def aug_fn(rng, X, kind):
    return S.physics_augment(rng, X) if kind == "physics" else S.generic_augment(rng, X)


def route(P):
    """Conservative routing: reject if P(PVC)>0.2 or confidence <0.5."""
    pred = P.argmax(1)
    rej = (P[:, PVC] > 0.2) | (P.max(1) < 0.5) | (pred == PVC) | (pred == S.CLASSES.index("OTHER"))
    return pred, rej


def metrics(P, y):
    pred, rej = route(P)
    pvc = y == PVC
    leak = float(np.mean(~rej[pvc])) if pvc.any() else 0.0
    po_route = (~rej) & np.isin(pred, [0, 1])
    purity = float(np.mean(np.isin(y[po_route], [0, 1]))) if po_route.any() else 0.0
    good = np.isin(y, [0, 1, 2, 3])
    false_rej = float(np.mean(rej[good]))
    return dict(acc=float(accuracy_score(y, pred)), f1=float(f1_score(y, pred, average="macro")),
                pvc_leak=leak, po_purity=purity, false_reject=false_rej)


CONFIGS = {
    # name: (arch, aug, coral, contam_head)
    "CNN":              ("cnn", None, False, False),
    "Transformer":      ("tf", None, False, False),
    "CNN+GenAug":       ("cnn", "generic", False, False),
    "CNN+PhysAug":      ("cnn", "physics", False, False),
    "CNN+CORAL":        ("cnn", None, True, False),
    "PL-TF":            ("tf", "physics", True, True),
    "PL-CNN":           ("cnn", "physics", True, True),
    "PL-CNN -head":     ("cnn", "physics", True, False),
    "PL-CNN -CORAL":    ("cnn", "physics", False, True),
    "PL-CNN GenAug":    ("cnn", "generic", True, True),
}
SEV = [0.0, 0.2, 0.4, 0.6, 0.8]
SEV_METHODS = ["PLS-DA", "SVM-RBF", "CNN", "CNN+PhysAug", "PL-TF", "PL-CNN"]


def run_seed(seed):
    rng = np.random.default_rng(1000 + seed)
    Xs, ys, _ = S.make_domain(rng, "S", N_SRC)
    Xtu, _, _ = S.make_domain(rng, "T3", N_TU)       # unlabeled field pool (T3 conditions)
    tests = {d: S.make_domain(rng, d, N_TE) for d in ["S", "T1", "T2", "T3", "T4"]}
    sev = {s: S.make_severity(rng, s, N_TE) for s in SEV}
    res, sevres, cms = {}, {}, {}
    # classical
    Fs = flat_feats(Xs)
    pls = PLSRegression(n_components=14).fit(Fs, np.eye(6)[ys])
    svm = SVC(C=10, gamma="scale", probability=True, random_state=seed).fit(Fs, ys)

    def pls_prob(X):
        z = pls.predict(flat_feats(X)); z = np.exp(4 * z); return z / z.sum(1, keepdims=True)

    clf = {"PLS-DA": pls_prob, "SVM-RBF": lambda X: svm.predict_proba(flat_feats(X))}
    timing = {}
    for name, (arch, aug, cor, head) in CONFIGS.items():
        t0 = time.time()
        m = M.train_deep(arch, Xs, ys, Xtu, np.random.default_rng(seed), aug=aug, use_coral=cor,
                         contam_head=head, epochs=EPOCHS, seed=seed, aug_fn=aug_fn, feat_fn=S.features)
        timing[name] = time.time() - t0
        clf[name] = (lambda mm: (lambda X: M.predict_deep(mm, X, S.features)[0]))(m)
        if name in ("PL-CNN", "PL-TF"):
            # unsupervised backbone selection: held-out SOURCE spectra with synthetic +-5 nm drift
            vrng = np.random.default_rng(77 + seed)
            Xv, yv, _ = S.make_domain(vrng, "S", 60)
            Xv = np.array([np.interp(S.WL, S.WL + vrng.uniform(-5, 5), x) for x in Xv], np.float32)
            Pv = M.predict_deep(m, Xv, S.features)[0]
            res.setdefault("_select", {})[name] = float(np.mean(Pv.argmax(1) == yv))
            contam = res.setdefault("_contam", {})
            # contamination index estimation on T3 test
            _, r = M.predict_deep(m, tests["T3"][0], S.features)
            contam[name] = dict(mae_w=float(mean_absolute_error(tests["T3"][2][:, 0], r[:, 0])),
                                mae_s=float(mean_absolute_error(tests["T3"][2][:, 1], r[:, 1])))
            # latency single spectrum
            import torch
            x1 = torch.from_numpy(S.features(tests["T3"][0][:1]))
            t1 = time.perf_counter()
            for _ in range(200):
                with torch.no_grad():
                    m(x1)
            contam[name]["latency_ms"] = (time.perf_counter() - t1) / 200 * 1e3
            contam[name]["params"] = M.n_params(m)
    for name, f in clf.items():
        res[name] = {}
        for d, (X, y, _) in tests.items():
            P = f(X)
            res[name][d] = metrics(P, y)
            if d == "T3":
                cms[name] = confusion_matrix(y, P.argmax(1), labels=range(6)).tolist()
                res[name]["T3_pred"] = P.argmax(1).tolist()
                res[name]["T3_rej"] = route(P)[1].astype(int).tolist()
        if name in SEV_METHODS:
            sevres[name] = [metrics(f(sev[s][0]), sev[s][1])["acc"] for s in SEV]
    res["_y_T3"] = tests["T3"][1].tolist()
    return dict(res=res, sev=sevres, cm=cms, timing=timing)


if __name__ == "__main__":
    out = {}
    for s in SEEDS:
        t0 = time.time()
        out[s] = run_seed(s)
        print("seed", s, "done in %.0fs" % (time.time() - t0), flush=True)
        r = out[s]["res"]
        print("  select", r["_select"])
        for k in ["PLS-DA", "SVM-RBF", "CNN", "Transformer", "CNN+GenAug", "CNN+PhysAug", "CNN+CORAL", "PL-TF", "PL-CNN", "PL-CNN -head", "PL-CNN -CORAL", "PL-CNN GenAug"]:
            print(f"  {k:22s} " + " ".join(f"{d}:{r[k][d]['acc']:.3f}" for d in ["S", "T1", "T2", "T3", "T4"])
                  + f" leak:{r[k]['T3']['pvc_leak']:.3f}", flush=True)
    tag = "_".join(map(str, SEEDS))
    json.dump(out, open(f"results_spectral_{tag}.json", "w"))
