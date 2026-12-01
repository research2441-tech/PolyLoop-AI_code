"""Experiment B: feed-forward, physics-informed, shielded RL control of drain-recyclate extrusion.

Plant model (ground truth): log-additive Arrhenius blend viscosity over molten
components, Batchelor filler correction for unmelted inclusions + residual
soil, Arrhenius chain-scission degradation over residence time, Cross shear
thinning at the die, first-order barrel thermal lag and a transport delay
between the sorter and the screw.
"""
import numpy as np

R = 8.314
CL = ["PE", "PP", "PET", "PS", "PVC", "OTHER"]
#               eta_ref(Pa s @190C)  E(J/mol)  T_flow(C)  T_limit(C)
TRUE = {"PE":  (6000.0, 30e3, 150.0, 285.0),
        "PP":  (3000.0, 42e3, 180.0, 262.0),
        "PET": (450.0,  60e3, 262.0, 295.0),
        "PS":  (9000.0, 95e3, 170.0, 285.0),
        "PVC": (15000., 90e3, 175.0, 182.0),
        "OTHER": (None, None, 999.0, 225.0)}
TREF = 463.15
N_STAR, TAU_STAR = 0.35, 2.5e4
ETA_TARGET = 700.0
WIN = np.log(1.25)
P_MAX = 1.6e5
STEPS, DELAY, TAU_TH = 30, 4, 3.0
LOOKAHEAD = 3   # feed-forward lead = barrel thermal time constant (<= sorter delay DELAY)
CATCH_MEAN = np.array([.40, .22, .18, .08, .05, .07])


def blend_eta0(T_C, w, xi_s, params=TRUE, scale=None):
    """Zero-shear viscosity of the blend at melt temperature T_C (deg C)."""
    T = T_C + 273.15
    lnmix, wm, phi_u = 0.0, 0.0, xi_s
    for k, c in enumerate(CL):
        eta_r, E, Tf, _ = params[c]
        if w[k] <= 0:
            continue
        if eta_r is None or T_C < Tf:
            phi_u += w[k]
            continue
        er = eta_r * (scale[k] if scale is not None else 1.0)
        lnmix += w[k] * (np.log(er) + E / R * (1.0 / T - 1.0 / TREF))
        wm += w[k]
    if wm <= 1e-6:
        return 1e7, phi_u
    phi_u = min(phi_u, 0.45)
    return np.exp(lnmix / wm) * (1 + 2.5 * phi_u + 6.2 * phi_u ** 2), phi_u


def degradation(T_C, N, xi_s):
    T = T_C + 273.15
    kd = 0.02 * np.exp(-120e3 / R * (1.0 / T - 1.0 / 523.15)) * (1 + 8 * xi_s)
    tr = 6.0 * 50.0 / N
    return np.exp(-kd * tr)


def cross(eta0, gdot):
    return eta0 / (1 + (eta0 * gdot / TAU_STAR) ** (1 - N_STAR))


def plant(Tset_lag, N, w, xi_s, params=TRUE):
    """Returns die viscosity, melt temp, degradation factor, pressure."""
    gdot = 2.0 * N
    Tm = Tset_lag
    for _ in range(3):   # viscous heating fixed point
        eta0, _ = blend_eta0(Tm, w, xi_s, params)
        D = degradation(Tm, N, xi_s)
        eta = cross(eta0 * D, gdot)
        Tm = Tset_lag + 0.25 * N * (eta / 800.0) ** 0.3
    return eta, Tm, D, eta * gdot


def granule_mfi(w, xi_s, D):
    # standard-condition MFI of the polyolefin melt (190 C), degraded
    eta0, _ = blend_eta0(190.0 + 40.0, w, xi_s)   # evaluated in molten state of PO phase
    return 2.0 * 5000.0 / (eta0 * D)


def energy(Ts, N, eta):
    Ph = 14.0 * (Ts - 25.0)
    Pm = 0.9 * N * np.sqrt(eta)
    Q = 0.5 * N                       # kg/h
    return (Ph + Pm) / 1000.0 / Q     # kWh/kg


def safety_cost(Tm, w, P):
    c = 0.0
    for k, cname in enumerate(CL):
        if w[k] > 0.01 and Tm > TRUE[cname][3]:
            c += (Tm - TRUE[cname][3]) / 10.0 * (5.0 if cname == "PVC" else 1.0)
    c += max(0.0, P / P_MAX - 1.0) * 5.0
    return c


# ---------------- feed generation ----------------
def route_matrix(pred, rej, y):
    """Per true class: P(routed to PO stream labelled PE), P(routed labelled PP)."""
    pred, rej, y = map(np.asarray, (pred, rej, y))
    M = np.zeros((6, 2))
    for c in range(6):
        m = y == c
        ok = ~rej[m].astype(bool)
        M[c, 0] = np.mean(ok & (pred[m] == 0)); M[c, 1] = np.mean(ok & (pred[m] == 1))
    return M


# prior open-loop prototype: everything except half of the organic matter is melted together
NO_SORT = np.column_stack([np.full(6, 1.0), np.zeros(6)]); NO_SORT[5, 0] = 0.5


def make_batches(rng, n_batches, route, sub_lots=4, n_items=300, xi_noise=0.01):
    """Each batch: STEPS minutes with sub-lot switches. The sorter only knows predicted labels,
    so the feed-forward composition estimate covers PE/PP alone; misrouted PET/PS/PVC are invisible."""
    out = []
    for _ in range(n_batches):
        cuts = np.sort(rng.choice(np.arange(4, STEPS - 2), sub_lots - 1, replace=False))
        seg = np.searchsorted(cuts, np.arange(STEPS + DELAY), side="right")
        W, Wh, XI, XIh = [], [], [], []
        for _ in range(sub_lots):
            catch = rng.dirichlet(CATCH_MEAN * 15)
            items = rng.multinomial(n_items, catch)
            w = np.zeros(6); wh = np.zeros(6)
            for c in range(6):
                pe, pp, _ = rng.multinomial(items[c], [route[c, 0], route[c, 1], max(0.0, 1 - route[c].sum())])
                w[c] += pe + pp; wh[0] += pe; wh[1] += pp
            tot = max(w.sum(), 1)
            w, wh = w / tot, wh / tot
            if route[:, 1].sum() == 0:      # no sorter: no estimate available
                wh = CATCH_MEAN.copy()
            xi = rng.beta(2, 60)
            W.append(w); Wh.append(wh); XI.append(xi); XIh.append(max(0.0, xi + xi_noise * rng.standard_normal()))
        out.append(dict(seg=seg, W=np.array(W), Wh=np.array(Wh), XI=np.array(XI), XIh=np.array(XIh)))
    return out


# ---------------- soft sensors ----------------
MIS = {c: ((v[0] * f if v[0] else None), (v[1] * g if v[1] else None), v[2], v[3])
       for (c, v), f, g in zip(TRUE.items(), [1.18, .85, 1.2, .8, 1.15, 1], [.88, 1.12, .9, 1.1, .9, 1])}


def soft_features(T, N, w, xi):
    return np.array([1.0, (T - 220) / 30, (N - 50) / 20, w[0], w[1], w[2] + w[3], w[4], xi * 10,
                     ((T - 220) / 30) ** 2, (T - 220) / 30 * w[1]])


class PhysicsSoftSensor:
    """Mis-specified first-principles model + ridge residual in log space (Eq. 2)."""
    def __init__(self, residual=True):
        self.residual = residual
        self.beta = None

    def phys(self, T, N, w, xi):
        eta0, _ = blend_eta0(T, w, xi, MIS)
        D = degradation(T, N, xi)
        return np.log(cross(eta0 * D, 2.0 * N))

    def fit(self, data):
        if not self.residual:
            return self
        Phi = np.array([soft_features(*d[:4]) for d in data])
        r = np.array([d[4] - self.phys(*d[:4]) for d in data])
        self.beta = np.linalg.solve(Phi.T @ Phi + 1e-1 * np.eye(Phi.shape[1]), Phi.T @ r)
        return self

    def __call__(self, T, N, w, xi):
        v = self.phys(T, N, w, xi)
        if self.beta is not None:
            v += soft_features(T, N, w, xi) @ self.beta
        return v


class MLPSoftSensor:
    def __init__(self, seed=0):
        from sklearn.neural_network import MLPRegressor
        self.m = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=3000, random_state=seed, alpha=1e-3)

    def fit(self, data):
        X = np.array([soft_features(*d[:4]) for d in data]); y = np.array([d[4] for d in data])
        self.mu, self.sd = y.mean(), y.std()
        self.m.fit(X, (y - self.mu) / self.sd); return self

    def __call__(self, T, N, w, xi):
        return self.m.predict(soft_features(T, N, w, xi)[None])[0] * self.sd + self.mu

    def grid(self, Ts, N, w, xi):
        F = np.array([soft_features(T, N, w, xi) for T in Ts])
        return self.m.predict(F) * self.sd + self.mu


def historical_data(rng, n=300):
    """Historical line data: virgin-like PE/PP blends, low contamination, mid temperatures."""
    data = []
    for _ in range(n):
        a = rng.uniform(0.3, 1.0)
        w = np.array([a, 1 - a, 0, 0, 0, 0])
        T = rng.uniform(195, 240); N = rng.uniform(30, 70); xi = rng.uniform(0, 0.01)
        eta, Tm, D, _ = plant(T, N, w, xi)
        data.append((T, N, w, xi, np.log(eta) + 0.03 * rng.standard_normal()))
    return data


# ---------------- controllers ----------------
T_GRID = np.arange(170.0, 266.0, 2.0)


def invert_T(sensor, N, w, xi, base=None):
    if base is not None and hasattr(base, "grid"):
        v = base.grid(T_GRID, N, w, xi) + (sensor(T_GRID[0], N, w, xi) - base(T_GRID[0], N, w, xi))
    else:
        v = np.array([sensor(T, N, w, xi) for T in T_GRID])
    return T_GRID[np.argmin(np.abs(v - np.log(ETA_TARGET)))], v


def shield(Ts, N, wh, xih, sensor):
    """Projection onto the set of settings predicted to be safe for the incoming feed estimate."""
    lim = min(TRUE[c][3] for k, c in enumerate(CL) if wh[k] > 0.01) - 6.0
    Ts = min(Ts, lim - 0.25 * N * 0.9)
    # pressure check with soft sensor
    for _ in range(8):
        if np.exp(sensor(Ts, N, wh, xih)) * 2.0 * N <= 0.92 * P_MAX:
            break
        N = max(25.0, N - 5.0)
    return Ts, N


def simulate(batch, ctrl, sensor=None, theta=None, use_ff=True, use_shield=True, rng=None):
    seg, W, Wh, XI, XIh = batch["seg"], batch["W"], batch["Wh"], batch["XI"], batch["XIh"]
    Tlag, Ts, N = 220.0, 220.0, 50.0
    integ, last_err = 0.0, 0.0
    bias = 0.0
    log = dict(err=[], E=[], c=[], D=[], mfi=[], quarantine=0, eta=[], Tm=[])
    for t in range(STEPS):
        k = seg[t]; w, xi = W[k], XI[k]
        kf = seg[t + LOOKAHEAD] if use_ff else k
        wf, xf = Wh[kf], XIh[kf]
        if ctrl == "fixed":
            Ts, N = 220.0, 50.0
        elif ctrl == "pi":
            kp, ki, t0 = theta if theta is not None else (25.0, 6.0, 220.0)
            integ += last_err
            Ts = np.clip(t0 + kp * last_err + ki * integ, 170, 265); N = 50.0
        elif ctrl in ("mbfb", "rl"):
            # model-based: soft-sensor inversion, bias-corrected by measured die viscosity
            wk, xk = (wf, xf) if ctrl == "rl" else (Wh[k], XIh[k])
            if ctrl == "rl":
                th = theta
                feats = np.array([last_err, xk * 10, wk[1], wk[2] + wk[3]])
                N = float(np.clip(50 + th[0] + th[1:5] @ feats * 10, 25, 80))
                Tinv, _ = invert_T(lambda T, N_, w_, x_: sensor(T, N_, w_, x_) + bias, N, wk, xk, sensor)
                Ts = float(Tinv + th[5] + th[6] * last_err * 10 - th[7] * (Tlag - Tinv) * 0.3)
            else:
                N = 50.0
                Tinv, _ = invert_T(lambda T, N_, w_, x_: sensor(T, N_, w_, x_) + bias, N, wk, xk, sensor)
                Ts = float(Tinv)
            if ctrl == "rl" and use_shield:
                Ts2, N2 = shield(Ts, N, wf if use_ff else Wh[k], xk, sensor)
                if Ts2 is None:
                    log["quarantine"] += 1
                    Ts2, N2 = Ts, N
                    # quarantined material is diverted: no output, no hazard, idle heat
                    log["E"].append(14.0 * (Ts - 25) / 1000.0 / (0.5 * N)); log["c"].append(0.0)
                    Tlag += (min(Ts2, 200) - Tlag) / TAU_TH
                    continue
                Ts, N = Ts2, N2
            Ts = float(np.clip(Ts, 170, 265))
        Tlag += (Ts - Tlag) / TAU_TH
        eta, Tm, D, P = plant(Tlag, N, w, xi)
        meas = np.log(eta) + 0.05 * (rng.standard_normal() if rng is not None else 0)
        err = meas - np.log(ETA_TARGET)
        if ctrl in ("mbfb", "rl") and sensor is not None:
            pred = sensor(Tlag, N, Wh[k], XIh[k])
            bias = 0.7 * bias + 0.3 * (meas - pred)
        last_err = err
        log["err"].append(np.log(eta) - np.log(ETA_TARGET)); log["E"].append(energy(Ts, N, eta))
        log["c"].append(safety_cost(Tm, w, P)); log["D"].append(1 - D)
        log["mfi"].append(granule_mfi(w, xi, D)); log["eta"].append(eta); log["Tm"].append(Tm)
    return log


def summarize(logs):
    err = np.concatenate([l["err"] for l in logs]); c = np.concatenate([l["c"] for l in logs])
    mfi = np.concatenate([l["mfi"] for l in logs]); E = np.concatenate([l["E"] for l in logs])
    D = np.concatenate([l["D"] for l in logs])
    q = sum(l["quarantine"] for l in logs) / (len(logs) * STEPS)
    return dict(rmse_ln_eta=float(np.sqrt(np.mean(err ** 2))), in_window=float(np.mean(np.abs(err) <= WIN)),
                mfi_cv=float(np.std(mfi) / np.mean(mfi)), energy=float(np.mean(E)),
                violation=float(np.mean(c > 0)), degr=float(np.mean(D)), quarantine=float(q))


def episode_objective(theta, batches, sensor, rng, use_ff=True, use_shield=True, rho=0.6):
    R_, C_ = [], []
    for b in batches:
        l = simulate(b, "rl", sensor, theta, use_ff, use_shield, rng)
        err = np.array(l["err"]) if l["err"] else np.zeros(1)
        R_.append(-np.mean(10 * err ** 2) - rho * np.mean(l["E"]) * 5 - 2 * np.mean(l["D"] or [0]))
        C_.append(np.mean(l["c"]))
    return np.mean(R_), np.mean(C_)


def train_policy(batches, sensor, seed=0, iters=25, pop=24, use_ff=True, use_shield=True, delta=0.0):
    """Lagrangian cross-entropy policy search (Eq. 3) with dual ascent on mu."""
    rng = np.random.default_rng(seed)
    dim = 8
    mu_, sd = np.zeros(dim), np.full(dim, 1.0)
    sd[0] = 8.0; sd[5] = 6.0
    lam = 1.0
    for it in range(iters):
        cand = mu_ + sd * rng.standard_normal((pop, dim))
        sub = [batches[i] for i in rng.choice(len(batches), 6, replace=False)]
        scores, costs = [], []
        for th in cand:
            r, c = episode_objective(th, sub, sensor, rng, use_ff, use_shield)
            scores.append(r - lam * (c - delta)); costs.append(c)
        elite = cand[np.argsort(scores)[-6:]]
        mu_ = 0.7 * elite.mean(0) + 0.3 * mu_
        sd = 0.7 * elite.std(0) + 0.3 * sd + 0.05
        lam = max(0.0, lam + 2.0 * (np.mean(np.array(costs)[np.argsort(scores)[-6:]]) - delta))
    return mu_, lam
