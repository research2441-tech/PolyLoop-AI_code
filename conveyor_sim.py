"""Experiment C: vision feed-forward belt-speed control at the drain inlet.

Debris mass inflow = dry-weather base load + storm first-flush pulses.
An upstream camera observes the inflow L seconds before it reaches the jaws;
the detector is modelled as a noisy flux observer (recall r, log-normal mass error).
Material accumulates at the jaws (backlog B); the belt removes it at a rate
proportional to speed; backlog beyond the jaw holding capacity bypasses downstream.
"""
import numpy as np

DT = 10.0                  # s
DAYS = 7
CAP_MAX = 4.0 / 60.0       # kg/s removal at full speed
B_MAX = 3.0                # kg jaw holding capacity
KAPPA, M_REF = 0.0025, 1.0 / 60.0
LEAD = 6                   # steps (60 s) camera lead time
P_RUN, P_DYN, P_EDGE, P_LEVEL = 90.0, 480.0, 12.0, 2.0   # W


def inflow(rng):
    n = int(DAYS * 86400 / DT)
    t = np.arange(n) * DT
    base = (0.02 + 0.015 * np.sin(2 * np.pi * t / 86400 - 1.0).clip(0)) / 60.0      # kg/s
    m = base * rng.lognormal(0, 0.4, n)
    n_storm = rng.poisson(1.2 * DAYS)
    for _ in range(n_storm):
        s = rng.integers(0, n - 10)
        dur = int(rng.uniform(1, 4) * 3600 / DT)
        peak = rng.lognormal(np.log(1.6), 0.5) / 60.0
        k = np.arange(dur)
        shape = peak * (k / (0.12 * dur)) * np.exp(1 - k / (0.12 * dur))           # first-flush pulse
        e = min(n, s + dur)
        m[s:e] += shape[:e - s]
    return m


def run(m, policy, rng, recall=0.88, mass_err=0.25, trace=False):
    n = m.size
    obs = m * rng.binomial(1, recall, n) * rng.lognormal(0, mass_err, n) / recall
    B, cap, lost, E, run_s = 0.0, 0.0, 0.0, 0.0, 0.0
    on, v_prev, startup = False, 0.0, 0
    TB, TV = [], []
    for i in range(n):
        B += m[i] * DT
        if policy == "always":
            v = 0.75
        elif policy == "threshold":
            if not on and B > 1.0:
                on, startup = True, 3
            if on and B < 0.2:
                on = False
            v = 1.0 if on else 0.0
            if startup > 0:
                v, startup = 0.0, startup - 1
        elif policy == "proportional":
            v = float(np.clip(B / 1.2, 0, 1))
            v = 0.0 if v < 0.12 else max(v, 0.3)
        elif policy == "ff_vision":
            f = obs[min(i + LEAD, n - 1)]        # flux seen upstream, arriving in LEAD steps
            v = float(np.clip(1.3 * f / CAP_MAX + B / 1.5, 0, 1))
            v = 0.0 if v < 0.12 else max(v, 0.3)
        else:
            raise ValueError(policy)
        rem = min(B, v * CAP_MAX * DT)
        B -= rem; cap += rem
        # overtopping: under high flow, part of the material held at the jaws is pushed past them
        byp = min(B, KAPPA * B * m[i] / M_REF)
        B -= byp; lost += byp
        if B > B_MAX:
            lost += B - B_MAX; B = B_MAX
        p = (P_RUN + P_DYN * v ** 2) if v > 0 else 0.0
        p += P_EDGE if policy == "ff_vision" else (P_LEVEL if policy in ("threshold", "proportional") else 0.0)
        E += p * DT / 3600.0
        run_s += DT if v > 0 else 0.0
        v_prev = v
        if trace:
            TB.append(B); TV.append(v)
    total = m.sum() * DT
    if trace:
        return np.array(TB), np.array(TV)
    return dict(capture=float(cap / total), Wh_per_kg=float(E / max(cap, 1e-9)),
                run_hours=float(run_s / 3600.0), lost_kg=float(lost), total_kg=float(total))


POLICIES = ["always", "threshold", "proportional", "ff_vision"]
