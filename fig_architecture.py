"""Fig. 1: PolyLoop-AI architecture (column width)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7.2, "mathtext.fontset": "stix"})

W, H = 3.45, 4.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 120); ax.axis("off")

C_PHYS, C_L1, C_L2, C_L3, C_OUT = "#EDEDED", "#DCE8F5", "#E3F1E1", "#FBEBD7", "#F2E3F1"


def box(x, y, w, h, title, body, fc, bold=True, fs=6.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", fc=fc, ec="#333333", lw=0.7)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=7.0, fontweight="bold" if bold else None)
    if body:
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=fs, linespacing=1.15)


def arrow(x1, y1, x2, y2, txt=None, dashed=False, tx=0, ty=0, col="#222222"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=col,
                        linestyle=(0, (3, 2)) if dashed else "-")
    ax.add_patch(a)
    if txt:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, txt, fontsize=6.0, ha="center", va="center",
                color=col, style="italic")


# physical chain (left column)
px, pw = 2, 30
box(px, 103, pw, 14, "Drain inlet", "mesh belt + jaws\nbacklog $B(t)$", C_PHYS)
box(px, 83, pw, 14, "Wash / dry", "spray tank,\nresidual soil $\\xi$", C_PHYS)
box(px, 59, pw, 18, "NIR station", "950–1650 nm,\n128 bands per item\n+ pneumatic diverter", C_PHYS)
box(px, 33, pw, 20, "Extruder", "barrel $T_s$, screw $N$\ndie pressure $P$\ntransport delay $d$", C_PHYS)
box(px, 4, pw, 22, "Granule lot", "PE/PP pellets\n+ digital polymer\npassport (ID, $\\hat{w}$,\n$\\hat{\\xi}$, $T(t)$, $\\hat{\\eta}$)", C_OUT)
for y1, y2 in [(103, 97), (83, 77), (59, 53), (33, 26)]:
    arrow(px + pw / 2, y1, px + pw / 2, y2)

# AI layers (right column)
ax_, aw = 46, 52
box(ax_, 101, aw, 17, "L1  Edge vision flux observer",
    "detector–tracker 30 m upstream\n$\\Rightarrow$ debris flux $\\hat{m}(t+L)$\n$\\Rightarrow$ belt speed $v=f(\\hat{m},B)$", C_L1)
box(ax_, 63, aw, 33, "L2  PolyLoop-ID",
    "SNV + derivative input ($2\\times128$)\n1D-CNN encoder, 3 conv blocks\ntrain: contamination-consistent\naugmentation, Eq. (1)\n+ CORAL to unlabeled field spectra\nheads: class $c$, contamination $\\hat{\\xi}$\nPVC / unsure $\\rightarrow$ reject bin", C_L2)
box(ax_, 26, aw, 31, "L3  Shielded control",
    "physics-informed soft sensor, Eq. (2):\nArrhenius log-mixing + Cross model\n+ learned residual $r_\\psi$\nLagrangian policy search, Eq. (3)\nshield: polymer limit, pressure\n$\\Rightarrow$ $(T_s, N)$ every minute", C_L3)

# signals
arrow(ax_, 109, px + pw + 0.6, 110, "$v(t)$", ty=2.2)
arrow(px + pw + 0.6, 68, ax_, 76, "spectrum $x$", tx=-3, ty=4.2)
arrow(ax_, 70, px + pw + 0.6, 62.5, "route", ty=-2.6, tx=1)
arrow(ax_ + aw / 2, 63, ax_ + aw / 2, 58.4, dashed=True)
ax.text(ax_ + aw / 2 + 1.5, 60.6, "feed-forward $\\hat{w}_{t+h},\\ \\hat{\\xi}$", fontsize=6.0, style="italic", va="center")
arrow(ax_, 38, px + pw + 0.6, 40, "$T_s, N$", ty=2.3)
arrow(px + pw + 0.6, 36, ax_, 31, "$P$ (meas.)", ty=-3.6, tx=-1, dashed=True)
arrow(ax_ + aw / 2, 26, px + pw + 0.6, 15, "lot record", dashed=True, tx=6, ty=-2.5)

fig.savefig("fig1_architecture.png", dpi=600)
print("ok")
