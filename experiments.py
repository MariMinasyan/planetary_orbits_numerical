"""Experiments for CS 112 Project 10 (Kepler's equation).  Run: python3 experiments.py"""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq          # validation only
from kepler import *

plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.dpi": 200})
C_BIS, C_NEW, C_SEC, C_HYB = "#4C78A8", "#E45756", "#54A24B", "#B279A2"
R = {}                                      # numbers used on the slides
FIG = "figs/"
import os; os.makedirs(FIG, exist_ok=True)

E_MARS, E_HALLEY = 0.093, 0.967


def order_fit(errs, lo=1e-14, hi=1.0):
    """slope of log e_{k+1} vs log e_k over pairs with lo < e_k, e_{k+1} < hi."""
    x, y = [], []
    for a, b in zip(errs[:-1], errs[1:]):
        if lo < a < hi and lo < b < hi:
            x.append(math.log(a)); y.append(math.log(b))
    if len(x) < 2:
        return float("nan"), x, y
    return np.polyfit(x, y, 1)[0], x, y


# ----------------------------------------------------------------------------
# Part A: three methods, Mars, M = 1
# ----------------------------------------------------------------------------
e, M = E_MARS, 1.0
Ex = reference_root(e, M)
Ebrent = brentq(lambda E: E - e * math.sin(E) - M, 0, TWO_PI, xtol=1e-15, rtol=1e-15)
R["A_Estar"] = Ex
R["A_brentq_diff"] = abs(Ex - Ebrent)

_, hb, nb = bisection(e, M, tol=1e-16, maxit=60)
_, hn, nn, _ = newton(e, M, E0=M, tol=0, maxit=7)          # fixed 7 steps
_, hs, ns, _ = secant(e, M, E0=M, E1=M + 0.1, tol=0, maxit=9)  # fixed steps
eb = [abs(x - Ex) for x in hb]
en = [abs(x - Ex) for x in hn]
es = [abs(x - Ex) for x in hs]

fl = 1e-17
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(range(1, len(eb) + 1), np.log10(np.maximum(eb, fl)), "o-", ms=3, c=C_BIS, label="bisection")
ax.plot(range(len(en)), np.log10(np.maximum(en, fl)), "s-", c=C_NEW, label="Newton ($E_0=M$)")
ax.plot(range(len(es)), np.log10(np.maximum(es, fl)), "^-", c=C_SEC, label="secant")
k = np.arange(1, 56)
ax.plot(k, np.log10(math.pi) + k * math.log10(0.5), "--", c="gray", lw=1,
        label="slope $\\log_{10}0.5\\approx-0.301$")
ax.axhline(-16, c="k", lw=0.6, ls=":")
ax.set_xlabel("iteration $k$"); ax.set_ylabel("$\\log_{10}|E_k-E^*|$")
ax.set_title("Mars ($e=0.093$), $M=1$: error vs iteration")
ax.set_ylim(-17.5, 1); ax.set_xlim(-1, 56); ax.legend(loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig(FIG + "A_err_vs_iter.png"); plt.close(fig)

# slope of the bisection error line (fit while above rounding level)
kk = np.array([i + 1 for i, v in enumerate(eb) if v > 1e-15])
slope_bis = np.polyfit(kk, np.log10([eb[i - 1] for i in kk]), 1)[0]
R["A_bis_slope"] = slope_bis

# order estimates (single case) and pooled over many M for robustness
p_b, xb, yb = order_fit(eb, lo=1e-14)
p_n, xn, yn = order_fit(en)
p_s, xs, ys = order_fit(es)
R["A_order_single"] = {"bisection": p_b, "newton": p_n, "secant": p_s}

pool = {"newton": ([], []), "secant": ([], [])}
for Mv in np.linspace(0.05, 6.2, 120):
    Exv = reference_root(e, Mv)
    en_ = [abs(x - Exv) for x in newton(e, Mv, Mv, tol=0, maxit=6)[1]]
    es_ = [abs(x - Exv) for x in secant(e, Mv, Mv, Mv + 0.1, tol=0, maxit=8)[1]]
    for name, errs in (("newton", en_), ("secant", es_)):
        _, x_, y_ = order_fit(errs, lo=1e-13)
        pool[name][0].extend(x_); pool[name][1].extend(y_)
R["A_order_pooled"] = {n: float(np.polyfit(*pool[n], 1)[0]) for n in pool}

fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.scatter(pool["newton"][0], pool["newton"][1], s=6, c=C_NEW, alpha=0.4, label="Newton (120 values of $M$)")
ax.scatter(pool["secant"][0], pool["secant"][1], s=6, c=C_SEC, alpha=0.4, label="secant (120 values of $M$)")
xs_ = np.linspace(-30, 0, 10)
ax.plot(xs_, 2 * xs_ + math.log(0.5 * e / (1 - e)), "k--", lw=1, label="slope 2 (Newton theory)")
ax.plot(xs_, 1.618 * xs_ + 0.0, c="gray", ls="--", lw=1, label="slope 1.618")
ax.plot(xb, yb, "o", c=C_BIS, ms=4, label="bisection (single run)")
ax.set_xlabel("$\\ln|e_k|$"); ax.set_ylabel("$\\ln|e_{k+1}|$")
ax.set_title("Order of convergence: $\\ln|e_{k+1}|$ vs $\\ln|e_k|$ (Mars)")
ax.legend(fontsize=8, loc="upper left"); fig.tight_layout()
fig.savefig(FIG + "A_order.png"); plt.close(fig)

# Newton asymptotic constant e_{k+1}/e_k^2 -> f''/(2 f') = e sin E*/(2(1-e cos E*))
C_th = e * math.sin(Ex) / (2 * (1 - e * math.cos(Ex)))
ratios = [en[i + 1] / en[i] ** 2 for i in range(len(en) - 1) if en[i] > 1e-7]
R["A_newton_const_theory"] = C_th
R["A_newton_const_obs"] = ratios
R["A_errors_newton"] = en[:6]
R["A_errors_secant"] = es[:8]
R["A_nfev"] = {"bisection(1e-15)": bisection(e, M)[2], "newton(pi)": newton(e, M, math.pi)[2],
               "newton(E0=M)": newton(e, M, M)[2], "secant": secant(e, M, M, M + 0.1)[2]}
R["A_iters"] = {"bisection": len(bisection(e, M)[1]), "newton": len(newton(e, M, M)[1]) - 1,
                "secant": len(secant(e, M, M, M + 0.1)[1]) - 2}

# ----------------------------------------------------------------------------
# Part B: orbit of Mars, 360 equally spaced times, Kepler's 2nd law
# ----------------------------------------------------------------------------
a_mars, T_mars = 1.524, 1.881            # AU, years
b_mars = a_mars * math.sqrt(1 - E_MARS ** 2)
N = 360
tk = np.arange(N + 1) * T_mars / N
Mk = TWO_PI * tk / T_mars
Ek = np.array([hybrid(E_MARS, m)[0] for m in Mk])
Ek_nw = np.array([newton(E_MARS, m, math.pi)[0] for m in Mk])
xk, yk = orbit_xy(Ek, E_MARS, a_mars)
R["B_max_diff_hybrid_vs_newton"] = float(np.max(np.abs(Ek - Ek_nw)))
R["B_check_kepler_residual"] = float(np.max(np.abs(Ek - E_MARS * np.sin(Ek) - Mk)))
dist = np.hypot(np.diff(xk), np.diff(yk))
r = np.hypot(xk, yk)
R["B_step_min_max"] = [float(dist.min()), float(dist.max())]
R["B_r_min_max"] = [float(r.min()), float(r.max())]

th = np.linspace(0, TWO_PI, 400)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
ax[0].plot(*orbit_xy(th, E_MARS, a_mars), c="lightgray", lw=1)
ax[0].plot(xk, yk, ".", c=C_NEW, ms=4)
ax[0].plot(0, 0, "o", c="gold", mec="k", ms=11, label="Sun")
ax[0].set_aspect("equal"); ax[0].set_xlabel("x (AU)"); ax[0].set_ylabel("y (AU)")
ax[0].set_title("Mars: 360 equal time steps"); ax[0].legend(loc="upper right", fontsize=9)
ax[1].plot(np.degrees(Mk[:-1]), dist, c=C_NEW)
ax[1].set_xlabel("mean anomaly $M$ (degrees)"); ax[1].set_ylabel("distance between consecutive points (AU)")
ax[1].set_title("Spacing is uneven: fast near perihelion")
fig.tight_layout(); fig.savefig(FIG + "B_orbit.png"); plt.close(fig)

# Kepler's 2nd law: area swept between consecutive points.
# (i) crude: triangle (Sun, P_k, P_{k+1}); (ii) exact: triangle + elliptic segment,
# segment area = (ab/2)(dE - sin dE) because the ellipse is an affine image of a circle.
tri = 0.5 * np.abs(xk[:-1] * yk[1:] - xk[1:] * yk[:-1])
dE = np.diff(Ek)
seg = 0.5 * a_mars * b_mars * (dE - np.sin(dE))
sector = tri + seg
const = 0.5 * a_mars * b_mars * (TWO_PI / N)       # = pi a b / N
R["B_area_const_theory"] = const
R["B_tri_rel_spread"] = float((tri.max() - tri.min()) / tri.mean())
R["B_sector_rel_dev"] = float(np.max(np.abs(sector - const)) / const)
R["B_tri_rel_dev_from_const"] = float(np.max(np.abs(tri - const)) / const)
R["B_total_area_vs_pi_ab"] = float(sector.sum() / (math.pi * a_mars * b_mars))

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(range(N), tri / const, label="triangle (Sun, $P_k$, $P_{k+1}$)", c=C_BIS)
ax.plot(range(N), sector / const, label="triangle + elliptic segment", c=C_NEW)
ax.set_xlabel("step $k$"); ax.set_ylabel("area / $(\\pi a b/360)$")
ax.set_title("Kepler's second law: area swept per time step (Mars)")
ax.set_ylim(0.9985, 1.0015); ax.legend(fontsize=9, loc="lower center"); fig.tight_layout()
fig.savefig(FIG + "B_areas.png"); plt.close(fig)

# # ----------------------------------------------------------------------------
# # Part C: Halley's comet e = 0.967, 1000 values of M in (0, 2 pi)
# # ----------------------------------------------------------------------------
e = E_HALLEY
Mg = np.linspace(0, TWO_PI, 1002)[1:-1]
MAXIT = 100
rows = {"newton_M": [], "newton_pi": [], "hybrid": []}
fail = {"newton_M": 0, "newton_pi": 0, "hybrid": 0}
errs = {"newton_M": 0.0, "newton_pi": 0.0, "hybrid": 0.0}
hyb_split = []
for m in Mg:
    ref = brentq(lambda E: E - e * math.sin(E) - m, 0, TWO_PI, xtol=1e-15, rtol=1e-15)
    Ea, ha, _, ca = newton(e, m, m, tol=1e-12, maxit=MAXIT)
    Eb_, hb_, _, cb = newton(e, m, math.pi, tol=1e-12, maxit=MAXIT)
    Eh, hh, _, nn_, nb_ = hybrid(e, m, tol=1e-12, maxit=MAXIT)
    for key, (E_, h_, c_) in {"newton_M": (Ea, ha, ca), "newton_pi": (Eb_, hb_, cb),
                              "hybrid": (Eh, hh, True)}.items():
        ok = c_ and abs(E_ - ref) < 1e-9
        rows[key].append(len(h_) - 1 if ok else np.nan)
        fail[key] += (not ok)
        if ok: errs[key] = max(errs[key], abs(E_ - ref))
    hyb_split.append((nn_, nb_))
for k_ in rows: rows[k_] = np.array(rows[k_])
R["C_fail"] = fail
R["C_maxerr"] = errs
R["C_iters"] = {k_: {"max": float(np.nanmax(v)), "mean": float(np.nanmean(v)),
                     "median": float(np.nanmedian(v))} for k_, v in rows.items()}
R["C_hybrid_total_newton_steps"] = int(sum(a for a, _ in hyb_split))
R["C_hybrid_total_bisect_steps"] = int(sum(b for _, b in hyb_split))

fig, ax = plt.subplots(figsize=(8.6, 4.4))
ax.plot(Mg, rows["newton_M"], c=C_NEW, lw=1, label="Newton, $E_0=M$")
ax.plot(Mg, rows["newton_pi"], c=C_SEC, lw=1, label="Newton, $E_0=\\pi$")
ax.plot(Mg, rows["hybrid"], c=C_HYB, lw=1, label="hybrid bisection/Newton")
ax.set_xlabel("mean anomaly $M$"); ax.set_ylabel("iterations to $|\\Delta E|<10^{-12}$")
ax.set_title("Halley's Comet ($e=0.967$): iterations over 1000 values of $M$")
ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(FIG + "C_iters.png"); plt.close(fig)

# Why E0 = M struggles: the first Newton step overshoots because f'(M) = 1 - e cos M ~ 1-e
m_bad = Mg[int(np.nanargmax(rows["newton_M"]))]
R["C_worst_M_for_E0eqM"] = float(m_bad)
_, hbad, _, _ = newton(e, m_bad, m_bad, tol=1e-12, maxit=MAXIT)
R["C_worst_path_E0eqM"] = [float(x) for x in hbad[:8]]
m_small = 0.05
_, hs_, _, _ = newton(e, m_small, m_small, tol=1e-12, maxit=MAXIT)
R["C_small_M_path"] = [float(x) for x in hs_[:8]]
R["C_small_M_root"] = float(brentq(lambda E: E - e * math.sin(E) - m_small, 0, TWO_PI, xtol=1e-15))

# Also: the fixed-iteration convergence of the hybrid method for a nasty M
m_n = 1e-3
Eh, hh, _, nn_, nb_ = hybrid(e, m_n, tol=1e-14)
R["C_hybrid_small_M"] = {"M": m_n, "iters": len(hh) - 1, "newton": nn_, "bisect": nb_}

# # ----------------------------------------------------------------------------
# # Optional extension: cost of a high-resolution comet orbit + swept-area shading
# # ----------------------------------------------------------------------------
Nhi = 5000
Mhi = np.linspace(0, TWO_PI, Nhi + 2)[1:-1]
cost = {}
def total(fn):
    tot, worst = 0, 0
    for m in Mhi:
        out = fn(m)
        tot += out[0]; worst = max(worst, out[1])
    return tot, worst
tol = 1e-12
cost["bisection"] = total(lambda m: (bisection(e, m, tol=tol)[2], 0))
cost["Newton E0=pi"] = total(lambda m: (newton(e, m, math.pi, tol=tol)[2], 0))
cost["Newton E0=M"] = total(lambda m: (newton(e, m, m, tol=tol)[2], 0))
cost["secant (E0=M, E1=pi)"] = total(lambda m: (secant(e, m, m, math.pi, tol=tol)[2], 0))
cost["hybrid"] = total(lambda m: (hybrid(e, m, tol=tol)[2], 0))
R["opt_cost_per_solve"] = {k_: v[0] / Nhi for k_, v in cost.items()}
# robustness of secant on the comet
sec_fail = sum(not secant(e, m, m, math.pi, tol=tol)[3] or
               abs(secant(e, m, m, math.pi, tol=tol)[0] - reference_root(e, m)) > 1e-8 for m in Mhi)
R["opt_secant_fail_count"] = int(sec_fail)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (ee, aa, nm) in zip(axs, [(E_MARS, a_mars, "Mars"), (E_HALLEY, 17.8, "Halley's Comet")]):
    bb = aa * math.sqrt(1 - ee ** 2)
    ax.plot(*orbit_xy(th, ee, aa), c="gray", lw=1)
    # shade 3 sectors swept in equal times (M-intervals of width 2pi/12) from different starts
    cols = [C_BIS, C_NEW, C_SEC]
    for c_, M0 in zip(cols, [0.15, 2.2, 4.3]):
        Ms = np.linspace(M0, M0 + TWO_PI / 12, 40)
        Es = np.array([hybrid(ee, m)[0] for m in Ms])
        x_, y_ = orbit_xy(Es, ee, aa)
        ax.fill(np.r_[0, x_], np.r_[0, y_], c=c_, alpha=0.55)
    ax.plot(0, 0, "o", c="gold", mec="k", ms=9)
    ax.set_aspect("equal"); ax.set_title(f"{nm}: equal areas in equal times")
    ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)")
fig.tight_layout(); fig.savefig(FIG + "opt_areas.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
names = list(cost.keys()); vals = [cost[n][0] / Nhi for n in names]
ax.barh(names, vals, color=[C_BIS, C_SEC, C_NEW, "#F58518", C_HYB])
for i, v in enumerate(vals): ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=9)
ax.set_xlabel("function evaluations per solve (tol $10^{-12}$, $e=0.967$)")
ax.invert_yaxis(); ax.grid(axis="y", alpha=0); fig.tight_layout()
fig.savefig(FIG + "opt_cost.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# Stress test: arbitrary starting guesses E0 in [-30, 30] (safeguard in action)
# ----------------------------------------------------------------------------
rng = np.random.default_rng(0)
R["stress"] = {}
for ee in (0.967, 0.999):
    nf = hf = bis = newt = 0; mx = 0; ntr = 4000
    for _ in range(ntr):
        m = rng.uniform(1e-4, TWO_PI - 1e-4); E0 = rng.uniform(-30, 30)
        ref = reference_root(ee, m)
        En, h_, _, c_ = newton(ee, m, E0, tol=1e-12, maxit=100)
        nf += (not c_) or abs(En - ref) > 1e-8
        Eh, hh, _, nn_, nb_ = hybrid(ee, m, tol=1e-12, E0=E0)
        hf += abs(Eh - ref) > 1e-8; mx = max(mx, len(hh) - 1); bis += nb_; newt += nn_
    R["stress"][str(ee)] = {"trials": ntr, "newton_fail": int(nf), "hybrid_fail": int(hf),
                            "hybrid_max_iters": mx, "bisect_steps": int(bis), "newton_steps": int(newt)}

json.dump(R, open("results.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
