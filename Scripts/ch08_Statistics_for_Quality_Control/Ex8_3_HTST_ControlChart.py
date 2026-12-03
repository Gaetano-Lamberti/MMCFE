"""
Example 8.3 - Outlet temperature of the holding tube of an HTST milk pasteurizer:
control charts with autocorrelated data.

Lesson 8 "Statistics for quality control", Section 8.8.
The temperature at the end of the holding tube is a critical control point (HACCP): legal
minimum 71.7 C for 15 s. The set-point is 72.3 C; the logger records one value every 10 s.
  Phase I  (0-30 min, 180 points): the process is in control -> estimate the limits.
  Phase II (30-60 min, 180 points): at t = 50 min the hot-water temperature drops and the
           mean outlet temperature falls by 0.25 C.

Pseudo-data:  T_k = mu + d_k + e_k
  d_k = phi d_(k-1) + a_k   process disturbance, AR(1), phi = 0.9, sd(a) = 0.05 C
  e_k                        measurement noise, white, sd = 0.02 C
The heat exchanger and the tube filter the disturbances: consecutive readings are strongly
correlated, and the classical Shewhart chart (independent data) gives false alarms.

Steps: 1) naive I-MR chart; 2) autocorrelation function; 3) effective sample size;
       4) AR(1) model and chart of the residuals; 5) Phase II.
Random numbers from the portable generator (same numbers in MATLAB).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import betaincinv


def prng_normal(n, state):
    """Portable standard normal generator (Park-Miller minimal standard + Box-Muller)."""
    z = np.zeros(n)
    for i in range(n):
        state = (16807.0 * state) % 2147483647.0;  u1 = state / 2147483647.0
        state = (16807.0 * state) % 2147483647.0;  u2 = state / 2147483647.0
        z[i] = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return z, state

def t_ppf(p, nu):
    """Quantile of Student's t (p > 0.5); nu may be non-integer."""
    u = betaincinv(nu / 2, 0.5, 2 * (1 - p))
    return np.sqrt(nu * (1 / u - 1))

def acf(x, maxlag):
    """Sample autocorrelation function r_1 ... r_maxlag."""
    x = x - x.mean(); c0 = np.sum(x * x)
    return np.array([np.sum(x[h:] * x[:-h]) / c0 for h in range(1, maxlag + 1)])

# ------------------------------------------------------------------ pseudo-data
Ts = 10.0                       # sampling time [s]
N, N1 = 360, 180                # total points, Phase I points
mu, phi, sa, se = 72.30, 0.90, 0.05, 0.02
k_shift, delta = 300, -0.25     # shift at t = 50 min
TL = 71.7                       # legal minimum [C]
seed = 19620504

z, st = prng_normal(N + 100, seed)          # 100 extra values: burn-in of the AR(1) process
d = np.zeros(N + 100)
for k in range(1, N + 100):
    d[k] = phi * d[k - 1] + sa * z[k]
d = d[100:]
e, st = prng_normal(N, st)
T = np.round(mu + d + se * e + delta * (np.arange(N) >= k_shift), 2)   # logger resolution 0.01 C
t_min = np.arange(N) * Ts / 60

x1 = T[:N1]                                 # Phase I
print("Example 8.3 - HTST pasteurizer, holding-tube outlet temperature")
print(f"\nPhase I: {N1} readings, mean = {x1.mean():.3f} C, s = {x1.std(ddof=1):.4f} C")

# ------------------------------------------------------------------ 1) naive I-MR chart (assumes independence)
MR = np.abs(np.diff(x1)); MRbar = MR.mean()
sig_MR = MRbar / 1.128                      # d2 = 1.128 for moving ranges of 2
CL = x1.mean(); UCL, LCL = CL + 3 * sig_MR, CL - 3 * sig_MR
out1 = np.sum((x1 > UCL) | (x1 < LCL))
print("\n1) Naive individuals chart")
print(f"  MRbar = {MRbar:.4f} C -> sigma_hat = MRbar/1.128 = {sig_MR:.4f} C   (sample s = {x1.std(ddof=1):.4f} C)")
print(f"  limits: {LCL:.3f} - {UCL:.3f} C;  Phase I points outside: {out1} of {N1} ({100 * out1 / N1:.0f} %)")
print("  expected for an in-control process with independent data: 0.27 % (about 0.5 points)")

# ------------------------------------------------------------------ 2) autocorrelation
r = acf(x1, 20)
print("\n2) Autocorrelation (Phase I)")
print("  lag:  " + "  ".join(f"{h:5d}" for h in (1, 2, 3, 5, 10, 20)))
print("  r_h:  " + "  ".join(f"{r[h - 1]:5.2f}" for h in (1, 2, 3, 5, 10, 20)))
print(f"  95% band for white noise: +/- 2/sqrt(n) = +/- {2 / np.sqrt(N1):.3f}")

# ------------------------------------------------------------------ 3) effective sample size
r1 = r[0]
n_eff = N1 * (1 - r1) / (1 + r1)
print("\n3) Effective sample size for the mean (AR(1) approximation)")
print(f"  n_eff = n (1 - r1)/(1 + r1) = {N1} (1 - {r1:.3f})/(1 + {r1:.3f}) = {n_eff:.1f}")
half_naive = t_ppf(0.975, N1 - 1) * x1.std(ddof=1) / np.sqrt(N1)
half_eff = t_ppf(0.975, n_eff - 1) * x1.std(ddof=1) / np.sqrt(n_eff)
print(f"  95% CI half-width on the mean: naive {half_naive:.4f} C, corrected {half_eff:.4f} C (x{half_eff / half_naive:.1f})")
print(f"  t quantiles: t({N1 - 1}; 0.975) = {t_ppf(0.975, N1 - 1):.3f}, t({n_eff - 1:.1f}; 0.975) = {t_ppf(0.975, n_eff - 1):.3f}")

# ------------------------------------------------------------------ 4) AR(1) model, residual chart
xc = x1 - x1.mean()
phi_hat = np.sum(xc[1:] * xc[:-1]) / np.sum(xc[:-1] ** 2)        # least squares, through the origin
res1 = xc[1:] - phi_hat * xc[:-1]
sa_hat = np.sqrt(np.sum(res1 ** 2) / (len(res1) - 1))
r_res = acf(res1, 5)
out_r1 = np.sum(np.abs(res1) > 3 * sa_hat)
print("\n4) AR(1) model  x_k - mu = phi (x_(k-1) - mu) + a_k")
print(f"  phi_hat = {phi_hat:.3f}   sigma_a_hat = {sa_hat:.4f} C   (process sd = sigma_a/sqrt(1-phi^2) = {sa_hat / np.sqrt(1 - phi_hat ** 2):.4f} C)")
print(f"  residual autocorrelation r1..r3 = {r_res[0]:+.2f} {r_res[1]:+.2f} {r_res[2]:+.2f}")
print(f"  residual chart limits: +/- 3 sigma_a = +/- {3 * sa_hat:.3f} C; Phase I residuals outside: {out_r1} of {len(res1)}")

# ------------------------------------------------------------------ 5) Phase II
xc_all = T - x1.mean()
res = np.r_[np.nan, xc_all[1:] - phi_hat * xc_all[:-1]]
i2 = np.arange(N1, N)
naive_out = i2[(T[i2] > UCL) | (T[i2] < LCL)]
res_out = i2[np.abs(res[i2]) > 3 * sa_hat]
print("\n5) Phase II (shift of -0.25 C at t = 50.0 min, reading 300)")
print(f"  naive chart: {len(naive_out)} points outside; before the shift: {np.sum(naive_out < k_shift)}"
      f" (false alarms); first after the shift at t = {t_min[naive_out[naive_out >= k_shift][0]]:.2f} min")
print(f"  residual chart: alarms at t = " + ", ".join(f"{t_min[i]:.2f}" for i in res_out) + " min")
print(f"  mean after the shift = {T[k_shift:].mean():.3f} C; Cpl before = {(x1.mean() - TL) / (3 * x1.std(ddof=1)):.2f},"
      f" after = {(T[k_shift:].mean() - TL) / (3 * x1.std(ddof=1)):.2f}")

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
B, O, G, Gr = "#233f98", "#d35400", "#2e7d32", "#7f7f7f"
# (a) naive chart, Phase I and II
fig, ax = plt.subplots(figsize=(9.0, 3.3))
ax.plot(t_min, T, color=B, lw=1.0, marker=".", ms=3)
for v, ls in [(UCL, "--"), (CL, "-"), (LCL, "--")]:
    ax.axhline(v, color=O, ls=ls, lw=1.4)
alarm = (T > UCL) | (T < LCL)
ax.plot(t_min[alarm], T[alarm], "o", color=O, mfc="none", ms=6)
ax.axvline(30, color=Gr, ls=":", lw=1.2); ax.text(15, 1.0, "Phase I", ha="center", va="bottom", transform=ax.get_xaxis_transform(), color=Gr)
ax.text(45, 1.0, "Phase II", ha="center", va="bottom", transform=ax.get_xaxis_transform(), color=Gr)
ax.axvline(50, color=G, ls=":", lw=1.2); ax.text(50.3, 0.97, "shift", color=G, va="top", transform=ax.get_xaxis_transform())
ax.set_xlabel("time $t$ [min]"); ax.set_ylabel("$T$ [°C]"); ax.set_xlim(0, 60)
fig.tight_layout(); fig.savefig("fig_8_8_ex3_naive.png", dpi=200); plt.close(fig)
# (b) ACF of Phase I data and of the residuals
fig, ax = plt.subplots(figsize=(4.6, 3.3))
h = np.arange(1, 21)
ax.vlines(h - 0.12, 0, r, color=B, lw=3, label="data $T_k$")
ax.vlines(h + 0.12, 0, acf(res1, 20), color=O, lw=3, label=r"AR(1) residuals $\hat a_k$")
ax.axhspan(-2 / np.sqrt(N1), 2 / np.sqrt(N1), color=Gr, alpha=0.2, lw=0)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("lag $h$"); ax.set_ylabel("$r_h$"); ax.set_ylim(-0.3, 1.0)
ax.legend(frameon=False, fontsize=10.5)
fig.tight_layout(); fig.savefig("fig_8_8_ex3_acf.png", dpi=200); plt.close(fig)
# (c) residual chart
fig, ax = plt.subplots(figsize=(9.0, 3.3))
ax.plot(t_min, res, color=B, lw=1.0, marker=".", ms=3)
for v, ls in [(3 * sa_hat, "--"), (0, "-"), (-3 * sa_hat, "--")]:
    ax.axhline(v, color=O, ls=ls, lw=1.4)
am = np.abs(res) > 3 * sa_hat
ax.plot(t_min[am], res[am], "o", color=O, mfc="none", ms=6)
ax.axvline(30, color=Gr, ls=":", lw=1.2); ax.axvline(50, color=G, ls=":", lw=1.2)
ax.set_xlabel("time $t$ [min]"); ax.set_ylabel(r"residual $\hat a_k$ [°C]"); ax.set_xlim(0, 60)
fig.tight_layout(); fig.savefig("fig_8_8_ex3_res.png", dpi=200); plt.close(fig)
print("\nFigures saved: fig_8_8_ex3_naive.png, fig_8_8_ex3_acf.png, fig_8_8_ex3_res.png")
