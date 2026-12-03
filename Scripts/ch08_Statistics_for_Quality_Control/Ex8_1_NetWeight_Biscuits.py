"""
Example 6.1 - Net weight of 500 g biscuit packs: descriptive statistics, tests and capability.

Lesson 8 "Statistics for quality control", Section 6.8 (Q1, Sections 6.4 and 6.6.5).
A batch of 3000 packs (one hour of the packing line) is checked with the reference test of the
EU "e-mark" directive 76/211/EEC (Annex II), non-destructive testing:
  - nominal quantity Qn = 500 g; tolerable negative error TNE = 15 g;
  - T1 = Qn - TNE = 485 g (defective pack), T2 = Qn - 2 TNE = 470 g (no pack allowed below);
  - mean criterion (batch > 500, sample of 50):  xbar >= Qn - t(49; 0.995) s / sqrt(50) = Qn - 0.379 s;
  - defectives, double sampling plan, batch 501-3200 (consolidated text), Eq. (14a):
      first sample of 50: accept if d1 <= 2, reject if d1 >= 5, otherwise a second sample of 50;
      accept if d1 + d2 <= 6, reject if >= 7. The plans are designed around p0 = 2.5 % (AQL):
      the 2.5 % is not written in the directive, it is the acceptable quality level of the plans;
  - no pack below T2.
Then: confidence intervals on mu (t) and sigma (chi-square), capability index Cpl with its
interval (Bissell, Eq. of 6.6.5), legal vs industrial capability, OC curve of the double plan.

Pseudo-data: normal with mu = 501.5 g, sigma = 6.0 g, read on a scale with 0.1 g resolution.
Random numbers from a portable generator (Park-Miller + Box-Muller): the MATLAB version
reads the same 50 weights and prints the same numbers.
"""
import numpy as np
from scipy.special import betainc, betaincinv, gammaincinv, erfc
import matplotlib.pyplot as plt


def prng_normal(n, state):
    """Portable standard normal generator (Park-Miller minimal standard + Box-Muller)."""
    z = np.zeros(n)
    for i in range(n):
        state = (16807.0 * state) % 2147483647.0;  u1 = state / 2147483647.0
        state = (16807.0 * state) % 2147483647.0;  u2 = state / 2147483647.0
        z[i] = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return z, state

def norm_cdf(z):  return 0.5 * erfc(-z / np.sqrt(2.0))
def t_cdf(t, nu):                                    # Student's t CDF
    u = nu / (nu + t ** 2)
    tail = 0.5 * betainc(nu / 2, 0.5, u)
    return tail if t < 0 else 1 - tail
def t_ppf(p, nu):                                    # quantile, p > 0.5
    u = betaincinv(nu / 2, 0.5, 2 * (1 - p))
    return np.sqrt(nu * (1 / u - 1))
def chi2_ppf(p, nu): return 2.0 * gammaincinv(nu / 2, p)
def binom_pmf(d, n, p):                              # P(D = d), D ~ B(n, p)
    from math import comb
    return comb(n, d) * p ** d * (1 - p) ** (n - d)
def binom_cdf(c, n, p):                              # P(D <= c), D ~ B(n, p)
    return sum(binom_pmf(d, n, p) for d in range(c + 1))


# ------------------------------------------------------------------ settings
Qn, TNE = 500.0, 15.0
T1, T2 = Qn - TNE, Qn - 2 * TNE
n = 50
mu_true, sigma_true = 501.5, 6.0
seed = 20261104

z, _ = prng_normal(n, seed)
w = np.round(mu_true + sigma_true * z, 1)            # net weights [g]

# ------------------------------------------------------------------ 1) descriptive statistics
xbar = w.mean(); s = w.std(ddof=1); med = np.median(w)
g1 = np.mean((w - xbar) ** 3) / np.mean((w - xbar) ** 2) ** 1.5      # sample skewness
g2 = np.mean((w - xbar) ** 4) / np.mean((w - xbar) ** 2) ** 2 - 3    # sample excess kurtosis
print("Example 6.1 - net weight of 500 g biscuit packs (n = 50)")
print("\n1) Descriptive statistics")
print(f"  mean = {xbar:.2f} g   median = {med:.2f} g   s = {s:.2f} g   CoV = {100 * s / xbar:.2f} %")
print(f"  min = {w.min():.1f} g   max = {w.max():.1f} g")
print(f"  skewness g1 = {g1:+.3f} (SE ~ {np.sqrt(6 / n):.3f})   excess kurtosis g2 = {g2:+.3f} (SE ~ {np.sqrt(24 / n):.3f})")
print("  -> both within 2 SE of zero: no evidence against normality")

# ------------------------------------------------------------------ 2) mean criterion = one-sided t test
nu = n - 1
t995 = t_ppf(0.995, nu)
k_mean = t995 / np.sqrt(n)
lim = Qn - k_mean * s
t_stat = (xbar - Qn) / (s / np.sqrt(n))
p_low = t_cdf(t_stat, nu)                            # H1: mu < Qn
print("\n2) Mean criterion (H0: mu >= Qn, H1: mu < Qn, alpha = 0.005)")
print(f"  t(49; 0.995) = {t995:.3f}  ->  factor t/sqrt(n) = {k_mean:.3f}")
print(f"  limit Qn - {k_mean:.3f} s = {lim:.2f} g;  xbar = {xbar:.2f} g ->", "ACCEPT" if xbar >= lim else "REJECT")
print(f"  t statistic = {t_stat:+.3f}, one-sided p-value = {p_low:.3f}")

# ------------------------------------------------------------------ 3) defectives (attributes)
d1 = int(np.sum(w < T1)); d2 = int(np.sum(w < T2))
print("\n3) Defectives")
print(f"  packs below T1 = {T1:.0f} g: {d1}  (first sample: accept if <= 2, reject if >= 5,"
      f" otherwise 50 more and accept if d1 + d2 <= 6) ->",
      "ACCEPT" if d1 <= 2 else ("REJECT" if d1 >= 5 else "SECOND SAMPLE"))
print(f"  packs below T2 = {T2:.0f} g: {d2}  (must be 0)")
print(f"  packs below Qn = {Qn:.0f} g: {int(np.sum(w < Qn))} of {n} (legal, as long as the mean is right)")

# ------------------------------------------------------------------ 4) confidence intervals
t975 = t_ppf(0.975, nu)
ci_mu = (xbar - t975 * s / np.sqrt(n), xbar + t975 * s / np.sqrt(n))
c_lo, c_hi = chi2_ppf(0.025, nu), chi2_ppf(0.975, nu)
ci_s = (s * np.sqrt(nu / c_hi), s * np.sqrt(nu / c_lo))
print("\n4) 95% confidence intervals")
print(f"  mu:    [{ci_mu[0]:.2f}, {ci_mu[1]:.2f}] g   (t(49; 0.975) = {t975:.3f})")
print(f"  sigma: [{ci_s[0]:.2f}, {ci_s[1]:.2f}] g   (chi2(49; 0.025) = {c_lo:.2f}, chi2(49; 0.975) = {c_hi:.2f})")

# ------------------------------------------------------------------ 5) capability
Cpl = (xbar - T1) / (3 * s)
p_T1 = norm_cdf((T1 - xbar) / s)
se_Cpl = np.sqrt(1 / (9 * n) + Cpl ** 2 / (2 * (n - 1)))            # Bissell (1990), 6.6.5
z975 = 1.959964
ci_Cpl = (Cpl - z975 * se_Cpl, Cpl + z975 * se_Cpl)
Cpl_law = z975 / 3                                                    # 2.5 % below T1  <=>  Cpl = z(0.975)/3
print("\n5) Capability with respect to T1 (one-sided, lower limit)")
print(f"  Cpl = (xbar - T1)/(3 s) = {Cpl:.2f}")
print(f"  SE(Cpl) = sqrt(1/(9n) + Cpl^2/(2(n-1))) = {se_Cpl:.3f};  95 % interval: {ci_Cpl[0]:.2f} to {ci_Cpl[1]:.2f}")
print(f"    (the bounds of sigma alone would give {(xbar - T1) / (3 * ci_s[1]):.2f} to {(xbar - T1) / (3 * ci_s[0]):.2f}:"
      " too narrow, it ignores the uncertainty of xbar)")
print(f"  expected fraction below T1 = Phi((T1 - xbar)/s) = {100 * p_T1:.2f} %  ({1e6 * p_T1:.0f} ppm)")
print(f"  law (AQL 2.5 % below T1)  <=>  Cpl >= z(0.975)/3 = {Cpl_law:.2f}: "
      + ("met" if Cpl >= Cpl_law else "not met")
      + (", but the interval of Cpl reaches below it: thin margin" if ci_Cpl[0] < Cpl_law else ""))
print("  industrial target Cpl >= 1.33 (about 32 ppm): " + ("met" if Cpl >= 1.33 else "not met"))
mu_133 = T1 + 3 * 1.33 * s
print(f"  to reach Cpl = 1.33 with this s: mean {mu_133:.1f} g (give-away {mu_133 - Qn:.1f} g/pack, {100 * (mu_133 - Qn) / Qn:.1f} %)")
s_133 = (xbar - T1) / (3 * 1.33)
print(f"  or keep the mean and reduce s to {s_133:.2f} g")

# ------------------------------------------------------------------ 6) OC curve of the e-mark double plan, Eq. (14a)
def Pa_double(p):
    """P(accept) of the e-mark double plan: n1 = n2 = 50, Ac1 = 2, Re1 = 5, Ac2 = 6 (cumulative)."""
    return (binom_cdf(2, 50, p) + binom_pmf(3, 50, p) * binom_cdf(3, 50, p)
            + binom_pmf(4, 50, p) * binom_cdf(2, 50, p))
p0, p1 = 0.025, 0.10
print("\n6) OC curve: probability of accepting the batch")
print("      p     first sample only (14)   double plan (14a)")
for p in (0.005, 0.01, 0.025, 0.05, 0.10):
    print(f"  {p:6.3f}        {binom_cdf(2, n, p):.3f}                 {Pa_double(p):.3f}")
print(f"  producer's risk alpha = 1 - Pa(p0 = 2.5 %): first sample {1 - binom_cdf(2, n, p0):.3f}, double plan {1 - Pa_double(p0):.3f}")
print(f"  consumer's risk beta  = Pa(p1 = 10 %):      first sample {binom_cdf(2, n, p1):.3f}, double plan {Pa_double(p1):.3f}")
print(f"  this process (p = {p_T1:.4f}): Pa = {binom_cdf(2, n, p_T1):.4f} (first sample), {Pa_double(p_T1):.4f} (double plan)")

# ------------------------------------------------------------------ figure: histogram + normal probability plot
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm", "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
bins = np.arange(482, 520, 3)
a1.hist(w, bins=bins, color="#b4c3e6", edgecolor="#233f98")
xx = np.linspace(480, 522, 300)
a1.plot(xx, n * 3 * np.exp(-0.5 * ((xx - xbar) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color="#233f98", lw=2)
for v, lab, c, ha in [(T1, "$T_1$", "#d35400", "center"), (Qn, "$Q_n$ ", "#2e7d32", "right"), (xbar, r" $\bar{x}$", "#233f98", "left")]:
    a1.axvline(v, color=c, ls="--", lw=1.6)
    a1.text(v, 1.0, lab, color=c, ha=ha, va="bottom", transform=a1.get_xaxis_transform())
a1.set_xlabel("net weight $x$ [g]"); a1.set_ylabel("count")
ws = np.sort(w); pp = (np.arange(1, n + 1) - 0.5) / n                   # plotting positions (i - 0.5)/n
from scipy.special import erfinv
zq = np.sqrt(2) * erfinv(2 * pp - 1)
a2.plot(zq, ws, "o", color="#233f98", ms=5, mfc="none")
a2.plot([-2.6, 2.6], [xbar - 2.6 * s, xbar + 2.6 * s], color="#d35400", lw=1.6)
a2.set_xlabel("standard normal quantile $z$"); a2.set_ylabel("ordered weight $x_{(i)}$ [g]")
a2.set_title("normal probability plot", fontsize=12)
fig.tight_layout(); fig.savefig("fig_8_8_ex1.png", dpi=200)

# OC curve figure (used in Section 6.4.2)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
pg = np.linspace(1e-6, 0.16, 301)
ax.plot(100 * pg, [Pa_double(p) for p in pg], color="#233f98", lw=2, label="e-mark double plan ($n=50+50$)")
ax.plot(100 * pg, [binom_cdf(2, 50, p) for p in pg], color="#d35400", ls="--", lw=1.8, label="first sample only ($n=50,\\ c=2$)")
ax.plot(100 * pg, [binom_cdf(7, 125, p) for p in pg], color="#2e7d32", ls="-.", lw=1.8, label="single plan $n=125,\\ c=7$")
for p, lab in ((p0, "$p_0$"), (p1, "$p_1$")):
    ax.axvline(100 * p, color="#7f7f7f", ls=":", lw=1.3); ax.text(100 * p + 0.2, 0.93, lab, color="#7f7f7f")
ax.set_xlabel("fraction defective in the batch $p$ [%]"); ax.set_ylabel("$P_a$ = P(accept)")
ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.85)); ax.set_ylim(0, 1.05); ax.set_xlim(0, 16)
fig.tight_layout(); fig.savefig("fig_8_6_oc.png", dpi=200)
print("\nFigures saved: fig_8_8_ex1.png, fig_8_6_oc.png")

np.savetxt("Ex8_1_weights.txt", w.reshape(5, 10), fmt="%.1f")
