"""
Example 8.2 - Final moisture of biscuits baked in three ovens: one-way ANOVA and ANCOVA.

Lesson 8 "Statistics for quality control", Section 8.8.
Response y: final moisture of the biscuit [% w.b.]; covariate x: moisture of the dough
batch [% w.b.]; factor: oven (A, B, C), six batches per oven.

Question: do the three ovens give the same final moisture?
 1) one-way ANOVA on y only (Section 8.5, Eqs. for SS_A, SS_E and F);
 2) ANCOVA: the same comparison after removing the linear effect of x (common slope).

Only NumPy and SciPy's special functions are used: the same functions exist in base MATLAB
(betainc, betaincinv), so the MATLAB version prints the same numbers.
"""
import numpy as np
from scipy.special import betainc, betaincinv
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ data (rows = ovens A, B, C)
x = np.array([[21.1, 23.0, 22.8, 20.2, 20.6, 20.2],      # dough moisture [% w.b.]
              [21.9, 20.9, 22.1, 18.2, 23.3, 20.9],
              [22.0, 20.8, 20.4, 21.7, 22.2, 20.7]])
y = np.array([[3.10, 3.73, 3.55, 2.72, 2.99, 2.79],      # final moisture [% w.b.]
              [3.32, 3.10, 3.49, 2.26, 3.77, 3.17],
              [3.72, 3.27, 3.11, 3.59, 3.77, 3.24]])
ovens = ["A", "B", "C"]
k, n = y.shape            # k groups (treatments), n replicates per group
N = k * n
alpha = 0.05


# ------------------------------------------------------------------ distribution helpers
def f_cdf(F, d1, d2):
    """CDF of the F distribution via the regularized incomplete beta function."""
    return betainc(d1 / 2, d2 / 2, d1 * F / (d1 * F + d2))

def f_ppf(p, d1, d2):
    """Quantile of the F distribution."""
    u = betaincinv(d1 / 2, d2 / 2, p)
    return d2 * u / (d1 * (1 - u))

def t_ppf(p, nu):
    """Quantile of Student's t (p > 0.5)."""
    u = betaincinv(nu / 2, 0.5, 2 * (1 - p))
    return np.sqrt(nu * (1 / u - 1))


# ------------------------------------------------------------------ 1) one-way ANOVA
ybar_i = y.mean(axis=1)                    # treatment means
ybar = y.mean()                            # grand mean
SS_T = np.sum((y - ybar) ** 2)             # total
SS_A = n * np.sum((ybar_i - ybar) ** 2)    # between ovens (treatments)
SS_E = np.sum((y - ybar_i[:, None]) ** 2)  # within ovens (error)
df_A, df_E = k - 1, N - k
MS_A, MS_E = SS_A / df_A, SS_E / df_E
F_A = MS_A / MS_E
p_A = 1 - f_cdf(F_A, df_A, df_E)
Fcrit = f_ppf(1 - alpha, df_A, df_E)

print("Example 8.2 - three ovens, final moisture of biscuits")
print("\nGroup means")
print("  oven   mean x [%]   mean y [%]   s_y [%]")
for i in range(k):
    print(f"   {ovens[i]}      {x[i].mean():7.3f}      {ybar_i[i]:7.3f}     {y[i].std(ddof=1):6.3f}")
print(f"  all     {x.mean():7.3f}      {ybar:7.3f}")

print("\n1) One-way ANOVA on y")
print("  source       SS        df     MS        F       p")
print(f"  ovens     {SS_A:8.4f}   {df_A:3d}  {MS_A:8.4f}  {F_A:6.3f}  {p_A:6.4f}")
print(f"  error     {SS_E:8.4f}   {df_E:3d}  {MS_E:8.4f}")
print(f"  total     {SS_T:8.4f}   {N - 1:3d}")
print(f"  F critical (alpha = {alpha}): F({df_A},{df_E}; 0.95) = {Fcrit:.3f}")
print("  ->", "reject H0: ovens differ" if F_A > Fcrit else "H0 not rejected: no evidence that the ovens differ")

# ------------------------------------------------------------------ 2) ANCOVA (common slope)
xbar_i = x.mean(axis=1); xbar = x.mean()
Txx = np.sum((x - xbar) ** 2);  Txy = np.sum((x - xbar) * (y - ybar));  Tyy = SS_T
Exx = np.sum((x - xbar_i[:, None]) ** 2)
Exy = np.sum((x - xbar_i[:, None]) * (y - ybar_i[:, None]))
Eyy = SS_E
beta = Exy / Exx                                   # common within-group slope
SSE_adj = Eyy - Exy ** 2 / Exx;  dfE_adj = N - k - 1
SST_adj = Tyy - Txy ** 2 / Txx                     # total, adjusted for x
SSA_adj = SST_adj - SSE_adj;     dfA_adj = k - 1
SSb = Exy ** 2 / Exx                               # due to the covariate (slope)
MSE_adj = SSE_adj / dfE_adj
F_adj = (SSA_adj / dfA_adj) / MSE_adj
p_adj = 1 - f_cdf(F_adj, dfA_adj, dfE_adj)
F_b = SSb / MSE_adj
p_b = 1 - f_cdf(F_b, 1, dfE_adj)
Fcrit_adj = f_ppf(1 - alpha, dfA_adj, dfE_adj)

print("\n2) ANCOVA: y adjusted for the dough moisture x (common slope)")
print(f"  Exx = {Exx:.4f}   Exy = {Exy:.4f}   Eyy = {Eyy:.4f}")
print(f"  Txx = {Txx:.4f}   Txy = {Txy:.4f}   Tyy = {Tyy:.4f}")
print(f"  slope beta = Exy/Exx = {beta:.4f} (% final per % dough)")
print("  source            SS        df     MS          F        p")
print(f"  covariate x    {SSb:8.4f}   {1:3d}  {SSb:9.5f}  {F_b:8.2f}  {p_b:.2e}")
print(f"  ovens (adj.)   {SSA_adj:8.4f}   {dfA_adj:3d}  {SSA_adj / dfA_adj:9.5f}  {F_adj:8.2f}  {p_adj:.2e}")
print(f"  error (adj.)   {SSE_adj:8.4f}   {dfE_adj:3d}  {MSE_adj:9.5f}")
print(f"  F critical: F({dfA_adj},{dfE_adj}; 0.95) = {Fcrit_adj:.3f}")
print("  ->", "reject H0: ovens differ" if F_adj > Fcrit_adj else "H0 not rejected")

# adjusted means and pairwise comparisons (Bonferroni, 3 comparisons)
yadj = ybar_i - beta * (xbar_i - xbar)
m = k * (k - 1) // 2
tB = t_ppf(1 - alpha / (2 * m), dfE_adj)
print("\n  Adjusted means  y_i,adj = ybar_i - beta (xbar_i - xbar)")
for i in range(k):
    print(f"   {ovens[i]}: {yadj[i]:.3f} %")
print(f"  Pairwise differences (Bonferroni, t({dfE_adj}; {1 - alpha / (2 * m):.4f}) = {tB:.3f})")
for i in range(k):
    for j in range(i + 1, k):
        d = yadj[i] - yadj[j]
        se = np.sqrt(MSE_adj * (2 / n + (xbar_i[i] - xbar_i[j]) ** 2 / Exx))
        print(f"   {ovens[i]}-{ovens[j]}: {d:+.3f} +/- {tB * se:.3f}  ->",
              "different" if abs(d) > tB * se else "not different")

# check of the ANCOVA assumption: the same slope in all ovens (separate slopes vs common slope)
SSE_sep = sum(np.sum((y[i] - ybar_i[i]) ** 2) - np.sum((x[i] - xbar_i[i]) * (y[i] - ybar_i[i])) ** 2
              / np.sum((x[i] - xbar_i[i]) ** 2) for i in range(k))
df_sep = N - 2 * k
F_sl = ((SSE_adj - SSE_sep) / (k - 1)) / (SSE_sep / df_sep)
p_sl = 1 - f_cdf(F_sl, k - 1, df_sep)
print(f"\n  Equal slopes? F = {F_sl:.2f}, p = {p_sl:.3f} ->",
      "common slope acceptable" if p_sl > alpha else "slopes differ: ANCOVA not applicable")

# ------------------------------------------------------------------ 3) information criteria (Section 8.4)
# k = number of estimated parameters, sigma included: ANOVA (mu, tau_B, tau_C, sigma) = 4,
# common slope (+ beta) = 5, separate slopes (+ 2 slopes) = 7.
models = [("ANOVA only", SS_E, 4), ("ANCOVA, common slope", SSE_adj, 5), ("ANCOVA, separate slopes", SSE_sep, 7)]
print("\n3) Information criteria (least squares form)")
print("  model                       k     SSE       AIC      AICc      BIC")
crit = []
for name, sse, kk in models:
    aic = N * np.log(sse / N) + 2 * kk
    aicc = aic + 2 * kk * (kk + 1) / (N - kk - 1)
    bic = N * np.log(sse / N) + kk * np.log(N)
    crit.append((aic, aicc, bic))
    print(f"  {name:26s} {kk:2d}  {sse:8.4f}  {aic:8.2f}  {aicc:8.2f}  {bic:8.2f}")
crit = np.array(crit)
print("  Akaike weights            AIC     AICc     BIC")
w = np.exp(-(crit - crit.min(axis=0)) / 2);  w = w / w.sum(axis=0)
for (name, _, _), wi in zip(models, w):
    print(f"  {name:24s} {wi[0]:6.3f}  {wi[1]:6.3f}  {wi[2]:6.3f}")
print("  -> F test and AICc: common slope; AIC: separate slopes; BIC: a tie. All: the covariate is needed.")

print(f"\n  Residual standard deviation: ANOVA {np.sqrt(MS_E):.3f} %, ANCOVA {np.sqrt(MSE_adj):.3f} %")

# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm", "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
col = ["#233f98", "#d35400", "#2e7d32"]; mk = ["o", "s", "^"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw=dict(width_ratios=[1, 1.6]))
for i in range(k):
    a1.plot(np.full(n, i) + np.linspace(-0.08, 0.08, n), y[i], mk[i], color=col[i], ms=7, mfc="none", mew=1.6)
    a1.hlines(ybar_i[i], i - 0.25, i + 0.25, color=col[i], lw=2.5)
a1.set_xticks(range(k)); a1.set_xticklabels([f"oven {o}" for o in ovens]); a1.set_xlim(-0.6, 2.6)
a1.set_ylabel("final moisture $y$ [% w.b.]"); a1.set_title("ANOVA: $y$ only", fontsize=13)
xx = np.linspace(x.min() - 0.3, x.max() + 0.3, 50)
for i in range(k):
    a2.plot(x[i], y[i], mk[i], color=col[i], ms=7, mfc="none", mew=1.6, label=f"oven {ovens[i]}")
    a2.plot(xx, ybar_i[i] + beta * (xx - xbar_i[i]), color=col[i], lw=1.8)
a2.set_xlabel("dough moisture $x$ [% w.b.]"); a2.set_ylabel("final moisture $y$ [% w.b.]")
a2.set_title(r"ANCOVA: $y$ versus $x$, common slope $\hat\beta$", fontsize=13)
a2.legend(frameon=False, loc="upper left")
a1.set_ylim(2.15, 3.9); a2.set_ylim(2.15, 3.9)
fig.tight_layout(); fig.savefig("fig_8_8_ex2.png", dpi=200)
print("\nFigure saved: fig_8_8_ex2.png")
