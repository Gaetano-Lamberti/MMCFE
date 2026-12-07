"""
Ex9_1_Extrusion_Factorial.py
Lesson 9 - Design of Experiments, Example 9.1
2^3 full factorial with 4 center points: expansion of an extruded breakfast cereal.

Factors (natural units -> coded x = (X - X0)/dX):
  A = barrel temperature T_b   140 / 155 / 170 degC
  B = feed moisture w           16 /  19 /  22 % w.b.
  C = screw speed N            250 / 300 / 350 rpm
Response: sectional expansion index SEI [-]

Notation as in the slides: y = X p + e, p_hat = (X^T X)^-1 X^T y.
The data are pseudo-experimental (known truth + noise); they are typed in
here so that the script is self-contained.
"""
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Design (standard order) and data
# ---------------------------------------------------------------------------
# standard (Yates) order: A changes fastest
xF = np.array([[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], float)
yF = np.array([3.19, 4.13, 2.50, 2.67, 3.61, 4.48, 2.88, 3.18])  # factorial runs
yC = np.array([3.58, 3.55, 3.63, 3.69])                          # center points
nF, nC = len(yF), len(yC)

# randomized run order actually used on the line (run number for each row)
run_order = np.array([5, 11, 2, 8, 12, 3, 9, 6, 1, 4, 7, 10])  # rows 1-8 factorial, 9-12 center

# ---------------------------------------------------------------------------
# 2. Model matrix with all interactions: columns I, A, B, C, AB, AC, BC, ABC
# ---------------------------------------------------------------------------
A, B, C = xF.T
names = ["I", "A", "B", "C", "AB", "AC", "BC", "ABC"]
X = np.column_stack([np.ones(nF), A, B, C, A*B, A*C, B*C, A*B*C])

XtX = X.T @ X
print("X^T X (should be N*I):\n", XtX.astype(int))

# orthogonal design: p_hat = X^T y / N  (no matrix inversion needed)
p_hat = X.T @ yF / nF
effects = 2 * p_hat           # effect = ybar(+) - ybar(-) = 2 p_j
SS = nF * p_hat**2            # sum of squares of each effect, 1 dof each

# ---------------------------------------------------------------------------
# 3. Pure error from center points and curvature test
# ---------------------------------------------------------------------------
SS_PE = np.sum((yC - yC.mean())**2)
df_PE = nC - 1
MS_PE = SS_PE / df_PE
ybarF, ybarC = yF.mean(), yC.mean()
SS_curv = nF * nC * (ybarF - ybarC)**2 / (nF + nC)

print("\nTerm   coeff p_j   effect     SS        F         p-value")
for j in range(1, 8):
    F = SS[j] / MS_PE
    pv = stats.f.sf(F, 1, df_PE)
    print(f"{names[j]:5s} {p_hat[j]:8.4f}  {effects[j]:8.4f}  {SS[j]:8.4f}  {F:8.2f}  {pv:8.4f}")
Fc = SS_curv / MS_PE
print(f"curv   ybarF-ybarC = {ybarF-ybarC:7.4f}   SS = {SS_curv:.4f}  F = {Fc:.2f}  p = {stats.f.sf(Fc,1,df_PE):.4f}")
print(f"pure error: SS = {SS_PE:.4f}, df = {df_PE}, MS = {MS_PE:.5f}, s = {np.sqrt(MS_PE):.4f}")
print(f"intercept p0 = {p_hat[0]:.4f};  ybarF = {ybarF:.4f}, ybarC = {ybarC:.4f}")

# standard error of an effect and of a coefficient (pure error, df_PE)
se_eff = 2 * np.sqrt(MS_PE / nF)
tcrit = stats.t.ppf(0.975, df_PE)
print(f"SE(effect) = {se_eff:.4f}; t_crit(0.975,{df_PE}) = {tcrit:.3f}; "
      f"least significant effect = {tcrit*se_eff:.4f}")

# total SS of the 12 runs, for the ANOVA table
yall = np.concatenate([yF, yC])
SST = np.sum((yall - yall.mean())**2)
print(f"SST (12 runs, 11 df) = {SST:.4f};  sum of parts = {SS[1:].sum()+SS_curv+SS_PE:.4f}")

# ---------------------------------------------------------------------------
# 4. Reduced (hierarchical) model: A, B, C, AB  -> prediction in natural units
# ---------------------------------------------------------------------------
keep = [0, 1, 2, 3, 4]
p_red = p_hat[keep]
print("\nReduced model (coded): SEI = " +
      " ".join(f"{p_red[j]:+.3f}{'' if j==0 else '*'+names[keep[j]]}" for j in range(5)))
# prediction at the center from the first-order model vs observed center mean
print(f"first-order prediction at center = {p_red[0]:.3f}; observed center mean = {ybarC:.3f}")
# conditional effect of moisture at the two temperature levels
for a in (-1, 1):
    print(f"effect of B at A={a:+d}: {2*(p_hat[2] + p_hat[4]*a):+.3f}")
# best corner of the cube according to the reduced model
best = max(((a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)),
           key=lambda x: p_red @ np.array([1, x[0], x[1], x[2], x[0]*x[1]]))
yb = p_red @ np.array([1, best[0], best[1], best[2], best[0]*best[1]])
print(f"best corner (A,B,C) = {best}, predicted SEI = {yb:.3f}")
