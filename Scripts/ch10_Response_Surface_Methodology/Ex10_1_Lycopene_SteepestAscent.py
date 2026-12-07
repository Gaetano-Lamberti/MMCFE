"""
Ex10_1_Lycopene_SteepestAscent.py
Lesson 10 - Response Surface Methodology, Example 10.1
First-order model and method of steepest ascent:
extraction of lycopene from tomato peels (ethyl acetate, batch extractor).

Factors (natural units X -> coded x = (X - X0)/dX):
  x1 = extraction temperature T   30 / 35 / 40 degC   (X0 = 35, dX = 5)
  x2 = extraction time t          20 / 30 / 40 min    (X0 = 30, dX = 10)
Response: lycopene recovery y [%] (referred to exhaustive extraction)

Design: 2^2 factorial + 5 center points (9 runs).
Notation as in the slides: y = X p + e, p_hat = (X^T X)^-1 X^T y.
The data are pseudo-experimental (known truth + noise); they are typed in
here so that the script is self-contained. Any other environment
(MATLAB, Octave, R, Excel...) gives the same numbers.
"""
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Design (standard order) and data
# ---------------------------------------------------------------------------
T0, dT = 35.0, 5.0          # degC
t0, dt = 30.0, 10.0         # min
xF = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], float)   # factorial runs
yF = np.array([63.8, 70.2, 69.1, 76.3])                       # recovery [%]
yC = np.array([70.3, 70.9, 69.3, 70.5, 70.1])                 # 5 center points
nF, nC = len(yF), len(yC)

# ---------------------------------------------------------------------------
# 2. First-order model y = p0 + p1 x1 + p2 x2, fitted on all 9 runs
# ---------------------------------------------------------------------------
x = np.vstack([xF, np.zeros((nC, 2))])
y = np.concatenate([yF, yC])
X = np.column_stack([np.ones(nF + nC), x])
p_hat = np.linalg.solve(X.T @ X, X.T @ y)
print("First-order model (coded): y_hat = %.3f %+.3f x1 %+.3f x2" % tuple(p_hat))

# ---------------------------------------------------------------------------
# 3. ANOVA: is the first-order model adequate?
#    pure error from the center points; interaction and curvature tested
#    against pure error (single-degree-of-freedom contrasts, as in Lesson 9)
# ---------------------------------------------------------------------------
SS_PE = np.sum((yC - yC.mean())**2); df_PE = nC - 1; MS_PE = SS_PE / df_PE
SS_reg = nF * (p_hat[1]**2 + p_hat[2]**2)          # orthogonal design
p12 = np.sum(xF[:, 0] * xF[:, 1] * yF) / nF        # interaction coefficient
SS_int = nF * p12**2
SS_curv = nF * nC * (yF.mean() - yC.mean())**2 / (nF + nC)
SS_T = np.sum((y - y.mean())**2)

print("\nSource        SS        df    MS        F        p-value")
for name, SS, df in [("Regression", SS_reg, 2), ("Interaction", SS_int, 1),
                     ("Curvature", SS_curv, 1)]:
    F = (SS / df) / MS_PE
    print(f"{name:12s} {SS:8.4f}  {df:3d}  {SS/df:8.4f}  {F:7.2f}  {stats.f.sf(F, df, df_PE):8.4f}")
print(f"{'Pure error':12s} {SS_PE:8.4f}  {df_PE:3d}  {MS_PE:8.4f}")
print(f"{'Total':12s} {SS_T:8.4f}  {nF+nC-1:3d}   (sum of parts = {SS_reg+SS_int+SS_curv+SS_PE:.4f})")
print(f"interaction coefficient p12 = {p12:.3f};  ybarF - ybarC = {yF.mean()-yC.mean():.3f}")
se_p = np.sqrt(MS_PE / nF)
print(f"SE(p_j) = {se_p:.3f}  (pure error, {df_PE} df)")

# ---------------------------------------------------------------------------
# 4. Path of steepest ascent: x_j proportional to p_j
#    base step: 1 coded unit of x1 (5 degC); x2 step = p2/p1 coded units
# ---------------------------------------------------------------------------
dx1 = 1.0
dx2 = p_hat[2] / p_hat[1] * dx1
print(f"\nstep: dx1 = {dx1:.3f} ({dx1*dT:.1f} degC), dx2 = {dx2:.3f} ({dx2*dt:.2f} min)")
dt_step = np.round(dx2 * dt)       # rounded to a practical value: 8 min
print(f"time step rounded to {dt_step:.0f} min (coded {dt_step/dt:.2f})")

# runs actually made along the path (k = step number)
k = np.arange(1, 9)
T_path = T0 + k * dx1 * dT
t_path = t0 + k * dt_step
y_path = np.array([74.3, 79.1, 81.8, 84.1, 85.0, 86.3, 84.4, 82.6])
print("\n k   x1     x2     T [degC]  t [min]   y_obs [%]   y_hat(plane)")
for kk, T, t, yo in zip(k, T_path, t_path, y_path):
    x1, x2 = (T - T0) / dT, (t - t0) / dt
    print(f"{kk:2d}  {x1:5.2f}  {x2:5.2f}   {T:6.1f}   {t:6.1f}    {yo:6.1f}     {p_hat@[1,x1,x2]:6.1f}")
kb = np.argmax(y_path)
print(f"best point on the path: k = {k[kb]}, T = {T_path[kb]:.0f} degC, t = {t_path[kb]:.0f} min, "
      f"y = {y_path[kb]:.1f} %")
print("two consecutive decreases after it -> stop; next: new design centered there "
      "(second-order model, see Example 10.2)")

# ---------------------------------------------------------------------------
# 5. Known-truth check (only possible with pseudo-experimental data)
# ---------------------------------------------------------------------------
def y_true(T, t):
    return 86 - 0.012*(T - 60)**2 - 0.0024*(t - 80)**2 - 0.002*(T - 60)*(t - 80)
print(f"\ntrue optimum: T = 60 degC, t = 80 min, y = {y_true(60, 80):.1f} %;"
      f"  true y at the best path point = {y_true(T_path[kb], t_path[kb]):.1f} %")

# ---------------------------------------------------------------------------
# 6. Figure: response along the path
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(np.r_[0, k], np.r_[yC.mean(), y_path], "o-", label="observed")
ax.plot(np.r_[0, k], p_hat[0] + p_hat[1]*np.r_[0, k]*dx1 + p_hat[2]*np.r_[0, k]*dt_step/dt,
        "--", label="first-order prediction")
ax.set_xlabel("step k along the path"); ax.set_ylabel("lycopene recovery y [%]")
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
