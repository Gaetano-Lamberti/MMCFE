"""
Ex10_2_Extrusion_CCD.py
Lesson 10 - Response Surface Methodology, Example 10.2
Second-order model, canonical analysis and multi-response optimization:
extruded breakfast cereal (continuation of Example 9.1).

The 2^3 + 4 center points of Example 9.1 (block 1) showed significant
curvature. They are augmented, in a second production day (block 2),
with 6 axial points and 2 more center points -> central composite design
(CCD) in two orthogonal blocks, 20 runs, alpha = sqrt(8/3) = 1.633.

Factors (natural units X -> coded x = (X - X0)/dX):
  x1 = barrel temperature T_b   140 / 155 / 170 degC   (axial 130.5 / 179.5)
  x2 = feed moisture w           16 /  19 /  22 % w.b.  (axial 14.1 / 23.9)
  x3 = screw speed N            250 / 300 / 350 rpm    (axial 218 / 382)
Responses: sectional expansion index SEI [-]  (maximize)
           Browning Index BI [-]              (smaller is better: ideal <= 36, unacceptable >= 40)

Notation as in the slides: y = X p + e, p_hat = (X^T X)^-1 X^T y,
y_hat = p0 + x^T b + x^T B x.
Data are pseudo-experimental (known truth + noise), typed in here.
"""
import numpy as np
from scipy import stats, optimize

# ---------------------------------------------------------------------------
# 1. Design and data
# ---------------------------------------------------------------------------
a = np.sqrt(8/3)                                   # alpha for orthogonal blocking
xF = np.array([[i, j, k] for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)], float)
xC1 = np.zeros((4, 3))
xA = np.array([[-a, 0, 0], [a, 0, 0], [0, -a, 0], [0, a, 0], [0, 0, -a], [0, 0, a]])
xC2 = np.zeros((2, 3))
x = np.vstack([xF, xC1, xA, xC2])
blk = np.r_[-np.ones(12), np.ones(8)]              # block 1 = Example 9.1, block 2 = day 2
N = len(x)
SEI = np.array([3.19, 4.13, 2.50, 2.67, 3.61, 4.48, 2.88, 3.18,   # factorial (Ex. 9.1)
                3.58, 3.55, 3.63, 3.69,                           # centers  (Ex. 9.1)
                2.85, 3.80, 4.08, 2.43, 3.18, 3.88,               # axial    (day 2)
                3.72, 3.72])                                      # centers  (day 2)
BI = np.array([31.4, 42.1, 27.0, 33.6, 35.9, 47.0, 29.0, 38.2,
               34.5, 33.9, 35.1, 34.5,
               28.9, 41.5, 41.3, 28.8, 32.3, 36.0,
               33.6, 35.5])
X0 = np.array([155.0, 19.0, 300.0]); dX = np.array([15.0, 3.0, 50.0])
names = ["I", "Block", "x1", "x2", "x3", "x1x2", "x1x3", "x2x3", "x1^2", "x2^2", "x3^2"]

def model_matrix(x, blk):
    x1, x2, x3 = x.T
    return np.column_stack([np.ones(len(x)), blk, x1, x2, x3, x1*x2, x1*x3, x2*x3,
                            x1**2, x2**2, x3**2])

X = model_matrix(x, blk)
print("natural levels of the axial points:", np.round(X0 - a*dX, 1), np.round(X0 + a*dX, 1))
Xc = X[:, 1:] - X[:, 1:].mean(0)     # centered columns
print("block column orthogonal to all model terms:", np.allclose(Xc[:, 0] @ Xc[:, 1:], 0))

# ---------------------------------------------------------------------------
# 2. Least squares fit, ANOVA with lack of fit, coefficient table
# ---------------------------------------------------------------------------
def fit(X, y):
    XtXi = np.linalg.inv(X.T @ X)
    p = XtXi @ X.T @ y
    r = y - X @ p
    return p, r, XtXi

def SSE_of(cols, y):
    Xs = X[:, cols]; p = np.linalg.lstsq(Xs, y, rcond=None)[0]
    return np.sum((y - Xs @ p)**2)

center = np.all(x == 0, axis=1)
def pure_error(y):   # center points, deviations from their own block mean
    SS = 0.0; df = 0
    for b in (-1, 1):
        yc = y[center & (blk == b)]; SS += np.sum((yc - yc.mean())**2); df += len(yc) - 1
    return SS, df

FULL = list(range(11))

def analyse(y, label, cols=FULL):
    """Fit the model made of the columns 'cols' of X; ANOVA by groups of terms
    (extra sums of squares, only for the full model), lack of fit, coefficients,
    R2, R2adj, R2pred (PRESS) and AICc (Lesson 8)."""
    print(f"\n================ {label} ================")
    Xs = X[:, cols]
    p, r, XtXi = fit(Xs, y)
    SSE = r @ r; dfE = N - len(cols); MSE = SSE / dfE
    SSPE, dfPE = pure_error(y); SSLOF = SSE - SSPE; dfLOF = dfE - dfPE
    print("Source        SS        df    MS        F        p-value")
    if cols == FULL:
        S0 = SSE_of([0], y); S1 = SSE_of([0, 1], y); S2 = SSE_of([0, 1, 2, 3, 4], y)
        S3 = SSE_of(list(range(8)), y)
        for nm, SS, df in [("Blocks", S0 - S1, 1), ("Linear", S1 - S2, 3),
                           ("Interaction", S2 - S3, 3), ("Quadratic", S3 - SSE, 3)]:
            F = SS / df / MSE
            print(f"{nm:12s} {SS:9.4f}  {df:3d}  {SS/df:9.4f}  {F:7.2f}  {stats.f.sf(F, df, dfE):8.4f}")
    F_LOF = (SSLOF / dfLOF) / (SSPE / dfPE)
    print(f"{'Residual':12s} {SSE:9.4f}  {dfE:3d}  {MSE:9.4f}")
    print(f"{'  Lack of fit':12s} {SSLOF:9.4f}  {dfLOF:3d}  {SSLOF/dfLOF:9.4f}  {F_LOF:7.2f}  "
          f"{stats.f.sf(F_LOF, dfLOF, dfPE):8.4f}")
    print(f"{'  Pure error':12s} {SSPE:9.4f}  {dfPE:3d}  {SSPE/dfPE:9.4f}")
    SST = np.sum((y - y.mean())**2)
    print(f"{'Total':12s} {SST:9.4f}  {N-1:3d}")
    se = np.sqrt(MSE * np.diag(XtXi)); t = p / se
    print("\nterm     coeff      SE       t       p-value")
    for j, pj, s, tj in zip(cols, p, se, t):
        print(f"{names[j]:6s} {pj:9.4f}  {s:7.4f}  {tj:7.2f}  {2*stats.t.sf(abs(tj), dfE):8.4f}")
    h = np.diag(Xs @ XtXi @ Xs.T); PRESS = np.sum((r / (1 - h))**2)
    R2 = 1 - SSE/SST; R2a = 1 - MSE/(SST/(N-1)); R2p = 1 - PRESS/SST
    kp = len(cols) + 1                                  # parameters incl. sigma
    AICc = N*np.log(SSE/N) + 2*kp + 2*kp*(kp + 1)/(N - kp - 1)
    print(f"s = {np.sqrt(MSE):.4f}; R2 = {R2:.4f}; R2adj = {R2a:.4f}; R2pred = {R2p:.4f}; "
          f"AICc = {AICc:.2f}; max leverage = {h.max():.3f}")
    pfull = np.zeros(11); pfull[cols] = p                 # zeros for dropped terms
    XtXi_full = np.zeros((11, 11)); XtXi_full[np.ix_(cols, cols)] = XtXi
    return pfull, MSE, dfE, XtXi_full, r

# full second-order models
analyse(SEI, "SEI - full second-order model")
analyse(BI, "BI - full second-order model")
# reduced (hierarchical) models chosen by AICc, Lesson 8:
#   SEI: drop x1x3 and x2x3;   BI: blocks + linear + x1x2
COLS_S = [0, 1, 2, 3, 4, 5, 8, 9, 10]
COLS_B = [0, 1, 2, 3, 4, 5]
pS, MSE_S, dfE_S, XtXi_S, rS = analyse(SEI, "SEI - reduced model", COLS_S)
pB, MSE_B, dfE_B, XtXi_B, rB = analyse(BI, "BI - reduced model", COLS_B)

# ---------------------------------------------------------------------------
# 3. Canonical analysis of the SEI surface
# ---------------------------------------------------------------------------
def bB(p):
    b = p[2:5]
    B = np.array([[p[8], p[5]/2, p[6]/2],
                  [p[5]/2, p[9], p[7]/2],
                  [p[6]/2, p[7]/2, p[10]]])
    return b, B

b, B = bB(pS)
xs = -0.5 * np.linalg.solve(B, b)
ys = pS[0] + 0.5 * xs @ b
lam, M = np.linalg.eigh(B)
print("\n================ Canonical analysis (SEI) ================")
print("b =", np.round(b, 4)); print("B =\n", np.round(B, 4))
print("stationary point x_s =", np.round(xs, 3), " |x_s| =", round(np.linalg.norm(xs), 2),
      " natural:", np.round(X0 + xs*dX, 1))
print(f"y_hat(x_s) = {ys:.3f}")
print("eigenvalues lambda =", np.round(lam, 4))
print("eigenvectors (columns of M):\n", np.round(M, 3))
print("-> all lambda < 0: maximum, but x_s lies far outside the region (|x_s| >> alpha)")
print("   small |lambda| -> elongated (rising) ridge: optimize inside the region")

# ---------------------------------------------------------------------------
# 4. Ridge analysis: maximize y_hat on spheres of radius R  ((B - mu I) x = -b/2)
# ---------------------------------------------------------------------------
print("\nRidge analysis (SEI):  R     mu      x1      x2      x3     y_hat")
def x_of_mu(mu):
    return np.linalg.solve(B - mu*np.eye(3), -0.5*b)
for R in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, a]:
    mu = optimize.brentq(lambda m: np.linalg.norm(x_of_mu(m)) - R, lam.max() + 1e-9, 50)
    xr = x_of_mu(mu)
    print(f"                    {R:5.3f}  {mu:6.3f}  {xr[0]:6.3f}  {xr[1]:6.3f}  {xr[2]:6.3f}  "
          f"{pS[0] + xr@b + xr@B@xr:6.3f}")

# ---------------------------------------------------------------------------
# 5. Multi-response optimization: desirability (Derringer-Suich)
# ---------------------------------------------------------------------------
def pred(p, xx):          # average over blocks (Block = 0)
    return model_matrix(np.atleast_2d(xx), np.zeros(1)) @ p

def d_max(y, L, T, s=1.0):         # larger is better
    return np.clip((y - L) / (T - L), 0, 1)**s
def d_min(y, T, U, t=1.0):         # smaller is better
    return np.clip((U - y) / (U - T), 0, 1)**t

def D(xx):
    d1 = d_max(pred(pS, xx), 3.0, 4.5)
    d2 = d_min(pred(pB, xx), 36.0, 40.0)
    return float(np.sqrt(d1 * d2)[0])

cons = {"type": "ineq", "fun": lambda xx: a**2 - xx @ xx}   # stay inside the CCD sphere
rng = np.random.default_rng(1)
best = None
for s0 in rng.uniform(-1, 1, (40, 3)):                       # multistart
    res = optimize.minimize(lambda xx: -D(xx), s0, method="SLSQP", constraints=[cons])
    if res.success and (best is None or -res.fun > -best.fun):
        best = res
xo = best.x
print("\n================ Desirability ================")
print("optimum (coded) x =", np.round(xo, 3), " |x| =", round(np.linalg.norm(xo), 3))
print("optimum (natural): T_b = %.1f degC, w = %.1f %%, N = %.0f rpm" % tuple(X0 + xo*dX))
yS, yB = pred(pS, xo)[0], pred(pB, xo)[0]
print(f"SEI = {yS:.3f}, BI = {yB:.2f}, d_SEI = {d_max(yS,3,4.5):.3f}, "
      f"d_BI = {d_min(yB,36,40):.3f}, D = {-best.fun:.3f}")
# SEI-only optimum inside the sphere, for comparison
resS = max((optimize.minimize(lambda xx: -pred(pS, xx)[0], s0, method="SLSQP", constraints=[cons])
            for s0 in rng.uniform(-1, 1, (20, 3))), key=lambda r: -r.fun)
print("SEI-only optimum (coded):", np.round(resS.x, 3), " SEI = %.3f, BI = %.2f"
      % (-resS.fun, pred(pB, resS.x)[0]))

# ---------------------------------------------------------------------------
# 6. Prediction intervals at the recommended point (confirmation runs)
# ---------------------------------------------------------------------------
x0 = model_matrix(np.atleast_2d(xo), np.zeros(1))[0]
for nm, p, MSE, dfE, XtXi in [("SEI", pS, MSE_S, dfE_S, XtXi_S), ("BI", pB, MSE_B, dfE_B, XtXi_B)]:
    yh = x0 @ p; tq = stats.t.ppf(0.975, dfE)
    half = tq * np.sqrt(MSE * (1 + x0 @ XtXi @ x0))
    print(f"95% prediction interval for a confirmation run, {nm}: {yh:.2f} +/- {half:.2f}")

# ---------------------------------------------------------------------------
# 7. Figure: overlaid contours in the (x1, x2) plane at the optimal x3
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
g = np.linspace(-a, a, 121); G1, G2 = np.meshgrid(g, g)
P = np.column_stack([G1.ravel(), G2.ravel(), np.full(G1.size, xo[2])])
ZS = (model_matrix(P, np.zeros(len(P))) @ pS).reshape(G1.shape)
ZB = (model_matrix(P, np.zeros(len(P))) @ pB).reshape(G1.shape)
fig, ax = plt.subplots(figsize=(6, 5))
cs = ax.contour(G1, G2, ZS, levels=np.arange(2.4, 4.8, 0.2), colors="tab:blue")
ax.clabel(cs, fmt="%.1f")
cb = ax.contour(G1, G2, ZB, levels=[36, 40], colors="tab:orange", linestyles="--")
ax.clabel(cb, fmt="BI %.0f")
ax.plot(*xo[:2], "k*", ms=12)
ax.set_xlabel("x1 (barrel temperature, coded)"); ax.set_ylabel("x2 (feed moisture, coded)")
ax.set_title(f"SEI (solid) and BI (dashed), x3 = {xo[2]:.2f}")
plt.tight_layout(); plt.show()
