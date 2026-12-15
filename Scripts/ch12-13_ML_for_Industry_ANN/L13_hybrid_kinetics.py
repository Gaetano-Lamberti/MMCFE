"""
Lesson 13 - Example 13.5.1: Hybrid kinetics (white, grey and black box)

Known truth (used only to generate the data and to judge the models):
    dC/dt = -k(T) C - alpha C^2,   k(T) = k0 exp(-Ea/(R T))
The modeler knows only the first-order term.

Models
    WB-0   true structure, true parameters (noise floor)
    WB-A   first order, literature parameters (no fit)
    WB-B   first order, k0 and Ea fitted
    WB-C   order n, k0, Ea, n fitted
    WB-D   true structure, k0, Ea, alpha fitted
    GB-1   dC/dt = -[k(T) + g_ML(T,C)] C, k from literature, ANN 2-5-1 trained
           through the ODE solver on the measured C
    GB-2   as GB-1, but k0 and Ea fitted together with the ANN
    GB-3   ANN trained in two steps on rates estimated by finite differences
    GB-4   random forest trained in two steps (same targets as GB-3)
    BB-5, BB-10  ANN (T, t) -> C with 5 and 10 hidden neurons
Notation as in the slides: p = parameter vector.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from sklearn.ensemble import RandomForestRegressor
import time, json
T0 = time.perf_counter()

rng = np.random.default_rng(13)
R = 8.314
k0_true, Ea_true, alpha_true = 1.0e6, 45000.0, 0.02   # 1/min, J/mol, L/(mol min)
C0, sigma_r = 1.0, 0.02                               # mol/L, relative noise
T_set = np.linspace(305, 350, 10)                     # K
t_set = np.arange(0, 60, 3.0)                         # min, 20 times
Tref = 0.5 * (T_set.min() + T_set.max())              # reference temperature

def k_arr(T, k0, Ea):
    return k0 * np.exp(-Ea / (R * T))

def C_true_fun(T, t, k0=k0_true, Ea=Ea_true, a=alpha_true):
    k = k_arr(T, k0, Ea); e = np.exp(-k * t)
    return k * C0 * e / (k + a * C0 * (1 - e))          # Bernoulli: analytical

# ------------------------------------------------------------------ data
TT, tt = np.meshgrid(T_set, t_set, indexing="ij")
T, t = TT.ravel(), tt.ravel()
Ctrue = C_true_fun(T, t)
Cexp = Ctrue * (1 + sigma_r * rng.standard_normal(Ctrue.size))
N = Cexp.size
np.savetxt("E13_1_kinetics.csv", np.c_[T, t, Cexp], delimiter=",",
           header="T_K,t_min,C_exp_mol_per_L", comments="", fmt="%.4f")

def stats(Chat, P):
    sse = float(np.sum((Cexp - Chat) ** 2)); rmse = np.sqrt(sse / N)
    aicc = N * np.log(sse / N) + 2 * P + 2 * P * (P + 1) / (N - P - 1)
    rmse_true = np.sqrt(np.mean((Chat - Ctrue) ** 2))
    return dict(P=P, SSE=sse, RMSE=rmse, AICc=aicc, RMSE_true=rmse_true)

# parametrisation with reference temperature: p = [ln k(Tref), Ea]
def k_ref(p, T):
    return np.exp(p[0] - p[1] / R * (1 / T - 1 / Tref))
def k0_of(p):
    return np.exp(p[0] + p[1] / (R * Tref))

def ci95(res, P):
    J = res.jac; s2 = np.sum(res.fun ** 2) / (N - P)
    cov = s2 * np.linalg.inv(J.T @ J); return 1.96 * np.sqrt(np.diag(cov))

results, params = {}, {}

# WB-0 and WB-A (no fit)
results["WB-0"] = stats(Ctrue, 0)
CA = C0 * np.exp(-k_arr(T, k0_true, Ea_true) * t)
results["WB-A"] = stats(CA, 0)

# WB-B first order fitted
fB = lambda p, T, t: C0 * np.exp(-k_ref(p, T) * t)
p_start = [np.log(k_arr(Tref, k0_true, Ea_true)), Ea_true]
rB = least_squares(lambda p: fB(p, T, t) - Cexp, p_start, method="lm", x_scale=[1, 1e4])
results["WB-B"] = stats(fB(rB.x, T, t), 2)
params["WB-B"] = dict(k0=k0_of(rB.x), Ea=rB.x[1], ci=ci95(rB, 2).tolist())

# WB-C order n
def fC(p, T, t):
    k = k_ref(p, T); n = p[2]
    val = np.maximum(C0 ** (1 - n) - (1 - n) * k * t, 1e-12)
    return val ** (1 / (1 - n))
rC = least_squares(lambda p: fC(p, T, t) - Cexp, list(rB.x) + [1.3], method="lm", x_scale=[1, 1e4, 0.1])
results["WB-C"] = stats(fC(rC.x, T, t), 3)
params["WB-C"] = dict(k0=k0_of(rC.x), Ea=rC.x[1], n=rC.x[2], ci=ci95(rC, 3).tolist())

# WB-D true structure fitted
def fD(p, T, t):
    k = k_ref(p, T); a = p[2]; e = np.exp(-k * t)
    return k * C0 * e / (k + a * C0 * (1 - e))
rD = least_squares(lambda p: fD(p, T, t) - Cexp, list(rB.x) + [0.01], method="lm", x_scale=[1, 1e4, 0.01])
results["WB-D"] = stats(fD(rD.x, T, t), 3)
params["WB-D"] = dict(k0=k0_of(rD.x), Ea=rD.x[1], alpha=rD.x[2], ci=ci95(rD, 3).tolist())

# ------------------------------------------------------------------ ANN helpers
H = 5
def zT(T): return (T - Tref) / 22.5                    # scaled inputs in [-1, 1]
def zC(C): return 2 * C - 1
def ann(w, x1, x2, H=H):
    W1 = w[:2 * H].reshape(H, 2); b1 = w[2 * H:3 * H]; v = w[3 * H:4 * H]; c = w[4 * H]
    a = np.tanh(np.outer(x1, W1[:, 0]) + np.outer(x2, W1[:, 1]) + b1)
    return a @ v + c
P_ann = 4 * H + 1                                       # 21 parameters

def g_ML(w, T, C):                                      # correction to k, 1/min
    return 0.01 * ann(w, zT(T), zC(C))

# fixed-step RK4 on all temperatures at once (used for training), batched over
# several parameter vectors so that the finite-difference Jacobian costs one pass
DT = 0.5
nsub = int(round(3.0 / DT))
def ann_batch(Wb, x1, x2, H=H):
    # Wb: (S, 4H+1); x1, x2: (S, n) -> (S, n)
    W1 = Wb[:, :2 * H].reshape(-1, H, 2); b1 = Wb[:, 2 * H:3 * H]; v = Wb[:, 3 * H:4 * H]; c = Wb[:, 4 * H]
    a = np.tanh(x1[:, :, None] * W1[:, None, :, 0] + x2[:, :, None] * W1[:, None, :, 1] + b1[:, None, :])
    return np.einsum("snh,sh->sn", a, v) + c[:, None]
def simulate_batch(Wb, kT):
    # kT: (S, nT) rate constants; returns (S, N)
    S = Wb.shape[0]; zt_ = np.broadcast_to(zT(T_set), (S, T_set.size))
    C = np.full((S, T_set.size), C0); out = [C.copy()]
    f = lambda C: -(kT + 0.01 * ann_batch(Wb, zt_, zC(C))) * C
    for _ in range(t_set.size - 1):
        for _ in range(nsub):
            k1 = f(C); k2 = f(C + DT / 2 * k1); k3 = f(C + DT / 2 * k2); k4 = f(C + DT * k3)
            C = C + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(C.copy())
    return np.stack(out, axis=2).reshape(S, -1)
def simulate_gb(w, kfun):
    return simulate_batch(np.atleast_2d(w), np.atleast_2d(kfun(T_set)))[0]
def fd_jac(fun_batch, x, h=1e-6):
    X = np.vstack([x] + [x + h * max(1, abs(xi)) * e for xi, e in zip(x, np.eye(x.size))])
    F = fun_batch(X); steps = np.array([h * max(1, abs(xi)) for xi in x])
    return ((F[1:] - F[0]) / steps[:, None]).T
k_lit = lambda Tv: k_arr(Tv, k0_true, Ea_true)

kT_lit = k_lit(T_set)[None, :]
gb1_batch = lambda Wb: simulate_batch(Wb, np.repeat(kT_lit, Wb.shape[0], 0)) - Cexp
def fit_gb1(seed):
    w0 = np.random.default_rng(seed).normal(0, 0.5, P_ann)
    return least_squares(lambda w: gb1_batch(w[None])[0], w0, jac=lambda w: fd_jac(gb1_batch, w),
                         method="lm", max_nfev=3000)
# GB-2 residuals: k(Tref), Ea fitted together with the ANN
def gb2_batch(Q):
    kT = np.exp(Q[:, [0]] - Q[:, [1]] / R * (1 / T_set[None, :] - 1 / Tref))
    return simulate_batch(Q[:, 2:], kT) - Cexp
res_gb2 = lambda q: gb2_batch(q[None])[0]
jac_gb2 = lambda q: fd_jac(gb2_batch, q)
import os
if os.path.exists("cache_gb.npz"):
    z = np.load("cache_gb.npz", allow_pickle=True)
    w_gb1, q2, spread = z["w_gb1"], z["q2"], [tuple(r) for r in z["spread"]]
    results["GB-1"] = stats(simulate_gb(w_gb1, k_lit), P_ann)
    results["GB-2"] = stats(res_gb2(q2) + Cexp, P_ann + 2)
    params["GB-2"] = dict(k0=k0_of(q2[:2]), Ea=q2[1], restarts=spread)
else:
    best = min((fit_gb1(s) for s in range(4)), key=lambda r: r.cost)
    print("GB-1 done", time.perf_counter() - T0, flush=True)
    w_gb1 = best.x
    results["GB-1"] = stats(simulate_gb(w_gb1, k_lit), P_ann)

    # GB-2: k(Tref), Ea fitted together with the ANN
    best2 = None
    for s in range(3):
        q0 = np.r_[np.log(k_lit(Tref)), Ea_true, np.random.default_rng(100 + s).normal(0, 0.5, P_ann)]
        r = least_squares(res_gb2, q0, jac=jac_gb2, method="lm", max_nfev=3000,
                          x_scale=np.r_[1, 1e4, np.ones(P_ann)])
        if best2 is None or r.cost < best2.cost: best2 = r
    q2 = best2.x
    results["GB-2"] = stats(res_gb2(q2) + Cexp, P_ann + 2)
    params["GB-2"] = dict(k0=k0_of(q2[:2]), Ea=q2[1])
    # spread of k0, Ea over the restarts with similar SSE (identifiability)
    spread = []
    for s in range(4):
        q0 = np.r_[np.log(k_lit(Tref)) + np.random.default_rng(200 + s).normal(0, 0.5),
                   Ea_true * (1 + 0.3 * np.random.default_rng(300 + s).normal()),
                   np.random.default_rng(400 + s).normal(0, 0.5, P_ann)]
        r = least_squares(res_gb2, q0, jac=jac_gb2, method="lm", max_nfev=3000, x_scale=np.r_[1, 1e4, np.ones(P_ann)])
        spread.append((float(np.sum(r.fun ** 2)), float(k0_of(r.x[:2])), float(r.x[1])))
    params["GB-2"]["restarts"] = spread
    print("GB-2 done", time.perf_counter() - T0, flush=True)

    np.savez("cache_gb.npz", w_gb1=w_gb1, q2=q2, spread=np.array(spread))

# GB-1b: same structure, but the correction depends on C only (physical hypothesis:
# the missing mechanism is not thermally activated in the range); ANN 1-5-1, 16 parameters
P1 = 3 * H + 1
def ann1_batch(Wb, x):
    W = Wb[:, :H]; b = Wb[:, H:2 * H]; v = Wb[:, 2 * H:3 * H]; c = Wb[:, 3 * H]
    return np.einsum("snh,sh->sn", np.tanh(x[:, :, None] * W[:, None, :] + b[:, None, :]), v) + c[:, None]
def simulate_batch1(Wb, kT):
    S = Wb.shape[0]; C = np.full((S, T_set.size), C0); out = [C.copy()]
    f = lambda C: -(kT + 0.01 * ann1_batch(Wb, zC(C))) * C
    for _ in range(t_set.size - 1):
        for _ in range(nsub):
            k1 = f(C); k2 = f(C + DT / 2 * k1); k3 = f(C + DT / 2 * k2); k4 = f(C + DT * k3)
            C = C + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(C.copy())
    return np.stack(out, axis=2).reshape(S, -1)
gb1b_batch = lambda Wb: simulate_batch1(Wb, np.repeat(kT_lit, Wb.shape[0], 0)) - Cexp
if os.path.exists("cache_gb1b.npz"):
    w_gb1b = np.load("cache_gb1b.npz")["w"]
else:
    fits = [least_squares(lambda w: gb1b_batch(w[None])[0], np.random.default_rng(700 + s_).normal(0, 0.5, P1),
                          jac=lambda w: fd_jac(gb1b_batch, w), method="lm", max_nfev=3000) for s_ in range(4)]
    w_gb1b = min(fits, key=lambda r: r.cost).x
    np.savez("cache_gb1b.npz", w=w_gb1b)
results["GB-1b"] = stats(gb1b_batch(w_gb1b[None])[0] + Cexp, P1)
print("GB-1b done", time.perf_counter() - T0, flush=True)

# Weight decay (L12, (22)): residuals augmented with sqrt(lam) p_ML; lam chosen by 5-fold CV
# grouped by temperature (script lam_cv.py): CV RMSE 0.0126 / 0.0102 / 0.0095 for lam =
# 1e-5 / 1e-4 / 1e-3 with ANN(T, C); 0.0098 / 0.0095 / 0.0095 with ANN(C)  ->  lam = 1e-3
lam = 1e-3
def fit_reg(batch, P, seeds=(900, 901), tag=""):
    fn = f"cache_reg_{tag}.npy"
    if os.path.exists(fn): return np.load(fn)
    fb = lambda Wb: np.hstack([batch(Wb), np.sqrt(lam) * Wb]); best = None
    for sd in seeds:
        r = least_squares(lambda w: fb(w[None])[0], np.random.default_rng(sd).normal(0, 0.5, P),
                          jac=lambda w: fd_jac(fb, w), method="lm", max_nfev=2000)
        if best is None or r.cost < best.cost: best = r
    np.save(fn, best.x); return best.x
w_gb1r = fit_reg(gb1_batch, P_ann, tag="TC")
w_gb1br = fit_reg(gb1b_batch, P1, tag="C")
results["GB-1r"] = stats(gb1_batch(w_gb1r[None])[0] + Cexp, P_ann)
results["GB-1br"] = stats(gb1b_batch(w_gb1br[None])[0] + Cexp, P1)
print("regularized done", time.perf_counter() - T0, flush=True)

# ------------------------------------------------------------------ two-step targets
# rates from central finite differences of the measured C (one-sided at the ends)
Cm = Cexp.reshape(T_set.size, t_set.size)
dCdt = np.gradient(Cm, t_set, axis=1)
kt_mat = k_lit(T_set)[:, None]
g_hat = (-dCdt / np.maximum(Cm, 1e-3) - kt_mat).ravel()          # target for g_ML
g_exact = (alpha_true * Ctrue)                                   # true correction alpha*C
mask = Cexp > 0.05                                               # avoid division by tiny C

def ann_fit_direct(seed):
    w0 = np.random.default_rng(seed).normal(0, 0.5, P_ann)
    return least_squares(lambda w: g_ML(w, T[mask], Cexp[mask]) - g_hat[mask], w0, method="lm")
w_gb3 = min((ann_fit_direct(s) for s in range(8)), key=lambda r: r.cost).x

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0)
rf.fit(np.c_[T[mask], Cexp[mask]], g_hat[mask])

# integrate GB-3 / GB-4 with an adaptive solver and count function evaluations
def integrate(gfun, Tv, tgrid, rtol=1e-6, atol=1e-9):
    kk = k_lit(Tv)
    sol = solve_ivp(lambda tt_, C: -(kk + gfun(Tv, C)) * C, (0, tgrid[-1]), [C0],
                    t_eval=tgrid, method="RK45", rtol=rtol, atol=atol)
    return sol.y[0], sol.nfev

def run_model(gfun, Tlist=T_set, tgrid=t_set):
    Cs, nf = [], 0
    for Tv in Tlist:
        c, n = integrate(gfun, Tv, tgrid); Cs.append(c); nf += n
    return np.array(Cs).ravel(), nf

g_ann1 = lambda Tv, C: g_ML(w_gb1, np.atleast_1d(Tv), np.atleast_1d(C))
g_ann1b = lambda Tv, C: 0.01 * ann1_batch(w_gb1b[None], zC(np.atleast_1d(C) * np.ones_like(np.atleast_1d(Tv), dtype=float))[None])[0]
g_ann1r = lambda Tv, C: g_ML(w_gb1r, np.atleast_1d(Tv), np.atleast_1d(C))
g_ann1br = lambda Tv, C: 0.01 * ann1_batch(w_gb1br[None], zC(np.atleast_1d(C) * np.ones_like(np.atleast_1d(Tv), dtype=float))[None])[0]
g_ann3 = lambda Tv, C: g_ML(w_gb3, np.atleast_1d(Tv), np.atleast_1d(C))
g_rf = lambda Tv, C: rf.predict(np.c_[np.broadcast_arrays(np.atleast_1d(Tv), np.atleast_1d(C))].T if False else np.column_stack(np.broadcast_arrays(np.atleast_1d(Tv), np.atleast_1d(C))))
g_true = lambda Tv, C: alpha_true * np.atleast_1d(C)

nfev, cpu = {}, {}
for name, gf in [("GB-1", g_ann1), ("GB-1r", g_ann1r), ("GB-3", g_ann3), ("GB-4", g_rf), ("WB-0", g_true)]:
    t0 = time.perf_counter(); Cm_, nf = run_model(gf); cpu[name] = time.perf_counter() - t0
    nfev[name] = nf
    if name in ("GB-3", "GB-4"):
        results[name] = stats(Cm_, P_ann if name == "GB-3" else -1)
    if name == "GB-1":
        results["GB-1"]["check_solve_ivp"] = float(np.max(np.abs(Cm_ - simulate_gb(w_gb1, k_lit))))
results["GB-4"]["P"] = "200 trees"
results["GB-4"]["AICc"] = None

# ------------------------------------------------------------------ black box ANN (T, t) -> C
def zt(tv): return tv / 28.5 - 1
def fit_bb(Hn, seeds=4):
    P = 4 * Hn + 1
    def f(w, Tv, tv): return ann(w, zT(Tv), zt(tv), H=Hn)
    best = None
    for s in range(seeds):
        w0 = np.random.default_rng(500 + s).normal(0, 0.5, P)
        r = least_squares(lambda w: f(w, T, t) - Cexp, w0, method="lm", max_nfev=4000)
        if best is None or r.cost < best.cost: best = r
    return best.x, P, f
bb = {}
for Hn in (5, 10):
    w, P, f = fit_bb(Hn)
    results["BB-%d" % Hn] = stats(f(w, T, t), P); bb[Hn] = (w, f)

# ------------------------------------------------------------------ extrapolation (known truth)
T_out = np.array([290.0, 365.0]); t_out = np.arange(0, 91, 3.0)
def rmse_true_out(predict):
    errs = {}
    for Tv in T_out:
        errs["T=%d" % Tv] = float(np.sqrt(np.mean((predict(Tv, t_out) - C_true_fun(Tv, t_out)) ** 2)))
    # inside the T range but longer times (60-90 min) at T = 305 K
    tl = np.arange(60, 91, 3.0)
    errs["t>60 @305"] = float(np.sqrt(np.mean((predict(305.0, tl) - C_true_fun(305.0, tl)) ** 2)))
    return errs
def pred_ode(gf):
    return lambda Tv, tv: integrate(gf, Tv, tv if tv[0] == 0 else np.r_[0, tv])[0][(0 if tv[0] == 0 else 1):]
ext = {
    "WB-A": rmse_true_out(lambda Tv, tv: C0 * np.exp(-k_lit(Tv) * tv)),
    "WB-B": rmse_true_out(lambda Tv, tv: fB(rB.x, Tv, tv)),
    "WB-C": rmse_true_out(lambda Tv, tv: fC(rC.x, Tv, tv)),
    "WB-D": rmse_true_out(lambda Tv, tv: fD(rD.x, Tv, tv)),
    "GB-1": rmse_true_out(pred_ode(g_ann1)),
    "GB-1b": rmse_true_out(pred_ode(g_ann1b)),
    "GB-1r": rmse_true_out(pred_ode(g_ann1r)),
    "GB-1br": rmse_true_out(pred_ode(g_ann1br)),
    "GB-4": rmse_true_out(pred_ode(g_rf)),
    "BB-5": rmse_true_out(lambda Tv, tv: bb[5][1](bb[5][0], np.full_like(tv, Tv), tv)),
    "BB-10": rmse_true_out(lambda Tv, tv: bb[10][1](bb[10][0], np.full_like(tv, Tv), tv)),
}

# learned correction vs truth on a grid inside the data
Cg = np.linspace(0.1, 1, 10)
corr = {name: float(np.sqrt(np.mean([(gf(Tv, Cg) - alpha_true * Cg) ** 2 for Tv in T_set])))
        for name, gf in [("GB-1", g_ann1), ("GB-1b", g_ann1b), ("GB-1r", g_ann1r), ("GB-1br", g_ann1br), ("GB-3", g_ann3), ("GB-4", g_rf)]}

RENAME = {"GB-1": "GB-1", "GB-1r": "GB-2", "GB-1br": "GB-3", "GB-2": "GB-4", "GB-3": "GB-5", "GB-4": "GB-6"}
LABEL = {"GB-1": "ANN(T,C), lam = 0", "GB-2": "ANN(T,C), lam = 1e-3", "GB-3": "ANN(C), lam = 1e-3",
         "GB-4": "k0, Ea fitted + ANN(T,C)", "GB-5": "two-step ANN(T,C)", "GB-6": "two-step RF(T,C)"}
ren = lambda d: {RENAME.get(k, k): v for k, v in d.items() if k != "GB-1b"}
results, ext, nfev, cpu = ren(results), ren(ext), ren(nfev), ren(cpu)
corr = ren(corr); params = ren(params)
out = dict(true=dict(k0=k0_true, Ea=Ea_true, alpha=alpha_true, Tref=Tref),
           results=results, params=params, nfev=nfev, cpu=cpu, extrapolation=ext,
           correction_rmse=corr,
           second_order_share=dict(T305=alpha_true / (k_lit(305) + alpha_true),
                                   T350=alpha_true / (k_lit(350) + alpha_true)))
json.dump(out, open("L13_kinetics_results.json", "w"), indent=1, default=float)
np.savez("L13_kinetics_models.npz", w_gb1=w_gb1, w_gb1b=w_gb1b, w_gb3=w_gb3, q2=q2, pB=rB.x, pC=rC.x, pD=rD.x,
         w_bb5=bb[5][0], w_bb10=bb[10][0])
import pickle; pickle.dump(rf, open("rf.pkl", "wb"))

print(f"second-order share of the initial rate: 305 K {out['second_order_share']['T305']:.2f}, "
      f"350 K {out['second_order_share']['T350']:.2f}")
print(f"{'model':6s} {'P':>9s} {'SSE':>9s} {'RMSE':>8s} {'AICc':>9s} {'RMSE_true':>9s}")
for k_, v in results.items():
    a = "" if v["AICc"] is None else f"{v['AICc']:9.1f}"
    print(f"{k_:6s} {str(v['P']):>9s} {v['SSE']:9.5f} {v['RMSE']:8.5f} {a:>9s} {v['RMSE_true']:9.5f}")
print("params", json.dumps(params, indent=1, default=float))
print("nfev", nfev, "cpu", {k: round(v, 3) for k, v in cpu.items()})
print("extrapolation", json.dumps(ext, indent=1))
print("correction rmse", corr)
