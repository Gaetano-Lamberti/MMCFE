"""
Example_11_8_model_selection.py
Lesson 11 - Basics of Machine Learning, Example 11.8 (slides: section 9.8)

Pseudo-experimental quasi-periodic data, fitted with two families of models that are
linear in the parameters (Lesson 6):
  - polynomial of degree m in the scaled variable u = 2x - 1           P = m + 1
  - truncated Fourier series with K harmonics, period L = 1            P = 2K + 1
The hyperparameter (m or K) is chosen with three criteria:
  - coefficient of determination R^2 on the training data (it cannot choose),
  - corrected Akaike criterion AICc (Lesson 8),
  - 5-fold cross-validation RMSE (9.6).
A test set, kept aside from the start, is used once at the end.

Outputs: tables on screen, figures Fig_11_8_data.png, Fig_11_8_criteria.png, Fig_11_8_fits.png
"""
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ pseudo-experimental data
def f_true(x):
    """Known truth: two incommensurate frequencies plus a linear trend (quasi-periodic)."""
    return np.sin(2 * np.pi * x) + 0.5 * np.sin(2 * np.pi * 2.7 * x) + 0.5 * x

N, sigma, seed = 60, 0.10, 1
rng = np.random.default_rng(seed)
x = np.linspace(0, 1, N)                       # equally spaced: a designed experiment
y = f_true(x) + rng.normal(0, sigma, N)        # measurement error, standard deviation sigma

idx = rng.permutation(N)
n_test = N // 5                                # 20 % kept aside as test set
i_test, i_train = np.sort(idx[:n_test]), np.sort(idx[n_test:])
x_tr, y_tr, x_te, y_te = x[i_train], y[i_train], x[i_test], y[i_test]

# ------------------------------------------------------------------ the two families
L = 1.0                                        # period of the Fourier series


def X_poly(x, m):
    """Columns 1, u, u^2, ..., u^m with u = 2x - 1 in [-1, 1] (scaling, 9.4.5)."""
    u = 2 * x - 1
    return np.vander(u, m + 1, increasing=True)


def X_fourier(x, K):
    """Columns 1, cos(k w x), sin(k w x), k = 1..K, with w = 2 pi / L."""
    w = 2 * np.pi / L
    cols = [np.ones_like(x)]
    for k in range(1, K + 1):
        cols += [np.cos(k * w * x), np.sin(k * w * x)]
    return np.column_stack(cols)


def fit(X, y):
    """Linear least squares (Lesson 6)."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def cv_rmse(basis, h, x, y, n_folds=5, seed=3):
    """K-fold cross-validation: each fold is predicted by a model trained on the others."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), n_folds)
    err = []
    for fold in folds:
        keep = np.setdiff1d(np.arange(len(y)), fold)
        p = fit(basis(x[keep], h), y[keep])
        err += list(y[fold] - basis(x[fold], h) @ p)
    return rmse(err)


def evaluate(basis, hs):
    rows = []
    n = len(y_tr)
    for h in hs:
        X = basis(x_tr, h)
        p = fit(X, y_tr)
        r = y_tr - X @ p
        sse = float(r @ r)
        P = X.shape[1]
        R2 = 1 - sse / float(np.sum((y_tr - y_tr.mean())**2))
        aicc = n * np.log(sse / n) + 2 * P + 2 * P * (P + 1) / (n - P - 1)
        rows.append(dict(h=h, P=P, R2=R2, AICc=aicc, CV=cv_rmse(basis, h, x_tr, y_tr),
                         train=rmse(r), test=rmse(y_te - basis(x_te, h) @ p), p=p))
    return rows


families = {'Polynomial': (X_poly, range(0, 16), 'm'), 'Fourier': (X_fourier, range(0, 11), 'K')}
results = {name: evaluate(B, hs) for name, (B, hs, _) in families.items()}

# ------------------------------------------------------------------ tables
best = {}
for name, rows in results.items():
    hname = families[name][2]
    print(f'\n{name}')
    print(f"{hname:>3} {'P':>3} {'R2':>8} {'AICc':>9} {'RMSE_train':>11} {'RMSE_CV':>9} {'RMSE_test':>10}")
    for r in rows:
        print(f"{r['h']:3d} {r['P']:3d} {r['R2']:8.4f} {r['AICc']:9.2f} {r['train']:11.4f} {r['CV']:9.4f} {r['test']:10.4f}")
    b_aicc = min(rows, key=lambda r: r['AICc'])
    b_cv = min(rows, key=lambda r: r['CV'])
    best[name] = b_cv
    print(f"chosen by AICc: {hname} = {b_aicc['h']};  chosen by cross-validation: {hname} = {b_cv['h']};  "
          f"test RMSE of the chosen model: {b_cv['test']:.4f}  (sigma = {sigma})")

# ------------------------------------------------------------------ figures (English labels)
C_P, C_F = '#1F4FBF', '#E07B00'
xx = np.linspace(0, 1, 600)

fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
ax.plot(xx, f_true(xx), '--', color='0.35', lw=1.5, label='truth $f(x)$ (known only because the data are simulated)')
ax.plot(x_tr, y_tr, 'o', color='black', ms=5, label=f'training data ({len(y_tr)})')
ax.plot(x_te, y_te, 's', mfc='white', mec='#C00000', mew=1.6, ms=6, label=f'test data ({len(y_te)}, kept aside)')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc='lower left')
fig.tight_layout(); fig.savefig('Fig_11_8_data.png')

fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), dpi=200)
for name, col in (('Polynomial', C_P), ('Fourier', C_F)):
    rows = results[name]
    P = [r['P'] for r in rows]
    lab = f"{name} ({families[name][2]})"
    ax[0].plot(P, [r['R2'] for r in rows], '-o', color=col, ms=4, label=lab)
    ax[1].plot(P, [r['AICc'] for r in rows], '-o', color=col, ms=4, label=lab)
    ax[2].semilogy(P, [r['CV'] for r in rows], '-o', color=col, ms=4, label=f'{name}: cross-validation')
    ax[2].semilogy(P, [r['test'] for r in rows], ':', color=col, lw=1.5, label=f'{name}: test')
    for a, key in ((ax[1], 'AICc'), (ax[2], 'CV')):
        b = min(rows, key=lambda r: r[key])
        a.plot(b['P'], b[key], 'o', ms=12, mfc='none', mec=col, mew=2)
ax[2].axhline(sigma, color='0.4', lw=1, ls='--'); ax[2].text(1, sigma * 1.08, r'$\sigma$', color='0.3')
ax[0].set_title('$R^2$ on the training data'); ax[1].set_title('AICc'); ax[2].set_title('RMSE')
for a in ax:
    a.set_xlabel('number of parameters P'); a.grid(alpha=0.3, which='both')
ax[0].legend(fontsize=8, loc='lower right'); ax[2].legend(fontsize=7, loc='upper right')
fig.tight_layout(); fig.savefig('Fig_11_8_criteria.png')

xe = np.linspace(-0.15, 1.15, 800)
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
ax.axvspan(0, 1, color='0.93', zorder=0)
ax.text(0.5, -2.35, 'range of the data', ha='center', color='0.35', fontsize=9)
ax.plot(xe, f_true(xe), '--', color='0.35', lw=1.5, label='truth')
for name, col, B in (('Polynomial', C_P, X_poly), ('Fourier', C_F, X_fourier)):
    b = best[name]
    ax.plot(xe, B(xe, b['h']) @ b['p'], '-', color=col, lw=2, label=f"{name}, {families[name][2]} = {b['h']} (P = {b['P']})")
ax.plot(x_tr, y_tr, 'o', color='black', ms=3.5)
ax.set_ylim(-2.6, 2.8); ax.set_xlabel('x'); ax.set_ylabel('y'); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc='upper left')
fig.tight_layout(); fig.savefig('Fig_11_8_fits.png')
plt.show()
