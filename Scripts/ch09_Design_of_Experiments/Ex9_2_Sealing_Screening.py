"""
Ex9_2_Sealing_Screening.py
Lesson 9 - Design of Experiments, Example 9.2
Screening of six factors with a 2^(6-2) fractional factorial (resolution IV, 16 runs):
seal strength of snack bags on a vertical form-fill-seal (VFFS) packaging line.

Factors (coded -1 / +1):
  A = jaw temperature          130 / 160 degC
  B = dwell time               0.30 / 0.60 s
  C = jaw pressure             2 / 4 bar
  D = film supplier            S1 / S2  (qualitative)
  E = cooling air              off / on (qualitative)
  F = line speed               40 / 60 bags/min
Generators: E = ABC, F = BCD  ->  defining relation I = ABCE = BCDF = ADEF
Response: seal strength y [N/15 mm]

The design is unreplicated: active effects are found with a half-normal plot
and Lenth's method (pseudo standard error).
Data are pseudo-experimental (known truth + noise) typed in for self-containment.
"""
import itertools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Design: full 2^4 in A, B, C, D (standard order) + generated columns E, F
# ---------------------------------------------------------------------------
base = np.array([[a, b, c, d] for d in (-1, 1) for c in (-1, 1)
                 for b in (-1, 1) for a in (-1, 1)], float)
A, B, C, D = base.T
E = A * B * C
F = B * C * D
Xf = np.column_stack([A, B, C, D, E, F])
y = np.array([13.0, 16.2, 14.4, 21.4, 14.0, 17.2, 15.2, 22.5,
              15.5, 18.2, 16.9, 24.7, 16.4, 18.7, 16.5, 23.8])
N = len(y)
letters = "ABCDEF"

# ---------------------------------------------------------------------------
# 2. Alias structure from the defining relation (words multiply mod 2)
# ---------------------------------------------------------------------------
def mult(w1, w2):
    """Product of two words: letters appearing twice cancel (A*A = I)."""
    s = set(w1) ^ set(w2)
    return "".join(sorted(s)) if s else "I"

gens = ["ABCE", "BCDF"]
defining = {"I"}
for r in range(1, len(gens) + 1):
    for combo in itertools.combinations(gens, r):
        w = "I"
        for g in combo:
            w = mult(w if w != "I" else "", g)
        defining.add(w)
print("Defining relation: I =", " = ".join(sorted(defining - {"I"}, key=len)))

def column(word):
    v = np.ones(N)
    for ch in word:
        v = v * Xf[:, letters.index(ch)]
    return v

# all words up to order 3, grouped in alias chains (same column up to sign)
chains = {}
for r in (1, 2, 3):
    for w in itertools.combinations(letters, r):
        w = "".join(w)
        key = tuple(column(w).astype(int))
        neg = tuple((-column(w)).astype(int))
        if key in chains:
            chains[key].append(w)
        elif neg in chains:
            chains[neg].append("-" + w)
        else:
            chains[key] = [w]
print(f"Estimable alias chains (up to 3-factor terms): {len(chains)}")

# ---------------------------------------------------------------------------
# 3. Effects (orthogonal columns: effect = 2 * column^T y / N)
# ---------------------------------------------------------------------------
labels, eff = [], []
for key, words in chains.items():
    col = np.array(key, float)
    labels.append(" = ".join(sorted(words, key=lambda s: (len(s.strip('-')), s))))
    eff.append(2 * col @ y / N)
eff = np.array(eff)
m = len(eff)

# ---------------------------------------------------------------------------
# 4. Lenth's method
# ---------------------------------------------------------------------------
s0 = 1.5 * np.median(np.abs(eff))
PSE = 1.5 * np.median(np.abs(eff)[np.abs(eff) < 2.5 * s0])
dfL = m / 3
ME = stats.t.ppf(0.975, dfL) * PSE
gamma = (1 + 0.95 ** (1 / m)) / 2
SME = stats.t.ppf(gamma, dfL) * PSE
print(f"\nm = {m} effects; s0 = {s0:.3f}; PSE = {PSE:.3f}; ME = {ME:.3f}; SME = {SME:.3f}")

order = np.argsort(-np.abs(eff))
print("\nEffect (alias chain)                  estimate   |t_PSE|")
for i in order:
    flag = "  <-- active (> SME)" if abs(eff[i]) > SME else ("  <-- > ME" if abs(eff[i]) > ME else "")
    print(f"{labels[i]:38s} {eff[i]:+8.3f}  {abs(eff[i])/PSE:6.2f}{flag}")
print(f"\nGrand mean = {y.mean():.3f}")

# ---------------------------------------------------------------------------
# 5. Half-normal plot
# ---------------------------------------------------------------------------
ae = np.sort(np.abs(eff))
q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
lab_sorted = [labels[i] for i in np.argsort(np.abs(eff))]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ae, q, "o", color="tab:blue")
for a_, q_, l_ in zip(ae, q, lab_sorted):
    if a_ > ME:
        ax.annotate(l_.split(" = ")[0] if "=" not in l_ else l_.split(" = ")[0] + " (= " + l_.split(" = ")[1] + ")",
                    (a_, q_), xytext=(-8, 4), textcoords="offset points", ha="right")
ax.axvline(ME, ls="--", color="tab:orange", label=f"ME = {ME:.2f}")
ax.axvline(SME, ls=":", color="tab:green", label=f"SME = {SME:.2f}")
ax.set_xlabel("|effect| [N/15 mm]")
ax.set_ylabel("half-normal quantile")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("Ex9_2_halfnormal.png", dpi=200)

# ---------------------------------------------------------------------------
# 6. Reduced model and confirmation prediction
# ---------------------------------------------------------------------------
Xr = np.column_stack([np.ones(N), A, B, D, A * B])
p_r, *_ = np.linalg.lstsq(Xr, y, rcond=None)
res = y - Xr @ p_r
s_r = np.sqrt(res @ res / (N - Xr.shape[1]))
print("\nReduced model y = p0 + pA*A + pB*B + pD*D + pAB*A*B :", np.round(p_r, 3),
      f" s = {s_r:.3f} (df = {N - Xr.shape[1]})")
for d in (-1, 1):
    x0 = np.array([1, 1, 1, d, 1])
    print(f"prediction at A=+1, B=+1, D={d:+d}: {x0 @ p_r:.2f} N/15 mm")
x0 = np.array([1, -1, -1, -1, 1])
print(f"prediction at A=-1, B=-1, D=-1 (worst): {x0 @ p_r:.2f} N/15 mm")
