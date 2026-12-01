"""Exp 19: do the log-space circles of a, b and ab exist at '=' in this repo's 4-shot `a*b=` format? CPU, from the cached
residuals (hidden_states[l] = stream entering layer l). Joint unique held-out shares at 10 c/d vs 7/13 c/d controls, on
all 2210 problems and on the independent grid a in 10..31 x b in 2..31; a frequency sweep at the peak layer; and the
product circle's planes (fit on all problems) saved for the intervention experiments."""
import json, numpy as np, torch
from circles import ALL, split, unique_shares, fit_circle, cols, held_out_r2

H = np.load("results/cache/acts_eq_all.npy", mmap_mode="r")  # 33 x 2210 x 4096
grid = [i for i, (a, b) in enumerate(ALL) if a <= 31 and b <= 31]
sets = {"all": list(range(len(ALL))), "grid": grid}
res = {k: {} for k in sets}
for name, idx in sets.items():
    pairs = [ALL[i] for i in idx]; tr = split(len(idx))
    for l in range(1, 33):
        X = torch.tensor(H[l][idx], dtype=torch.float64)
        res[name][l] = {c: unique_shares(X, pairs, tr, c) for c in (10, 7, 13)}
    print(name, len(idx), flush=True)
    for l in range(13, 33):
        r = res[name][l]; print(l, " ".join(f"{k}={r[10][k]:.3f}({max(r[7][k], r[13][k]):.3f})" for k in ("a", "b", "ab")))
# frequency sweep for the product circle alone at layers 18, 20, 22 (all problems)
P = np.array([a * b for a, b in ALL]); tr = split(len(ALL)); one = torch.ones(len(ALL), 1, dtype=torch.float64)
freqs = [3 + 0.5 * i for i in range(55)]; sweep = {}
for l in (18, 20, 22, 24):
    X = torch.tensor(H[l], dtype=torch.float64)
    sweep[l] = [held_out_r2(X, tr, torch.cat([one, cols(P, c)], 1)) for c in freqs]
    top = sorted(zip(sweep[l], freqs), reverse=True)[:4]; print("sweep", l, [(round(f, 1), round(s, 3)) for s, f in top])
# planes for interventions (fit on all problems; held-out use in later exps splits by problem anyway)
planes = {}
for l in range(14, 32):
    X = torch.tensor(H[l], dtype=torch.float64)
    for nm, x in (("ab", P), ("a", np.array([a for a, _ in ALL])), ("b", np.array([b for _, b in ALL]))):
        m, coef, B = fit_circle(X, x)
        planes[f"{nm}_{l}_mean"], planes[f"{nm}_{l}_coef"], planes[f"{nm}_{l}_basis"] = m.numpy(), coef.numpy(), B.numpy()
np.savez("results/cache/circles.npz", **planes)
json.dump(dict(shares=res, sweep=sweep, freqs=freqs, n_grid=len(grid)), open("results/log_circles.json", "w"))
