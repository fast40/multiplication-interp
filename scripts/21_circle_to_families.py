"""Exp 21: does the log circle feed the magnitude family and not the modular family?
Rotate (or ablate) the product circle at L21 and read the two families' downstream neurons (layers >= 21) at '='.
Decoders fit on clean activations of the training half: ridge magnitude-family -> 10*log10(ab) (cycles), and
logistic modular-family -> ab mod 10. Under rotation by D, the magnitude decoder should shift by D while the modular
decoder keeps the original units digit. Control: the same per-problem displacement applied in a random plane."""
import json, numpy as np, torch
from sklearn.linear_model import RidgeCV, LogisticRegression
from common import load, prompt
from groups import load_groups
from circles import ALL, split, fit_circle, layer_hook, rotate_fn, ablate_fn, rotation

LAYER = 21
tok, model = load(); torch.set_grad_enabled(False)
G = {k: {l: v for l, v in g.items() if l >= LAYER} for k, g in load_groups().items()}
P = np.array([a * b for a, b in ALL]); tr = split(len(ALL)).numpy()
H = np.load("results/cache/acts_eq_all.npy", mmap_mode="r")
mean, coef, basis = fit_circle(torch.tensor(H[LAYER][tr], dtype=torch.float64), P[tr])
ids = torch.tensor([tok(prompt(a, b)).input_ids for a, b in ALL]).cuda()
te = np.where(~tr & (P >= 130) & (P <= 780))[0]
g = torch.Generator().manual_seed(1); rnd = torch.linalg.qr(torch.randn(4096, 2, generator=g, dtype=torch.float64))[0]


def control_fn(shift):
    """Displace each problem by the same in-plane vector the rotation would add, mapped into a random plane."""
    ch = (rotation(coef, basis, shift) - torch.eye(2, dtype=torch.float64)).float().cuda(); B = basis.float().cuda(); R = rnd.float().cuda(); mu = mean.float().cuda()
    return lambda x: x + ((x - mu) @ B) @ ch.T @ R.T


def acts(idx, fn=None):
    out = {k: {l: [] for l in G[k]} for k in G}
    for i in range(0, len(idx), 128):
        hs = [layer_hook(model, LAYER, fn)] if fn else []
        for k in G:
            for l, nid in G[k].items():
                hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
                    lambda m, inp, k=k, l=l, nid=nid: out[k][l].append(inp[0][:, -1, nid].float().cpu())))
        model(ids[torch.tensor(idx[i:i + 128]).cuda()])
        [h.remove() for h in hs]
    return {k: torch.cat([torch.cat(v) for v in out[k].values()], 1).numpy() for k in G}


trn = np.where(tr)[0]
clean_tr, clean_te = acts(trn), acts(te)
logp = 10 * np.log10(P)
mag_dec = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(clean_tr["magnitude"], logp[trn])
mod_dec = LogisticRegression(max_iter=3000, C=0.1).fit(clean_tr["modular"], P[trn] % 10)
mag_dec2 = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(clean_tr["modular"], logp[trn])  # cross-check: log from modular
res = {"layer": LAYER, "n_test": len(te), "n_neurons": {k: int(clean_te[k].shape[1]) for k in G},
       "clean": dict(mag_dec_med_abs_err_cycles=float(np.median(np.abs(mag_dec.predict(clean_te["magnitude"]) - logp[te]))),
                     mod_dec_units_acc=float((mod_dec.predict(clean_te["modular"]) == P[te] % 10).mean()),
                     log_from_modular_med_abs_err=float(np.median(np.abs(mag_dec2.predict(clean_te["modular"]) - logp[te]))))}
print("clean", res["clean"], flush=True)
sd = {k: clean_te[k].std(0) + 1e-6 for k in G}
for name, fn_of in [("rotate", lambda s: rotate_fn(mean, coef, basis, s)), ("control", control_fn)]:
    for s in [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]:
        a = acts(te, fn_of(s))
        res[f"{name}_{s}"] = dict(
            mag_shift_cycles=float(np.median(mag_dec.predict(a["magnitude"]) - mag_dec.predict(clean_te["magnitude"]))),
            mod_units_orig=float((mod_dec.predict(a["modular"]) == P[te] % 10).mean()),
            mag_change_sd=float(np.mean(np.abs(a["magnitude"] - clean_te["magnitude"]) / sd["magnitude"])),
            mod_change_sd=float(np.mean(np.abs(a["modular"] - clean_te["modular"]) / sd["modular"])))
        print(name, s, res[f"{name}_{s}"], flush=True)
a = acts(te, ablate_fn(mean, basis))
res["ablate"] = dict(mag_dec_med_abs_err=float(np.median(np.abs(mag_dec.predict(a["magnitude"]) - logp[te]))),
                     mod_units_orig=float((mod_dec.predict(a["modular"]) == P[te] % 10).mean()),
                     mag_change_sd=float(np.mean(np.abs(a["magnitude"] - clean_te["magnitude"]) / sd["magnitude"])),
                     mod_change_sd=float(np.mean(np.abs(a["modular"] - clean_te["modular"]) / sd["modular"])))
print("ablate", res["ablate"])
json.dump(res, open("results/circle_to_families.json", "w"), indent=1)
