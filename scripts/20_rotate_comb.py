"""Exp 20: rotate the 10 c/d product circle at '=' and align, remove, or keep the modular comb.
Prediction from the two-code picture: rotation alone mostly collapses (comb disagrees with the rotated magnitude);
rotation + comb for the target T = round(ab * 10^(shift/10)) lands on T; rotation with the comb removed slides smoothly
but loses the units digit. Circle plane refit on a random half of the problems; tested on the other half."""
import json, numpy as np, torch
from common import load, prompt, answer_id
from groups import load_groups, cache_acts
from circles import ALL, split, fit_circle, layer_hook, rotate_fn

LAYER = 21
SHIFTS = [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]
tok, model = load(); torch.set_grad_enabled(False)
G = load_groups()
P = np.array([a * b for a, b in ALL]); tr = split(len(ALL)).numpy()
H = np.load("results/cache/acts_eq_all.npy", mmap_mode="r")
mean, coef, basis = fit_circle(torch.tensor(H[LAYER][tr], dtype=torch.float64), P[tr])
ids = torch.tensor([tok(prompt(a, b)).input_ids for a, b in ALL]).cuda()
num_ids = torch.tensor([answer_id(tok, n) for n in range(1000)]).cuda()
A = cache_acts(model, ids, G["modular"])
rng = np.random.default_rng(0)
test = np.where(~tr & (P >= 130) & (P <= 780))[0]; sub = rng.choice(test, min(400, len(test)), replace=False)
ids_s = ids[torch.tensor(sub).cuda()]; Ps = P[sub]; ops = np.array([ALL[i] for i in sub])


def class_means(m):
    out = {}
    for r in range(m):
        mask = P % m == r
        if mask.sum() >= 3: out[r] = {l: v[torch.tensor(mask).cuda()].mean(0) for l, v in A.items()}
    return out
CM = {10: class_means(10), 120: class_means(120)}
abl = {l: v.mean(0) for l, v in A.items()}


def run(shift, comb):
    """comb: None (untouched), 'ablate', or (m, targets)."""
    preds = []
    for i in range(0, len(sub), 100):
        n = min(100, len(sub) - i); hs = []
        if shift: hs.append(layer_hook(model, LAYER, rotate_fn(mean, coef, basis, shift)))
        if comb is not None:
            for l, idx in G["modular"].items():
                if comb == "ablate": vals = abl[l][None].expand(n, -1)
                else:
                    m, T = comb; vals = torch.stack([CM[m][t % m][l] for t in T[i:i + n]])
                def pre(mod, inp, idx=idx, vals=vals):
                    x = inp[0].clone(); x[:, -1, idx] = vals.to(x.dtype); return (x,)
                hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
        lg = model(ids_s[i:i + n]).logits[:, -1]
        [h.remove() for h in hs]
        preds.append(lg[:, num_ids].argmax(-1).cpu())
    return torch.cat(preds).numpy()


def stats(o, T, shift):
    shiftc = 10 * np.log10(np.maximum(o, 1) / Ps)
    collapse = (o == ops[:, 0]) | (o == ops[:, 1])
    return dict(exact_T=float((o == T).mean()), within2_T=float((np.abs(o - T) <= 2).mean()), units_T=float((o % 10 == T % 10).mean()),
                orig=float((o == Ps).mean()), collapse=float(collapse.mean()),
                slid=float(((o != Ps) & ~collapse & (np.abs(shiftc) < 1.5)).mean()),
                med_shift_cycles=float(np.median(shiftc[~collapse])) if (~collapse).any() else None,
                same_sign=float((np.sign(shiftc[(o != Ps) & ~collapse]) == np.sign(shift)).mean()) if ((o != Ps) & ~collapse).any() else None)


res = {"layer": LAYER, "n": len(sub), "clean": float((run(0, None) == Ps).mean())}
print("clean", res["clean"], flush=True)
for s in SHIFTS:
    T = np.rint(Ps * 10 ** (s / 10)).astype(int); r = {}
    ok120 = np.array([t % 120 in CM[120] for t in T])
    r["rotate"] = stats(run(s, None), T, s)
    r["rotate+comb10"] = stats(run(s, (10, T)), T, s)
    o = run(s, (120, np.where(ok120, T, Ps))); r["rotate+comb120"] = stats(o[ok120], T[ok120], s) if ok120.all() else None
    if not ok120.all():  # restrict stats to problems whose target class is populated
        Ps_all, ops_all = Ps, ops
        Ps, ops = Ps_all[ok120], ops_all[ok120]; r["rotate+comb120"] = stats(o[ok120], T[ok120], s); r["rotate+comb120"]["n"] = int(ok120.sum())
        Ps, ops = Ps_all, ops_all
    r["rotate+ablate_comb"] = stats(run(s, "ablate"), T, s)
    r["comb10_only"] = stats(run(0, (10, T)), T, s)
    res[s] = r
    for k, v in r.items(): print(s, k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
json.dump(res, open("results/rotate_comb.json", "w"), indent=1)
