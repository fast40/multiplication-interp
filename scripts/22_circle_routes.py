"""Exp 22: by which route does the L21 log circle reach the answer?
(A) Causal: rotate the circle by D = +-0.2 and measure the shift in logit(T) - logit(ab), T = round(ab*10^(D/10)), while
freezing (at clean values, at '=') one route at a time in layers >= 21: magnitude-family neurons, modular-family neurons,
all MLP outputs, all attention outputs. Share of the logit-difference shift that survives each freeze.
(B) Weights: share of each neuron's effective read vectors (gate, up, times the pre-MLP RMSNorm weight) lying in the
circle plane at its layer, per group, vs random neurons."""
import csv, json, numpy as np, torch
from pathlib import Path
from common import load, prompt, answer_id
from groups import load_groups
from circles import ALL, split, fit_circle, layer_hook, rotate_fn

LAYER = 21
tok, model = load(); torch.set_grad_enabled(False)
G = {k: {l: v for l, v in g.items() if l >= LAYER} for k, g in load_groups().items()}
P = np.array([a * b for a, b in ALL]); tr = split(len(ALL)).numpy()
H = np.load("results/cache/acts_eq_all.npy", mmap_mode="r")
mean, coef, basis = fit_circle(torch.tensor(H[LAYER][tr], dtype=torch.float64), P[tr])
ids = torch.tensor([tok(prompt(a, b)).input_ids for a, b in ALL]).cuda()
num_ids = torch.tensor([answer_id(tok, n) for n in range(1000)]).cuda()
te = np.where(~tr & (P >= 130) & (P <= 780))[0]
Ls = range(LAYER, 32)

# clean caches at '=' for the test problems
cache = {"mlp": {l: [] for l in Ls}, "attn": {l: [] for l in Ls}, "nrn": {l: [] for l in Ls}}
for i in range(0, len(te), 128):
    hs = []
    for l in Ls:
        hs.append(model.model.layers[l].mlp.register_forward_hook(lambda m, inp, out, l=l: cache["mlp"][l].append(out[:, -1].clone())))
        hs.append(model.model.layers[l].self_attn.register_forward_hook(lambda m, inp, out, l=l: cache["attn"][l].append(out[0][:, -1].clone())))
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, inp, l=l: cache["nrn"][l].append(inp[0][:, -1].clone())))
    model(ids[torch.tensor(te[i:i + 128]).cuda()]); [h.remove() for h in hs]
cache = {k: {l: torch.cat(v) for l, v in d.items()} for k, d in cache.items()}


def run(shift, freeze, tshift=None):
    tshift = shift if tshift is None else tshift
    lds = []
    for i in range(0, len(te), 128):
        sl = slice(i, i + 128); bi = torch.tensor(te[sl]).cuda(); hs = []
        if shift: hs.append(layer_hook(model, LAYER, rotate_fn(mean, coef, basis, shift)))
        for l in Ls:
            if freeze == "mlp":
                hs.append(model.model.layers[l].mlp.register_forward_hook(lambda m, inp, out, l=l, sl=sl: _set_last(out, cache["mlp"][l][sl])))
            if freeze == "attn":
                hs.append(model.model.layers[l].self_attn.register_forward_hook(lambda m, inp, out, l=l, sl=sl: (_set_last(out[0], cache["attn"][l][sl]),) + tuple(out[1:])))
            ks = [k for k in (["magnitude", "modular"] if freeze == "families" else [freeze]) if k in G and l in G[k]]
            if ks:
                idx = torch.cat([G[k][l] for k in ks])
                def pre(m, inp, l=l, sl=sl, idx=idx):
                    x = inp[0].clone(); x[:, -1, idx] = cache["nrn"][l][sl][:, idx]; return (x,)
                hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
        lg = model(ids[bi]).logits[:, -1, :].float()[:, num_ids].cpu().numpy(); [h.remove() for h in hs]
        Pb = P[te[sl]]; T = np.rint(Pb * 10 ** (tshift / 10)).astype(int)
        lds.append(lg[np.arange(len(Pb)), T] - lg[np.arange(len(Pb)), Pb])
    return np.concatenate(lds)


def _set_last(t, v):
    t = t.clone(); t[:, -1] = v; return t


res = {"layer": LAYER, "n": len(te), "A": {}}
for s in (-0.2, 0.2):
    clean = run(0, None, s)  # clean logit(T) - logit(ab), same T
    base = run(s, None) - clean
    r = {"clean_ld_mean": float(clean.mean()), "rotate_ld_shift_mean": float(base.mean())}
    for fz in ("magnitude", "modular", "families", "mlp", "attn"):
        d = run(s, fz) - run(0, fz, s)  # freeze alone (no rotation) changes nothing: clean values
        r[f"frac_kept_freeze_{fz}"] = float(d.mean() / base.mean())
    res["A"][s] = r; print(s, r, flush=True)

# (B) weights
CSV = Path.home() / "github/multiplication/experiments/04_periodogram_all_layers/all_layers.csv"
tenc = {}
if CSV.exists():
    for r in csv.DictReader(open(CSV)):
        if int(r["layer"]) >= LAYER and float(r["log_r2"]) >= 0.3 and abs(float(r["log_per_decade"]) - 10) < 0.5:
            tenc.setdefault(int(r["layer"]), []).append(int(r["neuron"]))
cls = json.load(open("results/neuron_classes.json"))
other = {}
for d in cls:
    if d["layer"] >= LAYER and not (d["type"] == "magnitude" or d["type"].startswith("mod")): other.setdefault(d["layer"], []).append(d["neuron"])
groups = {"magnitude": {l: v.tolist() for l, v in G["magnitude"].items()}, "modular": {l: v.tolist() for l, v in G["modular"].items()},
          "other": other, "10cpd(other repo, log R2>=0.3)": tenc}
rng = np.random.default_rng(0); groups["random"] = {l: rng.choice(14336, 200, replace=False).tolist() for l in Ls}
res["B"] = {}
for name, g in groups.items():
    fr = []
    for l, nn in g.items():
        if l >= 32: continue
        Bl = torch.tensor(fit_circle(torch.tensor(H[l][tr], dtype=torch.float64), P[tr])[2], dtype=torch.float32).cuda()
        nw = model.model.layers[l].post_attention_layernorm.weight.float()
        for W in (model.model.layers[l].mlp.gate_proj.weight, model.model.layers[l].mlp.up_proj.weight):
            w = W[torch.tensor(nn).cuda()].float() * nw
            fr.append(((w @ Bl).pow(2).sum(1) / w.pow(2).sum(1)).cpu().numpy())
    fr = np.concatenate(fr) if fr else np.array([np.nan])
    res["B"][name] = dict(n_read_vectors=int(len(fr)), median_plane_share=float(np.median(fr)), mean_plane_share=float(np.mean(fr)),
                          p90=float(np.percentile(fr, 90)))
    print(name, res["B"][name], flush=True)
json.dump(res, open("results/circle_routes.json", "w"), indent=1)

# (C) split the modular family by modulus, and list the shortlisted neurons that read the plane most
mods = {d["neuron"] + 100000 * d["layer"]: int(d["type"][3:]) for d in cls if d["type"].startswith("mod")}
two = lambda m: m in (100, 50, 25, 20)
for nm, keep in (("modular_two_digit(100,50,25,20)", two), ("modular_other_moduli", lambda m: not two(m))):
    G[nm] = {l: torch.tensor([n for n in v.tolist() if keep(mods[n + 100000 * l])]).cuda() for l, v in G["modular"].items()}
    G[nm] = {l: v for l, v in G[nm].items() if len(v)}
res["C"] = {"n": {k: int(sum(len(v) for v in G[k].values())) for k in G}}
for s in (-0.2, 0.2):
    clean = run(0, None, s); base = run(s, None) - clean
    res["C"][s] = {nm: float((run(s, nm) - run(0, nm, s)).mean() / base.mean()) for nm in ("modular_two_digit(100,50,25,20)", "modular_other_moduli")}
    print("C", s, res["C"][s], flush=True)
top = []
for d in cls:
    if d["layer"] < LAYER: continue
    l = d["layer"]; Bl = torch.tensor(fit_circle(torch.tensor(H[l][tr], dtype=torch.float64), P[tr])[2]).float().cuda()
    nw = model.model.layers[l].post_attention_layernorm.weight.float(); sh = 0
    for W in (model.model.layers[l].mlp.gate_proj.weight, model.model.layers[l].mlp.up_proj.weight):
        w = W[d["neuron"]].float() * nw; sh = max(sh, float((w @ Bl).pow(2).sum() / w.pow(2).sum()))
    top.append((sh, l, d["neuron"], d["type"], d["mean_dla"]))
top.sort(reverse=True); res["C"]["top_plane_readers"] = top[:15]
for t in top[:15]: print("reader", t)
json.dump(res, open("results/circle_routes.json", "w"), indent=1)
