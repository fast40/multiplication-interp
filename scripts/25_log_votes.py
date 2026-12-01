"""Exp 25: are the MLP votes at '=' log-periodic around the answer? For 600 random problems, each layer's MLP output at
'=' read through the final norm scale and the unembedding (number tokens 100..999), centered per problem. Pooled
across problems, fit y ~ cos/sin(2 pi c x) with x = log10(n / ab) (log alignment, c cycles/decade) and with
x = (n - ab) / T (linear alignment, period T). Reports R2 and the cos coefficient (>0 = peak at the answer).
Also the same for the magnitude- and modular-family direct contributions, and log-aligned profiles for a figure."""
import json, math, numpy as np, torch
from common import load, prompt, answer_id
from groups import load_groups
from circles import ALL

tok, model = load(); torch.set_grad_enabled(False)
G = load_groups()
rng = np.random.default_rng(0); sub = rng.choice(len(ALL), 600, replace=False)
P = np.array([ALL[i][0] * ALL[i][1] for i in sub])
ids = torch.tensor([tok(prompt(*ALL[i])).input_ids for i in sub]).cuda()
n = np.arange(100, 1000); nid = torch.tensor([answer_id(tok, int(x)) for x in n]).cuda()
WU = (model.lm_head.weight[nid].float() * model.model.norm.weight.float()).T  # d x 900
Ls = range(14, 32)
mlp = {l: [] for l in Ls}; fam = {k: {l: [] for l in g} for k, g in G.items()}; rms = []
hs = [model.model.layers[l].mlp.register_forward_hook(lambda m, i, o, l=l: mlp[l].append(o[:, -1].float())) for l in Ls]
for k, g in G.items():
    for l, idx in g.items():
        W = model.model.layers[l].mlp.down_proj.weight[:, idx].float()  # d x k
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
            lambda m, i, k=k, l=l, idx=idx, W=W: fam[k][l].append(i[0][:, -1, idx].float() @ W.T)))
hs.append(model.model.norm.register_forward_pre_hook(lambda m, i: rms.append(i[0][:, -1].float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt())))
for i in range(0, len(sub), 100): model(ids[i:i + 100])
[h.remove() for h in hs]
rms = torch.cat(rms)
X = 10 * np.log10(n[None, :] / P[:, None])  # cycles at 10 c/d = decades * 10
LIN = n[None, :] - P[:, None]


def fit(Y, phase):
    """Pooled fit of centered logits on cos/sin(phase); returns R2 and cos coefficient (logits)."""
    y = (Y - Y.mean(1, keepdims=True)).ravel(); c, s = np.cos(phase).ravel(), np.sin(phase).ravel()
    A = np.stack([c, s], 1); coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1 - ((y - A @ coef) ** 2).sum() / (y ** 2).sum()), float(coef[0])


freqs = [3 + 0.5 * i for i in range(55)]; periods = [2, 2.5, 3, 4, 5, 10, 20, 25, 50, 100]
res = {"layers": {}, "families": {}}
def analyse(Y):
    lg = {c: fit(Y, 2 * math.pi * c * X / 10) for c in freqs}
    li = {T: fit(Y, 2 * math.pi * LIN / T) for T in periods}
    best = max(lg, key=lambda c: lg[c][0])
    return dict(log10=lg[10.0], log7=lg[7.0], log13=lg[13.0], best_log=(best, lg[best]), lin=li, sweep=[lg[c][0] for c in freqs])
for l in Ls:
    Y = ((torch.cat(mlp[l]) / rms) @ WU).cpu().numpy()
    res["layers"][l] = analyse(Y)
    r = res["layers"][l]
    print(l, "log10", np.round(r["log10"], 4), "ctrl", np.round(r["log7"], 4), np.round(r["log13"], 4), "best", r["best_log"][0],
          "lin10", np.round(r["lin"][10], 4), "lin100", np.round(r["lin"][100], 4), flush=True)
for k in G:
    Y = ((sum(torch.cat(v) for v in fam[k].values()) / rms) @ WU).cpu().numpy()
    res["families"][k] = analyse(Y); r = res["families"][k]
    print(k, "log10", np.round(r["log10"], 4), "best", r["best_log"][0], np.round(r["best_log"][1], 4), "lin10", np.round(r["lin"][10], 4), flush=True)
# log-aligned profile (mean centered logit by offset in cycles at 10 c/d), for figures
bins = np.linspace(-10, 10, 201); res["profile_bins"] = bins.tolist(); res["profiles"] = {}
for l in (18, 19, 20, 21, 22):
    Y = ((torch.cat(mlp[l]) / rms) @ WU).cpu().numpy(); Y = Y - Y.mean(1, keepdims=True)
    b = np.digitize(X.ravel(), bins); prof = [float(Y.ravel()[b == j].mean()) if (b == j).any() else None for j in range(1, len(bins))]
    res["profiles"][l] = prof
res["freqs"] = freqs
json.dump(res, open("results/log_votes.json", "w"))
