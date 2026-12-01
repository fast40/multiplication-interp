"""Exp 22b: are the 'two-digit' modular neurons (mod 100/50/25/20 in Exp 07) really log-space writers?
Each neuron's output pattern over number tokens 100..999 (W_U . final-norm weight . W_down column, centered), fit with
2-parameter waves: 10 c/d in log10(n) (and 7/13 c/d controls) vs period 100 and its Exp-07 period m in n itself."""
import json, math, numpy as np, torch
from common import load, answer_id

tok, model = load(); torch.set_grad_enabled(False)
cls = json.load(open("results/neuron_classes.json"))
n = np.arange(100, 1000); ids = torch.tensor([answer_id(tok, int(x)) for x in n]).cuda()
WU = (model.lm_head.weight[ids].float() * model.model.norm.weight.float())  # 900 x d


def r2(y, t):
    X = np.stack([np.ones_like(t), np.sin(t), np.cos(t)], 1); c = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rows = []
for d in cls:
    if d["layer"] < 14: continue
    y = (WU @ model.model.layers[d["layer"]].mlp.down_proj.weight[:, d["neuron"]].float()).cpu().numpy()
    m = int(d["type"][3:]) if d["type"].startswith("mod") else 100
    rows.append(dict(layer=d["layer"], neuron=d["neuron"], type=d["type"], dla=d["mean_dla"],
                     log10=r2(y, 2 * math.pi * 10 * np.log10(n)), log7=r2(y, 2 * math.pi * 7 * np.log10(n)), log13=r2(y, 2 * math.pi * 13 * np.log10(n)),
                     lin100=r2(y, 2 * math.pi * n / 100), linm=r2(y, 2 * math.pi * n / m)))
res = {}
for name, sel in [("mod100/50/25/20", lambda r: r["type"] in ("mod100", "mod50", "mod25", "mod20")), ("mod10/5/2", lambda r: r["type"] in ("mod10", "mod5", "mod2")),
                  ("magnitude", lambda r: r["type"] == "magnitude"), ("other", lambda r: not (r["type"] == "magnitude" or r["type"].startswith("mod")))]:
    s = [r for r in rows if sel(r)]
    g = lambda k: np.array([r[k] for r in s])
    log_wins = g("log10") > np.maximum(g("linm"), g("lin100"))
    res[name] = dict(n=len(s), median_log10=float(np.median(g("log10"))), median_ctrl=float(np.median(np.maximum(g("log7"), g("log13")))),
                     median_lin_m=float(np.median(g("linm"))), median_lin100=float(np.median(g("lin100"))),
                     frac_log10_beats_linear=float(log_wins.mean()), frac_log10_ge_0_3=float((g("log10") >= 0.3).mean()),
                     dla_share_log_wins=float(g("dla")[log_wins].sum() / g("dla").sum()))
    print(name, {k: round(v, 3) for k, v in res[name].items()})
res["top_log10"] = sorted([(round(r["log10"], 3), r["layer"], r["neuron"], r["type"]) for r in rows], reverse=True)[:20]
for t in res["top_log10"][:12]: print(t)
json.dump(res, open("results/mod100_outputs.json", "w"), indent=1)
