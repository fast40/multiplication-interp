"""Exp 23: do the operand-mover heads create the operand circles at '='?
Mean-ablate head outputs at '=' (o_proj input slice := mean over problems) and refit the joint a/b/ab circles
(unique held-out share, as Exp 19) on the residual entering layers 16-22. Also accuracy and the L21 product circle."""
import json, numpy as np, torch
from common import load, prompt, answer_id
from circles import ALL, split, unique_shares

tok, model = load(); torch.set_grad_enabled(False)
D = model.config.head_dim
ids = torch.tensor([tok(prompt(a, b)).input_ids for a, b in ALL]).cuda()
num_ids = torch.tensor([answer_id(tok, n) for n in range(1000)]).cuda()
P = np.array([a * b for a, b in ALL]); tr = split(len(ALL))
LAYERS = list(range(16, 23))
CONDS = {"none": [], "L15H14": [(15, 14)], "L15H15": [(15, 15)], "L15H14+H15": [(15, 14), (15, 15)], "L16H21": [(16, 21)],
         "all movers": [(15, 14), (15, 15), (16, 21)], "random3": [(15, 3), (15, 27), (16, 5)]}
heads = sorted({h for v in CONDS.values() for h in v})
# mean head outputs at '='
cap = {l: [] for l in {l for l, _ in heads}}
hs = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, i, l=l: cap[l].append(i[0][:, -1].float())) for l in cap]
for i in range(0, len(ALL), 128): model(ids[i:i + 128])
[h.remove() for h in hs]
mean_in = {l: torch.cat(v).mean(0) for l, v in cap.items()}


def collect(cond):
    resid = {l: [] for l in LAYERS}; preds = []; hs = []
    for l, h in CONDS[cond]:
        def pre(m, inp, l=l, h=h):
            x = inp[0].clone(); x[:, -1, h * D:(h + 1) * D] = mean_in[l][h * D:(h + 1) * D].to(x.dtype); return (x,)
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    for i in range(0, len(ALL), 128):
        out = model(ids[i:i + 128], output_hidden_states=True)
        for l in LAYERS: resid[l].append(out.hidden_states[l][:, -1].double().cpu())
        preds.append(out.logits[:, -1, num_ids].argmax(-1).cpu())
    [h.remove() for h in hs]
    return {l: torch.cat(v) for l, v in resid.items()}, torch.cat(preds).numpy()


res = {}
for c in CONDS:
    R, o = collect(c)
    sh = {l: unique_shares(R[l], ALL, tr) for l in LAYERS}
    res[c] = dict(acc=float((o == P).mean()), shares=sh)
    print(c, f"acc={res[c]['acc']:.3f}", " ".join(f"L{l}:b={sh[l]['b']:.3f},a={sh[l]['a']:.3f},ab={sh[l]['ab']:.3f}" for l in (16, 17, 18, 19, 21)), flush=True)
json.dump(res, open("results/heads_to_circles.json", "w"), indent=1)
