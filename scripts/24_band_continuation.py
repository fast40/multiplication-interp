"""Exp 24: the ~100 band in magnitude transplants (Exp 10/18): decade alias or 4-digit overshoot?
Transplant magnitude-family activations from donors with product D in 850..999 into random recipients (at '=' only)
and greedily decode two tokens, keeping the intervention at the '=' position. Overshoot predicts a 4-digit answer
(first token 100..109 then a digit token); a decade alias predicts a complete 2/3-digit answer followed by newline.
Comparison: donors with D in 300..600."""
import json, numpy as np, torch
from common import load, prompt, answer_id
from groups import load_groups, cache_acts
from circles import ALL

tok, model = load(); torch.set_grad_enabled(False)
G = load_groups()["magnitude"]
P = np.array([a * b for a, b in ALL])
ids = torch.tensor([tok(prompt(a, b)).input_ids for a, b in ALL]).cuda(); EQ = ids.shape[1] - 1
A = cache_acts(model, ids, G)
num_ids = torch.tensor([answer_id(tok, n) for n in range(1000)]).cuda()
digit_ids = {tok(str(d), add_special_tokens=False).input_ids[0] for d in range(10)}
nl = tok("\n", add_special_tokens=False).input_ids[0]
rng = np.random.default_rng(0)


def run(rec, don):
    out = []
    for i in range(0, len(rec), 64):
        r, d = rec[i:i + 64], don[i:i + 64]; x = ids[torch.tensor(r).cuda()]
        hs = []
        for l, idx in G.items():
            v = A[l][torch.tensor(d).cuda()]
            def pre(m, inp, idx=idx, v=v):
                h = inp[0].clone()
                if h.shape[1] > EQ: h[:, EQ, idx] = v.to(h.dtype)
                return (h,)
            hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
        lg = model(x).logits[:, -1].float()
        t_num = num_ids[lg[:, num_ids].argmax(-1)]; t_any = lg.argmax(-1)
        lg2 = model(torch.cat([x, t_any[:, None]], 1)).logits[:, -1].float()
        [h.remove() for h in hs]
        for j in range(len(r)):
            t2 = int(lg2[j].argmax())
            out.append(dict(rec=int(r[j]), D=int(P[d[j]]), first_num=int(tok.decode([int(t_num[j])])), first_any=tok.decode([int(t_any[j])]),
                            second=tok.decode([t2]), second_is_digit=t2 in digit_ids, second_is_nl=t2 == nl,
                            p_nl=float(torch.softmax(lg2[j], -1)[nl])))
    return out


res = {}
for name, (lo, hi) in {"donor850_999": (850, 999), "donor300_600": (300, 600)}.items():
    dons = np.where((P >= lo) & (P <= hi))[0]; don = rng.choice(dons, 500); rec = rng.choice(len(ALL), 500)
    o = run(rec, don)
    band = [x for x in o if x["first_num"] < 250]
    s = lambda L, k: float(np.mean([x[k] for x in L])) if L else None
    res[name] = dict(n=len(o), n_band=len(band), band_frac=len(band) / len(o),
                     band_second_digit=s(band, "second_is_digit"), band_second_nl=s(band, "second_is_nl"),
                     band_first_any_is_number=float(np.mean([x["first_any"].isdigit() for x in band])) if band else None,
                     band_out_lt_100=float(np.mean([x["first_num"] < 100 for x in band])) if band else None,
                     band_ratio_med=float(np.median([x["first_num"] / x["D"] for x in band])) if band else None,
                     nonband_second_nl=s([x for x in o if x["first_num"] >= 250], "second_is_nl"),
                     band_examples=band)
    # 4-digit reading: value = 10*first + second digit
    four = [10 * x["first_num"] + int(x["second"]) for x in band if x["second_is_digit"]]
    res[name]["band_4digit_value_minus_D_median"] = float(np.median([v - x["D"] for v, x in zip(four, [x for x in band if x["second_is_digit"]])])) if four else None
    print(name, {k: v for k, v in res[name].items() if k != "band_examples"}, flush=True)
json.dump(res, open("results/band_continuation.json", "w"), indent=1)
for name in res:
    band = res[name]["band_examples"]; nlb = [x for x in band if x["second_is_nl"]]
    r = np.array([x["first_num"] / x["D"] for x in nlb])
    res[name]["band_nl"] = dict(n=len(nlb), ratio_med=float(np.median(r)) if len(r) else None,
                               frac_ratio_0_085_0_13=float(np.mean((r > 0.085) & (r < 0.13))) if len(r) else None,
                               firsts=sorted(x["first_num"] for x in nlb))
    print(name, "newline-ended band:", res[name]["band_nl"], flush=True)
json.dump(res, open("results/band_continuation.json", "w"), indent=1)
