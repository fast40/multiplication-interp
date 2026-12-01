"""Figure: the log-space circle and its role (Exps 19, 20, 23, 25)."""
import json, numpy as np
from style import plt, C, INK, INK2, MUTED, save

L = json.load(open("results/log_circles.json")); V = json.load(open("results/log_votes.json"))
R = json.load(open("results/rotate_comb.json")); Hh = json.load(open("results/heads_to_circles.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.6))

# (a) circle shares by layer
a = ax[0, 0]; layers = list(range(10, 33)); sh = L["shares"]["all"]
for k, c, lab in (("b", C[0], "b"), ("a", C[1], "a"), ("ab", C[2], "a·b")):
    y = [sh[str(l)]["10"][k] for l in layers]; ctl = [max(sh[str(l)]["7"][k], sh[str(l)]["13"][k]) for l in layers]
    a.plot(layers, y, color=c); a.plot(layers, ctl, color=c, lw=0.8, ls=":")
    i = int(np.argmax(y)); a.annotate(lab, (layers[i], y[i]), xytext=(5, 2), textcoords="offset points", color=INK2, fontsize=8)
a.axvline(16, color=MUTED, lw=0.6, ls="--"); a.axvline(17, color=MUTED, lw=0.6, ls="--")
a.text(15.8, 0.27, "L15H14 →", fontsize=6.5, color=MUTED, ha="right"); a.text(17.2, 0.27, "← L16H21", fontsize=6.5, color=MUTED, ha="left")
a.set_xlabel("layer (stream entering)"); a.set_ylabel("unique held-out share of variance")
a.set_title("(a) Log circles at '=' (dotted: controls)", loc="left")

# (b) MLP vote periodogram
b = ax[0, 1]; f = V["freqs"]
for l, c in (("18", MUTED), ("19", INK), ("20", INK2)):
    y = V["layers"][l]["sweep"]; b.plot(f, y, color=c, lw=1.5)
    i = int(np.argmax(y)); b.annotate(f"MLP {l}", (f[i], y[i]), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
b.plot(f, V["layers"]["22"]["sweep"], color=MUTED, lw=1, ls=":"); b.annotate("MLP 22", (f[30], V["layers"]["22"]["sweep"][30]), xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=7)
b.set_xlabel("frequency in log10(n / ab) (cycles per decade)"); b.set_ylabel("R² of MLP votes over answers")
b.set_title("(b) Log-periodic MLP votes", loc="left")

# (c) rotation + comb
c_ = ax[1, 0]; S = [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]
for key, col, lab in (("rotate+comb120", C[2], "rotate + comb (mod 120)"), ("rotate+comb10", C[0], "rotate + comb (mod 10)"),
                      ("rotate+ablate_comb", C[1], "rotate, comb ablated"), ("rotate", C[3], "rotate only")):
    y = [100 * R[str(s)][key]["exact_T"] for s in S]; c_.plot(S, y, color=col, marker="o", ms=4)
    c_.annotate(lab, (S[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=7, va="center")
y = [100 * R[str(s)]["comb10_only"]["exact_T"] for s in S]; c_.plot(S, y, color=MUTED, ls=":", marker="o", ms=3)
c_.annotate("comb only", (S[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=MUTED, fontsize=7, va="center")
c_.set_xlim(-0.33, 0.62); c_.set_ylim(0, 100); c_.set_xlabel("rotation of the L21 circle (fraction of a cycle)")
c_.set_ylabel("% outputs = target T"); c_.set_title("(c) Rotating the circle writes T", loc="left")

# (d) head ablations
d = ax[1, 1]; conds = ["none", "random3", "L15H14+H15", "L16H21", "all movers"]; x = np.arange(len(conds)); w = 0.26
for j, (k, l, col, lab) in enumerate((("b", "18", C[0], "b @ L18"), ("a", "19", C[1], "a @ L19"), ("ab", "21", C[2], "a·b @ L21"))):
    d.bar(x + (j - 1) * w, [max(Hh[c]["shares"][l][k], 0) for c in conds], w - 0.03, color=col, label=lab)
for i, c in enumerate(conds): d.text(i, 0.415, f"{100 * Hh[c]['acc']:.0f}%", ha="center", fontsize=7, color=INK2)
d.text(-0.5, 0.445, "accuracy:", fontsize=7, color=MUTED)
d.set_xticks(x); d.set_xticklabels(["none", "3 random", "L15H14\n+L15H15", "L16H21", "all 3"], fontsize=7)
d.set_ylim(0, 0.47); d.set_ylabel("unique share of variance"); d.legend(loc="upper right", bbox_to_anchor=(1, 0.86))
d.set_title("(d) Mean-ablating mover heads at '='", loc="left")
fig.tight_layout(); save(fig, "fig_logspace")
