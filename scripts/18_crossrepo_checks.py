"""Cross-checks against the log-space periodicity project (~/github/multiplication), no GPU:
(1) log- vs linear-space periodicity of this repo's neuron families, from that project's all-layer periodogram;
(2) how many 10-cycles-per-decade neurons are among the top-DLA answer writers;
(3) the ~100 band in magnitude transplants: are outputs one decade below the donor product?"""
import csv, json, sys
from pathlib import Path
import numpy as np

CSV = Path(sys.argv[1] if len(sys.argv) > 1 else
           Path.home() / "github/multiplication/experiments/04_periodogram_all_layers/all_layers.csv")
rows = {(int(r["layer"]), int(r["neuron"])): r for r in csv.DictReader(open(CSV))}
cls = json.load(open("results/neuron_classes.json"))
fam = lambda t: "magnitude" if t == "magnitude" else ("modular" if t.startswith("mod") else "other")
res = {"baseline_L14_31_median_log_r2": float(np.median([float(r["log_r2"]) for k, r in rows.items() if k[0] >= 14]))}
res["n_10cpd_L14_31_logr2_ge_0.2"] = sum(1 for k, r in rows.items() if k[0] >= 14 and float(r["log_r2"]) >= 0.2
                                         and abs(float(r["log_per_decade"]) - 10) < 0.5)
for F in ["magnitude", "modular", "other"]:
    s = [x for x in cls if fam(x["type"]) == F]
    g = lambda key: np.array([float(rows[(x["layer"], x["neuron"])][key]) for x in s])
    lg, ln, cpd = g("log_r2"), g("lin_r2"), g("log_per_decade"); dla = np.array([x["mean_dla"] for x in s]); hi = lg >= 0.2
    res[F] = dict(n=len(s), median_log_r2=float(np.median(lg)), median_lin_r2=float(np.median(ln)), n_log_ge_0_2=int(hi.sum()),
                  dla_log_ge_0_2=float(dla[hi].sum()), dla_total=float(dla.sum()), n_10cpd=int((hi & (np.abs(cpd - 10) < 0.5)).sum()),
                  n_below_2cpd=int((hi & (cpd < 2)).sum()))
    print(F, res[F])

d = np.load("results/ablate_transplant_outputs.npz"); P = d["P"]; D = P[d["donor"]]; o = d["transplant_magnitude"]
band = (D >= 850) & (o < 250)
res["band"] = dict(n_donor_ge_850=int((D >= 850).sum()), n_band=int(band.sum()), median_ratio=float(np.median(o[band] / D[band])),
                   frac_out_below_100=float(np.mean(o[band] < 100)), corr_out_donor=float(np.corrcoef(o[band], D[band])[0, 1]),
                   frac_out_below_half_donor={f"{lo}-{hi}": float(np.mean(o[(D >= lo) & (D < hi)] < 0.5 * D[(D >= lo) & (D < hi)]))
                                              for lo, hi in [(100, 300), (300, 600), (600, 850), (850, 1000)]})
m = (np.abs(np.log10(o / D)) > 0.05) & (D >= 100) & (o >= 100); r = 10 * np.log10(o[m] / D[m])
res["band"]["far_miss_mean_abs_frac_cycle"] = float(np.abs(r - np.round(r)).mean())  # 0.25 if uniform
print(res["band"], res["n_10cpd_L14_31_logr2_ge_0.2"])
json.dump(res, open("results/crossrepo_checks.json", "w"), indent=1)
