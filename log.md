# Research Log: How does Llama-3.1-8B multiply?

## State
- Environment: uv project (Python 3.12, torch 2.15 cu132), RTX 3090 Ti (24GB). Llama-3.1-8B cached locally (bf16 fits).
- LaTeX: no pdflatex/tectonic installed; attempt to download tectonic binary was denied by permission system. Need user approval or alternative.

## Plan (initial)
1. Behavioral baseline: accuracy on a*b over operand ranges, tokenization effects.
2. Locate: logit lens / activation patching to find where operand info is moved and answer formed.
3. Characterize: features (e.g., modular / magnitude) in residual stream and MLP neurons.
4. Intervene: steer answer digits using identified features.
5. Write paper.

## Entries
### 2026-11-17 — Setup
- Initialized uv env. Tectonic download denied (logged).
- Next: behavioral baseline.

### 2026-11-17 — Exp 01: Behavioral baseline (`scripts/01_baseline.py`, `results/baseline.csv`)
- Prompt: 4-shot `a*b=c\n` lines, then `a*b=`. Greedy decode.
- Tokenization: numbers ≤999 are single tokens; 4-digit answers split 3+1 (`1081` → `108`,`1`).
- Accuracy over a,b∈1..99: 1d×1d 100%, 2d×1d 100%, 2d×2d 79.4%. **Single-token products (<1000): 99.7%**; 4-digit: 74.9%.
- 4-digit errors: last digit right 90%, length right 99.9%, first token right 75%; median |error| = 10 → magnitude approximately right, units digit usually exact, tens digit is where it fails. Consistent with "approximate magnitude + exact modular" heuristics.
- Decision: study single-token products (a∈10..99, b∈2..99, a·b≤999). Problem is exactly 4 tokens `a * b =`, answer is one token.

### 2026-11-17 — Exp 02: Residual patching (`scripts/02_patch_resid.py`, `results/patch_resid.json`)
- Corrupt one operand (same digit count, different single-token product), patch clean residual at (layer, pos), metric = normalized logit-diff recovery. n=120 per operand.
- Result: operand info lives at its own token through L14 (recovery ≈1.0), transfers to `=` between L15–L17 (at L16 operand-pos 0.17/0.10, `=` 0.79/0.89), and is fully at `=` by L18. Same for a and b. `*` and `\n` positions carry nothing.
- Interpretation: attention in ~L14–17 moves operands to `=`; answer computed at `=` in L15–31.
- Next: attention vs MLP contribution per layer at `=` (path patching / ablation), then identify heads.

### 2026-11-17 — Exp 03: Component patching at `=` (`scripts/03_patch_components.py`, `results/patch_components.json`)
- Corrupt both operands (n=200), patch single component output at `=` only.
- Attention: only L15 (0.38) and L16 (0.29) matter; all other layers ≤0.04.
- Heads: **L15H14 (0.22)** and **L16H21 (0.20)** dominate; next best L15H15, L20H2 (0.04).
- MLPs: no effect before L15; L15–L31 each recover 0.07–0.33 (peak L18 0.33, L31 0.26) → answer computation distributed over many late MLP layers.
- Next: (a) attention patterns of L15H14/L16H21; (b) linear probes + logit lens at `=` by layer.

### 2026-11-17 — Exp 04: Probes + logit lens at `=` (`scripts/04_probe.py` GPU cache, `scripts/04b_probe_fit.py` CPU fits)
- Restructured: GPU script caches all 33 hidden states at `=` for all 2210 single-token problems; probes fit on CPU (PCA-256 + logistic/ridge).
- Partial result (running): from L1 on, `=` linearly decodes operand units digits (1.0) and log(ab) (R²=1.0) — these are additive in (a,b), so trivially decodable from operand identity; NOT evidence of computation (and patching showed `=` isn't *used* before L15). Non-additive targets are the informative ones. **Final curves:** product units digit flat ≈0.55 through L16, rises L17 (0.77) → L19 (0.93); hundreds digit L18–20 (0.73→0.97); **tens digit last**, L21–24 (0.25→0.91). Logit-lens top-1 over 0..999: 0.01 at L18, 0.16 L20, 0.40 L23, 0.83 L26, 0.96 L29, 1.0 L32. Order units→hundreds→tens matches the behavioral finding that the tens digit is the fragile part.
- Mistake logged: `pkill -f 04_probe.py` killed my own shell; first probe version was too slow (sklearn while holding GPU).

### 2026-11-17 — Exp 05: Mover heads (`scripts/05_head_attn.py`, `results/head_attn.json`)
- L15H14 attends from `=` to **b** (0.96); L16H21 attends to **a** (0.95). L15H15 also → b (0.85). L20H2 diffuse.
- Mean-ablating at `=` (n=300): none 99.7%, L15H14 99.0%, L16H21 97.0%, both 97.3%, two random heads 99.7%. → Movers identified but redundant; need larger ablation sets.

### 2026-11-17 — Exp 06/07: Answer-writing neurons (`scripts/06_neurons.py`, `scripts/07_classify_neurons.py`)
- DLA (direct logit attribution to the correct answer token, relative to mean over number tokens 0..999, final-norm linearized) for all MLP neurons L14–31 at `=`; top 60/layer cached (1080 neurons).
- DLA grows with depth: L14–17 negligible; L18–31 large; biggest single neurons L30N13826 (0.27), L31N10258 (0.25), L29N1647 (0.20). Distributed: no neuron >0.3 logits.
- Classified each neuron by output pattern over 0..999: smooth (low-freq, periods ≥100) = **magnitude**; else best modulus m (variance explained by n mod m) = **mod m**.
- Top 200 neurons: magnitude 74 (ΣDLA 2.75), modular 72 (ΣDLA ≈2.3; m ∈ {10,100,2,5,3,8,7,11,6,20,...}), other 54 (1.7).
- **Key finding — matched read/write:** modular neurons are activated by the *product's residue mod the same m* (R² 0.54) and not by magnitude (0.07); magnitude neurons are activated by log-magnitude (0.63) and not product residue (0.04).
- Examples: L30N13826 mod3 (output R² 0.93, act by ab mod 3 0.66); L29N1647 mod8 (0.78 / 0.82); L26N8382 mod7; L26N10704 mod11; L29N11462 mod5; L28N2505 mod2; L31N10258 magnitude (smooth 0.97, act by mag 0.86).
- Hypothesis: **the answer token is selected as the intersection of an approximate magnitude bump and residue constraints mod several small moduli** (residue-number-system–like code).
- Next: (1) figure of example neurons; (2) group-level logit decomposition; (3) double-dissociation ablation; (4) residue/magnitude steering interventions.

### 2026-11-17 — Figures v1 (`scripts/style.py`, `scripts/08_figs_basic.py`)
- fig_behavior (correctness map + 4-digit error histogram: spikes at ±10, ±20), fig_patching, fig_probes. Checked visually; fixed overlapping titles/colorbar.

### 2026-11-17 — Exp 09: Group logit decomposition (`scripts/09_group_decomp.py`, `results/group_decomp.json`, `figures/fig_group_decomp`)
- Summed centered direct contributions (act − mean act) × output pattern for all cached neurons by class: magnitude (n=209) vs modular (n=285), aligned on offset = candidate − ab.
- Magnitude group: broad tent peaked at 0 (half-width ~60). Alone: top-1 15%, within ±10 79%, units digit 28%.
- Modular group: comb with spikes at multiples of 10, taller at ±20/±60/±100/±120 (common multiples of moduli), max at 0. Alone: top-1 67%, units digit 95%, but aliases one period away.
- Sum: sharp peak at 0, **top-1 97%** from direct effects of 494 neurons only.
- Supports "magnitude bump × residue comb" mechanism. Next: causal tests — mean-ablation double dissociation and activation transplant steering.

### 2026-11-17 — Exp 10: Double dissociation + activation transplants (`scripts/10_ablate_transplant.py`, `results/ablate_transplant.json`, `results/ablate_transplant_outputs.npz`)
- Groups from Exp 07 classification: magnitude 209 neurons, modular 285 (layers 14–31, at `=` only). Controls: size-matched random neurons from the same layers, excluding the top-DLA cache. All 2210 problems; prediction = argmax over number tokens 0..999.
- **Mean-ablation:** magnitude → acc 71.8%, wrong answers within ±10 only 0.2%, yet 56% keep the right units digit. Modular → acc 73.0%, wrong answers within ±10 87%, but only 2.3% keep the right units digit. Random → 99.8% (= clean). **Clean double dissociation.**
- **Transplant** (donor y: |py−px|≥100, different units digit): modular → units digit from donor 62% (random 0.1%), median distance to original product 4. Magnitude → median distance to donor product 17 (vs 300 to original), units digit from original 61%. **Both groups → output = donor answer 92.9%.**
- Examples: 16×44=704 ← donor 312: modular→712, magnitude→304. 71×9=639 ← 36: modular→636, magnitude→39. 36×9=324 ← 128: magnitude→126 (≡0 mod 9 like 324).
### 2026-11-17 — Exp 11: Residue transfer per modulus (`scripts/11_residue_transfer.py`, `results/residue_transfer.json`)
- Among cases where donor and original differ mod m, fraction of outputs following donor/original residue after modular transplant: m=2 0.89/0.11, 4 0.69/0.15, 5 0.62/0.20, 8 0.41/0.17, 10 0.62/0.19, 3 0.46/0.29, 7 0.15/0.23, 9 0.15/0.21. Magnitude transplant reverses this (m=2 0.07/0.93, 10 0.05/0.61).
- Honest caveat: moduli 2/4/5/8/10 (i.e. structure of the last digits) dominate; 3 is partial; 7/9/11 neurons exist but carry little causal weight at the group level.
- Next: transplant/ablation figure; then the "upstream" question — how operand features become product residue/magnitude (operand embeddings Fourier structure? MLP L15–20 compute?).

### 2026-11-17 — Figures v2 (`scripts/12_figs_mech.py`): fig_neurons (5 example neurons), fig_interventions (ablation stack, residue transfer, magnitude scatter).
- Observation from fig_interventions(c): a band of magnitude-transplant outputs near ~100 when the donor product is ~900–1000 (failure mode; not yet explained).

### 2026-11-17 — Exp 13: Divisibility detectors? (`scripts/13_divisibility.py`, `results/divisibility.json`)
- Modular neurons with m<50 (n=153; m: 10×85, 5×22, 2×17, 20×14, 3,4,8×3, ...).
- 30% are pure divisibility detectors (indicator [ab≡0 mod m] explains ≥80% of the residue-explained activation variance, same for output), but they carry 50% of these neurons' DLA. The rest (mostly mod 10) key on specific non-zero residues.
- Read/write sign agreement 84%: the residue that drives the neuron is the residue whose logits it raises.
- Next: donor-free steering using class-mean activations (residue d / magnitude T).

### 2026-11-17 — Exp 14: Donor-free steering with class means (`scripts/groups.py`, `scripts/14_steer.py`, `results/steer.json`)
- 300 random problems. (A) set modular neurons := mean activation over problems whose product ends in d (d ≠ true units digit): output units = d in 45–88% (per d; chance ~10%), output within ±10 of true ab 90–95%; exactly the nearest number ending in d 28–63%.
- (B) set magnitude neurons := mean over problems with |ab−T|≤25, T=100..950: median |out−T| grows 8 → ~40 with T (≈constant relative precision, Weber-like); units digit kept 55–78%.
- (C) write arbitrary t (modular mean for t%10 + magnitude mean for T=t): exact 11.7% (chance 0.1%), units 76%, median |err| 14 — misses are tens-digit errors, as predicted by a mod-10 comb + ±20 magnitude.
### 2026-11-17 — Exp 15: Prediction test — finer residues → more exact writes (`scripts/15_write_precision.py`, `results/write_precision.json`)
- Condition modular class mean on t mod m: exact write m=10 9.7%, m=20 17.0%, m=40 18.3%, **m=120 36.0%** (median |err| 16 → 12). Monotone, biggest jump when mod-3 info is added (120 = 8·3·5).
- Control: modular(mod 120) write alone → output stays at true magnitude (median |out−ab| = 2), exact-target 2.7%.
- Caveat: finer classes average fewer problems (≥3 each) → class means more idiosyncratic.
- Next: render pipeline (LaTeX via docker), then write paper. Open: upstream computation of residues (operand Fourier features) — maybe one experiment.

### 2026-11-17 — Render pipeline
- Built local docker image `mult-latex` (debian:12 + texlive) from `docker/Dockerfile.latex`; `./render.sh` compiles `paper/paper.tex` with latexmk and copies to `paper.pdf`. Skeleton renders.

### 2026-11-17 — Exp 16: Prompt-format robustness (`scripts/16_prompt_robustness.py`, `results/prompt_robustness.json`)
- Same neuron groups (found on default prompt), 400 problems per format. For formats whose next token is a bare `' '`, appended it and intervened at that position (first run mistakenly intervened one token early — logged and fixed).
- default: clean 99.8%; abl-mag 74.5% (wrong within ±10: 0%), abl-mod 71.3% (wrong within ±10: 84%, units ok 1.7%); transplant-both→donor 94.7%.
- `a×b=` (different shots): clean 100%; abl-mag 70.0% (0% near), abl-mod 67.5% (85% near, 3% units ok); transplant 93.7%.
- `a * b =` spaced: clean 99.8%; abl-mag 94.0%, abl-mod 85.3% (92% near, 1.7% units ok); transplant 92.8%.
- zero-shot "The product of a and b is": clean 99.0%; abl-mag 25.3%, abl-mod 54.3% (but wrong answers mostly far: 10% near) → dissociation signature weaker here; transplant 77.8%.
- Conclusion: same neurons carry the answer across formats; error-type dissociation replicates in 3/4 formats.
- Next: write paper (mechanism schematic figure + all sections), render.

### 2026-11-17 — Exp 01b: 4-digit accuracy vs size (from `results/baseline.csv`)
- 4-digit products: accuracy 90.4% (1000–1999), 81.5%, 71.4%, 64.4%, 59.6%, 55.4%, 55.4%, 49.7% (8000–8999); first-token accuracy ≈ full accuracy → errors are almost all in the leading-3-digit token. 3-digit products (a≥10): 99.2–100% in all bins.
- Interpretation (for paper): the first token of a 4-digit product is ⌊ab/10⌋, whose residues are not simple functions of operand residues, so the residue comb can't sharpen it; selection falls back on the magnitude code whose absolute error grows with size (Exp 14B) → tens-digit (±10, ±20) errors that grow with product size.

### 2026-11-17 — Paper written and rendered
- `paper/paper.tex` → `paper.pdf` (11 pages) via `./render.sh`. Sections: abstract, intro, setup, behavior, localization, representation timing, neurons (two families, read/write match, bump+comb), causal interventions (double-dissociation ablation, transplants incl. per-modulus residue transfer, donor-free steering, precision prediction test, prompt robustness), discussion (explains 4-digit ±10/±20 failures), related work, limitations, conclusion.
- 8 figures (schematic, behavior, patching, probes, neurons, group decomposition, interventions) + 2 tables; all numbers taken from results/ files logged above. Visually checked every page.
- Corrections made while writing: table of transplant examples is 6 of 12 random printed examples (stated in caption); magnitude precision stated as 5–8% (from Exp 14B), not ±5%.

## Phase 2: link to the log-space periodicity project (~/github/multiplication)
That project (same model; zero-shot `"{a} * {b} = "`, read at the trailing space) found: a 10-cycles-per-decade circle in log10(ab) at the answer position, forming L19–22 (16% of variance at L22); operand circles at the answer position (b at L16, a at L17–18, never at the operand tokens); thousands of 10 c/d neurons in L20–23; rotating the circle slides answers by the predicted factor but mostly collapses them to an operand. Hypothesis: the magnitude "bump" here is read out from that log-space code, i.e. two Fourier codes in two coordinates (linear: residues → modular family; log: magnitude family). Plan: Exps 18–24 below.
- Environment note (2026-12-01): `nvidia-smi` fails (driver 615 kernel module vs 620 userland, reboot pending) but torch CUDA works.

### 2026-12-01 — Exp 18: Cross-repo checks (`scripts/18_crossrepo_checks.py`, `results/crossrepo_checks.json`, CPU only)
- Using the other project's all-layer periodogram (log-space R² per neuron, its prompt format) on this repo's families: magnitude median log R² 0.165 (79/209 ≥0.2, carrying 2.06 of 3.66 DLA); modular 0.019 (3/285); other 0.039; baseline L14–31 0.040. Clean dissociation: modular = linear-periodic, magnitude = log-structured. But 56/79 magnitude hits are <2 cycles/decade, which that periodogram flags as trend-like → largely restates "tracks log magnitude".
- 10 c/d neurons in the 1080-neuron top-DLA shortlist: 20 (0 magnitude, 1 modular, 19 other), vs ~27 expected at the base rate (6385 of 258k neurons in L14–31). Not enriched among direct answer writers → the 10 c/d circle is more likely an intermediate than a direct vote.
- ~100 band (Exp 10 magnitude transplants): donors 850–999 give output < donor/2 in 30% of cases (1% for donors 100–300); in the band output/donor median 0.106 (IQR 0.101–0.110). 31% of band outputs are <100 (impossible if the model were writing the first token of a ≥1000 number), but outputs sit ~5 above D/10 and correlate only 0.20 with D. Undecided between decade aliasing and 4-digit overshoot → Exp 23.
- Negative: far magnitude-transplant misses do not cluster at ×1.26 steps (mean |fractional cycle| 0.32; uniform 0.25).

### 2026-12-01 — Exp 19: Log-space circles in this format (`scripts/circles.py`, `scripts/19_log_circles.py`, `results/log_circles.json`, planes in `results/cache/circles.npz`)
- CPU, from cached `=` residuals (hidden_states[l] = stream entering layer l). Joint fit of circles in a, b, ab at 10 c/d; unique held-out share; control = max of same fit at 7 and 13 c/d. Two sets: all 2210 problems, and the independent grid a∈10..31 × b∈2..31 (660).
- **Replicates, stronger than in the other project's format.** All problems, unique share (control): b appears at L16 0.152 (0.060), peaks L18 0.196 (0.041); a appears L17 0.043 (0.013), peaks L19 0.101 (0.008); ab is zero through L18, then L19 0.045, L20 0.157, **L21 0.275**, L22 0.261 (controls ≤0.008), fading to 0.03 by L31. Grid gives the same sequence (b L16 0.168; a L19 0.122; ab L21 0.248).
- Timing matches the movers exactly: L15H14 (→b) writes into the stream entering L16, where b's circle first appears; L16H21 (→a) writes into L17, where a's circle starts.
- Frequency sweep (product circle alone, 3–30 c/d): 10.0 is the top frequency at L20 (0.155), L22 (0.258), L24 (0.106; harmonics 20 and 30 next). Nothing at L18.
- Product-circle planes (and a, b planes) for L14–31 fitted on all problems and saved for Exps 20–22.

### 2026-12-01 — Exp 20: Rotate the log circle ± align the comb (`scripts/20_rotate_comb.py`, `results/rotate_comb.json`)
- Product circle (10 c/d) refit at L21 on a random half; tested on 400 held-out problems with ab∈130..780 (clean 100%). Rotation by Δ of a cycle (as in the other project), target T = round(ab·10^(Δ/10)). Comb = modular-family neurons set to the class mean for T mod 10 (or mod 120; problems whose T class has <3 members dropped, n≥382).
- Results, Δ = −0.3 / −0.2 / −0.1 / +0.1 / +0.2 / +0.3, exact = T:
  - rotate only: 6.8 / 9.2 / 7.5 / 9.5 / 12.5 / 7.2%; stays at original 38–58%; changed answers move the predicted direction 95–100%; median shift of moved answers ≈ Δ (−0.27 at −0.3, +0.12 at +0.2).
  - comb (mod 10) only: 0.3–5% (units digit = T's 61–67%, magnitude unchanged).
  - rotate + comb ablated: 11–17%; within ±2 of T 43–51%; units = T's only 14–19%; stays at original 10–24% → slides smoothly but loses the units digit.
  - **rotate + comb mod 10: 54–69%**; units = T's 82–88%; median shift = Δ exactly.
  - **rotate + comb mod 120: 72–90%** (84.8 / 84.5 / 87.0 / 90.3 / 83.2 / 72.2%).
- Interpretation: the two-code prediction holds. Rotation alone mostly fails because the comb still votes for the original ending; with the comb aligned, a 2-D rotation of the log circle writes an arbitrary nearby target far better than Exp 15's magnitude-neuron class means (36%). The log circle is the magnitude handle; the modular family is the ending handle.
- Difference from the other project: collapse to an operand is ~0% here (vs most changed answers there) — likely the few-shot format.
- Caveat: comb class means average modular activations over all problems with that residue (they include other test problems, but not the problem itself unless its own product has T's residue).

### 2026-12-01 — Exp 21: Does the circle feed the magnitude family? (`scripts/21_circle_to_families.py`, `results/circle_to_families.json`)
- Rotate/ablate the L21 product circle; record the families' neurons in layers ≥21 at `=` (held-out problems, ab∈130..780, n=386). Decoders on clean train-half activations: ridge magnitude-family → 10·log10(ab) (clean median error 0.19 cycles), logistic modular-family → ab mod 10 (clean 95%). Control: the same per-problem displacement mapped into a random plane.
- **Prediction failed.** Magnitude decoder shift under rotation Δ = −0.3…+0.3: +0.03, +0.04, +0.01, +0.03, +0.09, +0.13 cycles (predicted ≈Δ; the sign doesn't even follow Δ for negative shifts). Modular decoder keeps original units 89% (clean 95%). Rotation changes both families' activations by similar amounts (0.35–0.49 SD per neuron, magnitude vs modular), more than the random-plane control (0.10–0.34). Ablating the circle moves magnitude decoding error 0.19 → 0.28 cycles only.
- Reading: the magnitude family (as classified in Exp 07, linear-space smooth outputs) does not read the circle's phase in a way a linear log decoder sees. Since rotation does move answers (Exp 20), the circle must act through some other route — candidates: direct readout via the unembedding (W_U has a 10 c/d wave per the other project), or the "other" neurons (19 of the 20 shortlisted 10 c/d neurons are "other"). Caveat: a decoder of coarse log magnitude may be dominated by decade-scale features that the 10 c/d phase doesn't touch. → Exp 22 (weights).

### 2026-12-01 — Exp 22: Which route carries the circle to the answer? (`scripts/22_circle_routes.py`, `results/circle_routes.json`)
- Rotate the L21 circle by ±0.2; metric = shift in logit(T) − logit(ab) (clean −10.3/−10.6; rotation moves it by +8.0/+7.7). Freeze one route at clean values (at `=`, layers ≥21) and report the share of the shift that survives (Δ = −0.2 / +0.2):
  - all MLP outputs: **4% / 4%** → the effect goes through MLPs, not straight into the unembedding; attention: 100% / 101% (no role).
  - magnitude family: 84% / 82%; modular family: 53% / 51%; both families: 41% / 39% → ~60% via the two families, ~36% via other MLP neurons.
  - modular split: two-digit moduli (100/50/25/20; 132 neurons in layers ≥21): 56% / 54% kept; other moduli (2/5/10/3/…; 105 neurons): 95% / 96%. (Families restricted to layers ≥21: magnitude 169, modular 237.) **The modular route is entirely the two-digit neurons.**
- Weights (share of each neuron's effective gate/up read vector in the circle plane at its layer; random mean 0.00045): magnitude mean 0.0029, modular 0.0025, other-shortlist **0.0133** (p90 0.029), the other project's 10 c/d neurons 0.0015. Top readers are almost all "other": L22N3432 (0.47 of its read vector in the plane), L22N2712 (0.41), L21N12465 (0.35), L21N7373 (0.30); two mod100 neurons (L23N133, L22N8393) in the top 12.
- Caveat: freeze shares are not additive (frozen neurons also block their own downstream effects).
- Revises Exp 21: the circle does reach the answer through MLP neurons, but mostly not through the magnitude family; it feeds the last-two-digit neurons and unclassified neurons.

### 2026-12-01 — Exp 22b: Are the two-digit "modular" neurons really log writers? (`scripts/22b_mod100_outputs.py`, `results/mod100_outputs.json`)
- Each shortlisted neuron's output pattern over tokens 100..999 (W_U·norm·W_down), 2-parameter wave fits. mod100/50/25/20 (n=147): median R² at 10 c/d 0.006 (7/13 c/d control 0.011), period-m linear 0.020; none ≥0.3. **Not misclassified** — they write genuinely linear (last-two-digit) patterns, read from a log-space input.
- Log-space writers exist but sit in "other": 2.2% of "other" have 10 c/d output R² ≥0.3; top: L20N833 0.57, **L18N6230 0.54**, L20N9962 0.53, L19N1575 0.49, L22N3432 0.47, **L18N10722 0.44** (6230 and 10722 are the other project's layer-18 slide neurons; L22N3432 is also the top circle-plane reader → reads and writes the circle).
- Emerging picture: log position (circle) → (i) neurons that vote log-periodically over answers and (ii) last-two-digit neurons. The tens digit is decoded last (L21–24, Exp 04), right as the circle peaks (L21) — hypothesis: the tens digit is derived from the log circle via the two-digit neurons. Not yet tested.

### 2026-12-01 — Exp 23: Mover heads → operand circles (`scripts/23_heads_to_circles.py`, `results/heads_to_circles.json`)
- Mean-ablate head outputs at `=` (all 2210 problems), refit the joint circles (Exp 19 method). Unique shares, b/a/ab:
  - none: acc 99.8%; L18 b 0.196, a 0.088; L21 ab 0.275.
  - random 3 heads (L15H3, L15H27, L16H5): identical to none.
  - L15H14: acc 98.3%; b at L18 0.050; ab at L21 0.095. L15H15: acc 99.1%; b 0.113; ab 0.217.
  - **L15H14+L15H15: acc 69.7%; b circle gone (L16 0.022, L18 0.006); ab circle gone (L21 −0.001).** a's share rises (0.203 at L18), as b's variance is removed.
  - **L16H21: a circle gone (L17–19 0.004–0.012); ab at L21 0.033; but acc 97.1%.** b's share rises (0.315 at L18).
  - all three movers: acc 76.2%; all circles ≤0.05.
- Causal chain confirmed: L15H14/H15 write b's circle, L16H21 writes a's, and the product circle needs both. **But the product circle is not necessary for the answer**: with L16H21 ablated it is ~1/8 of its size and accuracy stays 97%. So the circle is a strong sufficient handle (Exp 20) but the model has another route to the product (consistent with the other project's circle ablation costing only ~11 pts). Mover heads redundantly carry more than the 10 c/d circle (Exp 05 showed these heads alone barely matter for accuracy).

### 2026-12-01 — Exp 24: The ~100 band — alias or overshoot? (`scripts/24_band_continuation.py`, `results/band_continuation.json`)
- Magnitude-family transplant at `=` from donors D∈850..999 into 500 random recipients; greedy 2-token decode with the intervention held at `=`. Band = numbers-only first token <250: 21% (105/500) vs 2.4% for donors 300..600.
- **Both mechanisms, in roughly equal parts.** In the band: 47% continue with a digit token → a 4-digit answer (e.g. 100|4, 102|4, 104|9, 105|6; 4-digit value − D median +78) = **overshoot past 1000**; 37% end with a newline → a complete short answer (39 cases; first-token/D median 0.100, 67% within 0.085–0.13, values mostly 84–105) = **decade alias (≈D/10)**; 16% emit a space token first (format break). Non-band outputs end with newline 92%.
- Reading: the transplanted magnitude state for products near 1000 is ambiguous about the decade — it is consistent with "just above 1000" and with "≈D/10", which is what a log-periodic (decade-blind) component plus a weak decade signal would give. Resolves open question 3 of the paper: it's not one failure but two, both decade errors.

### 2026-12-01 — Exp 25: Log-periodic votes in the MLP logits (`scripts/25_log_votes.py`, `results/log_votes.json`)
- 600 random problems; each layer's MLP output at `=` through final-norm scale and W_U over tokens 100..999, centered per problem; pooled fit on cos/sin(2π·c·log10(n/ab)) (log alignment) or cos/sin(2π(n−ab)/T) (linear). R² is the share of all per-problem logit variance.
- **MLPs 18–20 vote log-periodically, peaked on the answer.** Best frequency and R²: MLP17 nothing (≤0.001); **MLP18 3 c/d 0.059 and 10 c/d 0.031**; **MLP19 10 c/d 0.076**; **MLP20 10 c/d 0.064**; MLP21 20 c/d 0.021 (harmonic); MLP22+ nothing log-periodic (≤0.02, controls as large). Cos coefficients positive (peak at n = ab and at ab·1.26^k). 7/13 c/d controls ≤0.002 at L18–20. Linear alignment at L18–20: ≤0.001.
- These are exactly the layers that write the product circle (it appears in the stream entering L19–21), and the frequencies match the other project's layer-18 neurons (3 and 10 c/d). This quantifies the user's observation of log-periodic votes at layer 18.
- Family direct contributions: magnitude family best fit 3 c/d (R² 0.136, peaked on the answer) — a broad log-space bump (×2.15 per cycle), not a 10 c/d comb; modular family linear period 10 (R² 0.022), no log structure.

### 2026-12-01 — Figure: `figures/fig_logspace` (`scripts/26_fig_logspace.py`)
- (a) circle shares by layer with controls and mover-head markers (Exp 19); (b) MLP-vote log periodogram, MLP 18–20 vs 22 (Exp 25); (c) exact-T rate under rotation ± comb (Exp 20); (d) circle shares and accuracy under head ablations (Exp 23). Checked visually.

### Phase 2 summary (2026-12-01)
- Supported: mover heads (L15H14/H15 → b, L16H21 → a) build 10 c/d log circles of the operands at `=` (L16–19), MLPs 18–20 cast log-periodic votes (3 and 10 c/d) and form a product circle (peak L21); rotating it plus aligning the modular comb writes a chosen nearby answer 72–90% of the time.
- Revised: the circle's effect runs through MLPs, ~17% via the magnitude family, ~45% via the last-two-digit (mod 100/50/25/20) neurons, the rest via unclassified neurons; the magnitude family's own vote is a broad 3 c/d log bump. The circle is sufficient but not necessary (L16H21 ablation removes it, accuracy 97%).
- ~100 band explained: half overshoot past 1000, a third decade alias (≈D/10).
- Next open question: what is the circle-independent route to the product (the one that survives L16H21 ablation)? And does the circle → two-digit-neuron path compute the tens digit?
- Paper not yet updated with Phase 2.

## Status: Phase 1 paper complete; Phase 2 experiments done, not yet in the paper
The paper contains (1) a written and visual explanation of the mechanism (operand movers L15H14/L16H21 → magnitude "bump" + modular "comb" neuron families in L18–31), (2) controlled experiments (behavior grid, patching, probes, neuron selectivity), ablations (double dissociation vs random controls), and causal interventions that manipulate answers (transplants: 93% donor answer; donor-free steering of units digit, magnitude, and arbitrary targets with a confirmed precision prediction), and (3) a rendered LaTeX document `paper.pdf`.
Open questions for future work: upstream computation of product residues from operand features; mechanism of the first token of 4-digit products; the ~100 failure band in magnitude transplants.
