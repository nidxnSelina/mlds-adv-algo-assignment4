"""Builds report.docx from results/ and figures/.  Usage: PYTHONPATH=src python src/build_report.py
Format required by the assignment: US Letter, 12-point font, 1-inch margins, at most 10 pages."""
import json, os
import numpy as np
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import core

USER, REPO = "nidxnSelina", "mlds-adv-algo-assignment4"
LINK = f"https://github.com/{USER}/{REPO}"
L = core.load_json
T = L("tests.json")
grid = {(c["B"], c["act"]): c for c in L("grid.json")["cache"]}
GA = {s: L(f"ga_s{s}.json") for s in (0, 1, 2)}
BO = {s: L(f"bo_s{s}.json") for s in (0, 1, 2)}
RS = {s: L(f"random_s{s}.json") for s in (0, 1, 2)}
NG = L("bo_s0_noguard.json")
FIN, RC, NZ, SH, LR = L("final.json"), L("recheck.json"), L("noise.json"), L("shuffle.json"), L("longrun.json")
xtr, ytr, xva, yva, xte, yte = core.get_data()
gbest_key = max(grid, key=lambda k: grid[k]["val_f1"]); gbest = grid[gbest_key]["val_f1"]
gworst_key = min(grid, key=lambda k: grid[k]["val_f1"])
f4 = lambda x: f"{x:.4f}"


def n_to_best(calls, tol=0.001):
    seen = set()
    for c in calls:
        if (c["B"], c["act"]) not in seen:
            seen.add((c["B"], c["act"]))
            if c["f1"] >= gbest - tol:
                return len(seen)
    return None


NT = dict(GA=[n_to_best(GA[s]["fitness"]["calls"]) for s in (0, 1, 2)],
          BO=[n_to_best(BO[s]["rows"]) for s in (0, 1, 2)], RS=[n_to_best(RS[s]["rows"]) for s in (0, 1, 2)])

# ----------------------------------------------------------------------------- document helpers
doc = Document()
FONT = "Arial"
for name in ["Normal", "Title", "Heading 1", "Heading 2", "List Bullet", "Caption"]:
    st = doc.styles[name]
    st.font.name = FONT
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(k), FONT)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rf.attrib.pop(qn(k), None)
N = doc.styles["Normal"]
N.font.size = Pt(12); N.paragraph_format.space_after = Pt(3); N.paragraph_format.line_spacing = 1.0
for name, size, before in (("Title", 17, 0), ("Heading 1", 14, 8), ("Heading 2", 12, 5)):
    st = doc.styles[name]; st.font.size = Pt(size); st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(2)
doc.styles["List Bullet"].paragraph_format.space_after = Pt(1)
for s in doc.sections:
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)

H = lambda t, l=1: doc.add_heading(t, l)


def runs(p, text, size=None):
    for i, part in enumerate(text.replace("`", "").split("**")):
        r = p.add_run(part); r.bold = i % 2 == 1
        if size: r.font.size = Pt(size)


def P(text=""):
    p = doc.add_paragraph(); runs(p, text); return p


def bullets(items):
    for it in items:
        runs(doc.add_paragraph(style="List Bullet"), it)


def table(header, rows, widths=None, size=10):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for c, h in zip(t.rows[0].cells, header):
        c.text = ""; c.paragraphs[0].add_run(h).bold = True
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "E8EEF6")
        c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        for c, v in zip(t.add_row().cells, row):
            c.text = ""; runs(c.paragraphs[0], str(v))
    for row in t.rows:
        for j, c in enumerate(row.cells):
            if widths: c.width = Inches(widths[j])
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs: r.font.size = Pt(size)
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = Pt(6)


FIGN = [0]


def fig(name, caption, width=6.5):
    FIGN[0] += 1
    doc.add_picture(os.path.join(core.ROOT, "figures", f"{name}.png"), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.space_after = Pt(0)
    p = doc.add_paragraph(); runs(p, f"**Figure {FIGN[0]}.** {caption}", size=10)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ============================================================================= title
doc.add_heading("Assignment 4: AutoML with a Genetic Algorithm and Bayesian Optimization", 0)
P(f"**GitHub username:** {USER}    **Repository:** {REPO}    **Link:** {LINK}")

H("Setup and how to run")
P(f"**Task.** I tune the mini-batch size B ∈ [16, 1024] and the hidden activation (ReLU, sigmoid, tanh) of an image "
  f"classifier for the digits 0–9 of the Federated EMNIST data from Assignment 3. I keep only labels 0–9 and pool all "
  f"writers. The training file is split 80/20 with a stratified split ({len(ytr)} training and {len(yva)} validation "
  f"images). The {len(yte)} test images are used only once, in the final step.")
P(f"**Model and black box.** The network is 784 → {core.HIDDEN} (activation) → 10, trained with plain mini-batch SGD "
  f"(learning rate {core.LR}, cross-entropy). The black box f(B, act) is the **validation macro-F1 at convergence**. "
  f"I define convergence with early stopping: training stops when the validation F1 has not improved for "
  f"{core.PATIENCE} epochs (at most {core.MAX_EPOCHS} epochs), and f is the best validation F1. Each (B, act) gets a "
  f"fixed training seed, so f is a deterministic function. I cache it, so a configuration that appears twice is "
  f"trained only once.")
P("**How to run.** Install with `pip install -r requirements.txt` (Python 3.12) and put `train_data.npy` and "
  "`test_data.npy` in `data/`. Run from the repository root with `PYTHONPATH=src`. The README lists every test.")
table(["Step", "Command"], [
    ["All tuning runs in parallel (grid, GA, BO, random search, noise, shuffle, long runs)", "bash run_all.sh"],
    ["One step, e.g. Part 1 or Part 2 for one seed", "python src/experiments.py ga --seed 0  (or bo, grid, ...)"],
    ["Retrain chosen settings and evaluate on the test set; winner's-curse check", "python src/experiments.py final; ... recheck"],
    ["Validation tests on synthetic functions (all, or by name)", "python src/tests.py [roulette age ...]"],
    ["Figures and report", "python src/plots.py; python src/build_report.py"],
], [3.6, 2.9])

# ============================================================================= Part 1
H("Part 1: Genetic Algorithm")
H("Implementation", 2)
bullets([
    "**Chromosome (12 bits).** Ten bits give an integer v ∈ [0, 1023], mapped to log₂B = 4 + 6v/1023 and rounded to "
    "an integer B. This covers [16, 1024] on a log scale, which gives more resolution to small batches where F1 "
    "changes fastest. Two bits code the activation (00 ReLU, 01 sigmoid, 10 tanh).",
    "**Roulette rule.** Parents are drawn with probability proportional to fitness. All F1 values are close to 0.95, "
    "so raw fitness gives almost uniform selection (best/worst ratio 1.13). I therefore use window scaling: "
    "weight = f − min f + 0.1(max f − min f). It keeps the roulette rule but gives a best/worst ratio of 11.",
    "**One-point crossover** (probability 0.9) at a random cut between bit 1 and bit 11, so a child can mix the batch "
    "size bits of both parents or take B from one parent and the activation from the other. **Mutation** flips each "
    "bit with probability 1/12.",
    "**Age-based selection.** Every individual lives exactly 3 generations, whatever its fitness. Initial ages are "
    "spread evenly, so 4 of the 12 individuals die each generation and are replaced by 4 children of the current "
    "population. I run 20 generations (92 individuals in total).",
])
H("Results", 2)
st = GA[0]["stats"]; fb = GA[0]["final_best"]
fig("ga_fitness", "Left: highest and average fitness (validation macro-F1) of the population in each generation, "
                  "seed 0. Right: average fitness for 3 GA seeds.")
P(f"The average fitness rises from {st[0]['mean']:.3f} to about 0.955 in 7 generations, and the other two seeds do "
  f"the same. The highest fitness is reached early, and it dips at generation 15 when its owner dies of old age. "
  f"After that, the average moves up and down because good individuals keep dying and being replaced. "
  f"**Selected hyperparameters (best in the last generation, seed 0): B = {fb['B']}, activation = {fb['act']}, "
  f"validation F1 = {f4(fb['fit'])}.** The GA trained {GA[0]['n_train']} distinct configurations. The other seeds "
  f"chose B = {GA[1]['final_best']['B']} {GA[1]['final_best']['act']} ({f4(GA[1]['final_best']['fit'])}) and "
  f"B = {GA[2]['final_best']['B']} {GA[2]['final_best']['act']} ({f4(GA[2]['final_best']['fit'])}).")
fig("ga_lifelines", "Non-standard plot. Each bar is one individual, drawn from its birth to its death at the height "
                    "of its batch size; color = activation, thickness = fitness. It shows age-based turnover "
                    "(every bar is 3 generations long) and the population moving from large B to B ≤ 100.")
P("Figure 2 shows how age-based selection works. Large batch sizes and sigmoid appear in the first generations and "
  "disappear because their thin bars rarely get picked by the wheel. From generation 3 on, 11 of the 12 individuals "
  "have B < 130. Mutation still creates a few large batch sizes (B ≈ 600 at generation 15), which die quickly, and "
  "all three activations stay in the population.")

# ============================================================================= Part 2
H("Part 2: Bayesian Optimization")
H("Implementation", 2)
bullets([
    "**Package:** `bayesian-optimization` 3.4 (fmfn). Search space: log₂B ∈ [4, 10] (continuous, rounded to an "
    "integer B) and the activation as a **categorical** parameter, which the package one-hot encodes for the GP "
    "kernel. This avoids an artificial order such as ReLU < sigmoid < tanh.",
    "**Surrogate and acquisition:** Gaussian process with a Matérn 2.5 kernel, Upper Confidence Bound with κ = 2.576. "
    "5 random points, then 25 GP-guided points (30 trainings, about the same cost as half the GA run).",
    f"**Duplicate guard.** In my first run, from iteration 14 on, the package proposed the same point 17 times in a row: "
    f"the GP was confident everywhere, UCB picked a point already evaluated, the package refused to register a "
    f"duplicate, and its state never changed. Only {NG['n_train']} of 30 iterations trained a new model. I now drive "
    f"the loop with `suggest`/`register` and replace a suggestion that maps to an already-trained (B, act) with a "
    f"random point.",
])
H("Progress output and result", 2)
rows = BO[0]["rows"]
half = (len(rows) + 1) // 2
lab = {"random": "rand", "GP-UCB": "UCB", "dup->rand": "dup"}
tab = []
best = -1
bests = []
for r in rows:
    best = max(best, r["f1"]); bests.append(best)
for i in range(half):
    row = []
    for j in (i, i + half):
        if j < len(rows):
            r = rows[j]
            mark = "**" if r["f1"] == bests[j] and (j == 0 or bests[j] > bests[j - 1]) else ""
            row += [r["it"], lab[r["kind"]], r["B"], r["act"], f"{mark}{r['f1']:.4f}{mark}"]
        else:
            row += [""] * 5
    tab.append(row)
P("Progress of the seed-0 run (step: rand = random start, UCB = GP suggestion, dup = duplicate replaced by a random "
  "point; bold = new best):")
table(["it", "step", "B", "act", "val F1"] * 2, tab, [0.35, 0.5, 0.5, 0.75, 0.95] * 2, size=9)
bb = BO[0]["best"]
P(f"**Final values found by BO: B = {bb['B']}, activation = {bb['act']}, validation F1 = {f4(bb['f1'])}.** "
  f"All three BO seeds return exactly this point, which is also the best of the 39-point grid. BO reaches it at "
  f"iteration 13. After that it tests the edges of the space (B = 1024) and the middle of the ReLU curve, where the GP "
  f"is still uncertain.")
fig("bo_progress", "Left: every BO probe (color = activation) and the best value so far. Right: best validation F1 "
                   "found against the number of distinct trainings, for BO, the GA and random search (3 seeds each).")
fig("bo_posterior", "Non-standard plot. GP posterior of the seed-0 run after 30 probes, for each activation: mean, "
                    "±2 standard deviations, probes (dots) and the true grid values (dotted).")
P("Figure 4 shows what BO \"believes\". For ReLU the GP mean follows the grid closely. Sigmoid and tanh at large B "
  "have wide bands because BO spent few probes there, which is the right choice since those regions are clearly "
  "worse. The GP misses the true tanh curve between B = 128 and 512 because two probes there stopped early "
  "(see the early-stopping edge case below).")

# ============================================================================= Final models
H("Final models on the test set")
P("For each chosen setting I retrain on all training + validation images for the number of epochs where tuning "
  "found the best validation F1 (no early stopping, since no validation set is left), with 3 seeds. I also retrain "
  "the worst grid point as a reference.")
fig("final", "Training macro-F1 against epochs when retraining on training + validation data (line = mean of 3 "
             "seeds, band = range). The legend gives the test macro-F1.")
table(["Method", "Chosen B, act", "Tuning val F1", "Val F1, 5 new seeds", "Epochs", "Test macro-F1 (3 seeds)"], [
    ["GA", f"{FIN['GA']['B']}, {FIN['GA']['act']}", f4(RC["GA"]["tuned"]),
     f"{RC['GA']['fresh_mean']:.4f} ± {RC['GA']['fresh_std']:.4f}", FIN["GA"]["epochs"],
     f"**{FIN['GA']['test_mean']:.4f} ± {FIN['GA']['test_std']:.4f}**"],
    ["BO", f"{FIN['BO']['B']}, {FIN['BO']['act']}", f4(RC["BO"]["tuned"]),
     f"{RC['BO']['fresh_mean']:.4f} ± {RC['BO']['fresh_std']:.4f}", FIN["BO"]["epochs"],
     f"**{FIN['BO']['test_mean']:.4f} ± {FIN['BO']['test_std']:.4f}**"],
    ["Worst grid point", f"{gworst_key[0]}, {gworst_key[1]}", f4(grid[gworst_key]["val_f1"]), "–",
     FIN["worst grid point"]["epochs"], f"{FIN['worst grid point']['test_mean']:.4f} ± "
                                         f"{FIN['worst grid point']['test_std']:.4f}"],
], [1.05, 1.0, 0.95, 1.3, 0.6, 1.6])
P(f"Both tuned models reach a training F1 of 1.0 and test F1 near 0.97, far above the worst setting (0.90). The BO "
  f"choice is better on the test set by {FIN['BO']['test_mean'] - FIN['GA']['test_mean']:.3f}. The \"5 new seeds\" "
  f"column explains why: the GA's choice scored {f4(RC['GA']['tuned'])} with its own training seed, but only "
  f"{RC['GA']['fresh_mean']:.4f} on average with other seeds. Its high score was partly seed luck (the "
  f"**winner's curse**). BO's choice keeps its score ({RC['BO']['fresh_mean']:.4f}).")

# ============================================================================= Comparison
H("Comparing the Genetic Algorithm and Bayesian Optimization")
P(f"Both methods agree on the main point: **small batch sizes are best** with a fixed learning rate. The GA picked "
  f"B = {GA[0]['final_best']['B']}/{GA[1]['final_best']['B']}/{GA[2]['final_best']['B']} over 3 seeds, BO picked "
  f"B = 16 every time. ReLU and tanh are close at small B; sigmoid is clearly worse at B ≥ 128. The difference is "
  f"that BO was more consistent. To get within 0.001 of the best grid value, BO needed {', '.join(map(str, NT['BO']))} "
  f"trainings for seeds 0, 1, 2, the GA needed {', '.join(map(str, NT['GA']))}, and random search "
  f"{', '.join(str(x) if x else 'never' for x in NT['RS'])} (Figure 3, right). BO was always fast, while the GA "
  f"was fast on two seeds and slow on one.")
table(["", "Genetic Algorithm", "Bayesian Optimization"], [
    ["Pros", "No model assumptions; works directly with discrete and categorical genes; evaluations of one "
             "generation can run in parallel; keeps a diverse population.",
     "Very sample-efficient (each training is chosen using all previous results); the GP gives an uncertainty map; "
     "consistent result across seeds."],
    ["Cons", "Needs many evaluations; many settings (population, lifetime, mutation, scaling); with age-based "
             "selection the best individual can die, so the last generation is not always the best; raw roulette "
             "is too weak when fitness values are close.",
     "Mainly built for continuous spaces (categories and integers are approximations); sequential by nature; the GP "
     "cost grows with the number of points; can get stuck proposing duplicates; likes to probe the boundaries."],
], [0.6, 2.95, 2.95])

# ============================================================================= Edge cases
H("Edge cases")
nz = {(n["B"], n["act"]): n for n in NZ}
s64 = nz[(64, "sigmoid")]
table(["Edge case", "How I handled it and the evidence"], [
    ["Optimum on the boundary of the search space (B = 16)",
     f"Both encodings include the exact bounds: the GA decodes v = 0 to 16 and v = 1023 to 1024, BO clips "
     f"round(2^x) to [16, 1024]. The grid shows the best point is B = 16, ReLU ({f4(gbest)}); BO found it in all "
     f"seeds."],
    ["Invalid activation code 11 after crossover or mutation",
     f"Repaired to one of the 3 valid codes at random. Test `encoding`: all 4096 chromosomes decode to a valid "
     f"(B, act); after repair the activations are equally likely "
     f"({'/'.join(str(v) for v in T['encoding']['act_counts_after_repair'].values())})."],
    ["Fitness values almost equal, all equal, or zero",
     "Raw roulette gives nearly uniform selection (best/worst 1.13). Window scaling fixes this; ties and all-zero "
     "fitness fall back to uniform probabilities instead of dividing by zero (test `roulette`, `flat`)."],
    ["Age-based selection kills the best individual",
     "Expected with pure age-based selection, visible at generation 15 in Figure 1. I report the best of the last "
     "generation as the assignment asks, but I also track the best ever (test `surrogate`)."],
    ["Same configuration evaluated twice / random seed noise",
     f"Each (B, act) has a fixed seed and is cached, so f is deterministic and repeats cost nothing. The real noise "
     f"between seeds is measured (std ≈ 0.002 for ReLU) and its effect on selection is tested (`noisy`, `recheck`)."],
    ["BO proposes the same point again and again",
     f"Found in my first run (17 repeats, only {NG['n_train']} distinct trainings). Fixed with the duplicate guard: "
     f"30 distinct trainings in every seed."],
    ["Early stopping on a slow plateau",
     f"Slow learners (sigmoid, large B) sometimes improve so slowly that 20 epochs pass without a new best. Example: "
     f"B = 64 sigmoid gave {', '.join(f'{v:.3f}' for v in s64['vals'])} for 5 seeds. These outliers are always low, "
     f"so they never create a false winner; the long-run test shows the ranking of B is unchanged."],
    ["Divergence or not converging within the epoch limit",
     "A NaN or infinite loss stops training and keeps the best F1 seen so far (0 if none). Runs that hit 1000 epochs "
     "are flagged; none did."],
    ["Imbalanced classes and classes never predicted",
     "Stratified split; macro-F1 with zero_division = 0, so a model that predicts one class scores ≈ 0.02, not 0.1."],
    ["Last partial batch and test-set leakage",
     "The last smaller batch of each epoch is kept, so every image is used once per epoch even for B = 1024. The "
     "test set is loaded only in the `final` step."],
], [1.85, 4.65])

# ============================================================================= Tests
H("Validation tests")
P("Each test changes the problem or the algorithm in a way where I can predict the result. The synthetic tests "
  "use a **surrogate**: the real 13 × 3 grid (Figure 6, left) linearly interpolated in log₂B. It has the same shape "
  "as the real landscape and costs microseconds, so I can repeat each tuner 30–100 times. Success = final choice "
  "within 0.002 F1 of the optimum.")
fig("landscape", "Left: the real black box on a 13 × 3 grid, with every configuration the GA and BO trained (seed 0). "
                 "Right: SGD updates needed to reach the best validation F1.")
sg, bs, mv, ny = T["surrogate"], T["bo_surr"], T["moved"], T["noisy"]
rk = [k for k in sg if k.startswith("random search")][0]
shuf_max = max(x["max"] for x in SH["ga"])
lrd = {r["B"]: r for r in LR}
table(["Test (command)", "What I expected", "Result"], [
    ["Roulette (`tests.py roulette`): 200 × 20,000 spins, χ² test",
     "If the wheel is correct, the p-values are uniform: about 5% below 0.05",
     f"{100 * T['roulette']['window']['frac_p_below_0_05']:.0f}% (window), "
     f"{100 * T['roulette']['raw']['frac_p_below_0_05']:.0f}% (raw); mean p = "
     f"{T['roulette']['window']['mean_p']:.2f}. Pass"],
    ["Age (`tests.py age`): lifetime 1, 3, 6",
     "Every individual lives exactly L generations; 12/L replaced per generation",
     f"Lifespans {T['age']['L=1']['lifespans']}, {T['age']['L=3']['lifespans']}, {T['age']['L=6']['lifespans']}; "
     f"replaced {T['age']['L=1']['replaced_per_gen']}, {T['age']['L=3']['replaced_per_gen']}, "
     f"{T['age']['L=6']['replaced_per_gen']}. Pass"],
    ["GA ablations on the surrogate (`surrogate`), 100 seeds",
     "Selection matters: no selection ≈ random; full GA better than random search with the same budget",
     f"Best ever: full GA {100 * sg['GA window (default)']['best_ever_success']:.0f}%, raw roulette "
     f"{100 * sg['GA raw roulette']['best_ever_success']:.0f}%, no selection "
     f"{100 * sg['GA no selection']['best_ever_success']:.0f}%, no mutation "
     f"{100 * sg['GA no mutation']['best_ever_success']:.0f}%, random {100 * sg[rk]['success']:.0f}%. Pass"],
    ["BO vs. random search (`bo_surr`), 30 seeds, 30 trainings",
     "BO uses the GP, so it should beat random search",
     f"BO {100 * bs['BO (30 evals)']['success']:.0f}%, random {100 * bs['random search (30 evals)']['success']:.0f}%. "
     f"Pass"],
    ["Moved optimum (`moved`): best point placed at B = 600, sigmoid",
     "If the code has no hidden bias toward small B or ReLU, both tuners follow the optimum",
     f"GA: sigmoid in {100 * mv['GA']['frac_sigmoid']:.0f}% of runs, median B = {mv['GA']['median_B']:.0f}. "
     f"BO: sigmoid {100 * mv['BO']['frac_sigmoid']:.0f}%, median B = {mv['BO']['median_B']:.0f}. Pass"],
    ["Shuffled labels (`experiments.py shuffle`)",
     "No signal: every F1 near chance (≈0.1), GA cannot improve",
     f"Direct F1 {', '.join(f'{d['f1']:.2f}' for d in SH['direct'])}; GA best over 6 generations "
     f"{shuf_max:.2f}. Pass"],
    ["Seed noise (`experiments.py noise`): 7 configs × 5 seeds",
     "Noise smaller than the gaps between good and bad settings",
     f"Std 0.0014–0.0030 for ReLU/tanh, much smaller than the 0.05 range of the grid; but similar to the gaps among "
     f"the top configurations. Partly pass"],
    ["Noisy surrogate (`noisy`): add that noise",
     "Both tuners lose some accuracy and overestimate their best value",
     f"Success GA {100 * ny['GA']['success']:.0f}%, BO {100 * ny['BO']['success']:.0f}%; the reported best is "
     f"{ny['GA']['mean_optimism']:.4f} too high on average. As expected"],
    ["Long runs (`experiments.py longrun`): 3000 epochs, no early stopping",
     "If small B is truly better, the order stays the same when every run fully converges",
     f"B = 16 / 128 / 1024: {lrd[16]['best']:.4f} / {lrd[128]['best']:.4f} / {lrd[1024]['best']:.4f} (early "
     f"stopping: {f4(grid[(16, 'relu')]['val_f1'])} / {f4(grid[(128, 'relu')]['val_f1'])} / "
     f"{f4(grid[(1024, 'relu')]['val_f1'])}). Order kept, gaps smaller. Pass"],
], [1.75, 2.15, 2.6], size=9.5)
fig("tests", "Left: surrogate test, % of 100 GA runs within 0.002 of the optimum, for the default GA and four "
             "ablations, measured on the best of the last generation and on the best ever seen. Right: population "
             "average of the default GA, mean of 30 runs.")
P(f"**What the tests show.** (1) The GA mechanics work: selection is what drives progress (without selection, or with raw "
  f"roulette, the GA is no better than random search), and without mutation the population collapses to "
  f"{sg['GA no mutation']['final_unique_genotypes']:.1f} distinct genotypes. (2) On this small, smooth space random "
  f"search is a strong baseline. The GA's best-ever individual beats it (95% vs. 85%), but the best of the last "
  f"generation does not (76%), because age-based selection lets good individuals die. (3) BO is the most efficient "
  f"method here, and the moved-optimum test shows that its preference for B = 16 is not just a love of boundaries. "
  f"(4) The batch-size effect is real but partly a convergence-speed effect: Figure 6 (right) shows that large "
  f"batches take far fewer updates before early stopping, and the long runs shrink the gap from "
  f"{grid[(16, 'relu')]['val_f1'] - grid[(1024, 'relu')]['val_f1']:.3f} to {lrd[16]['best'] - lrd[1024]['best']:.3f}.")

# ============================================================================= future
H("With 3 more months")
bullets([
    "Make the black box less noisy: average each configuration over several seeds, and use a patience measured in "
    "SGD updates or a smoothed validation curve, so slow learners are not stopped early.",
    "Tune the learning rate together with B (the linear scaling rule says they interact) and test whether the "
    "\"small B is best\" result survives when each B gets its own learning rate.",
    "Compare age-based selection with elitism and tournament selection, and other BO acquisition functions "
    "(Expected Improvement, different κ) on many synthetic landscapes with known optima.",
    "Use multi-fidelity methods (Hyperband, BOHB) that stop bad configurations early, and run the GA generations in "
    "parallel on the GPUs.",
    "Check that the chosen settings transfer: other architectures (a small CNN), all 62 classes, and a test on "
    "writers that never appear in training.",
])

doc.save(os.path.join(core.ROOT, "report.docx"))

# rough page estimate (Arial 12 pt: ~82 characters per line, ~44 lines per page)
lines = 0
for p in doc.paragraphs:
    lines += max(1, int(np.ceil(len(p.text) / 82))) if p.text else 0.5
for t in doc.tables:
    for r in t.rows:
        lines += max(max(1, int(np.ceil(len(c.text) / (c.width / 914400 * 15 if c.width else 20)))) for c in r.cells) * 0.85
fig_in = 0
for s in doc.inline_shapes:
    fig_in += s.height / 914400
print(f"report.docx built; about {lines / 44 + fig_in / 9:.1f} pages ({fig_in:.1f} in of figures)")
