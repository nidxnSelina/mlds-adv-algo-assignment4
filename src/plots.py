"""All figures for the report.  Usage: PYTHONPATH=src python src/plots.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import core

FIG = os.path.join(core.ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
ACOL = {"relu": "#257de0", "sigmoid": "#f47230", "tanh": "#00b894"}
MCOL = {"GA": "#6a4ce2", "BO": "#f2a600", "Random": "#8c8c8c"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
                     "legend.frameon": False, "savefig.dpi": 200, "lines.linewidth": 2})
L = core.load_json


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight"); plt.close(fig)


def act_legend(ax, loc="lower left", **kw):
    ax.legend(handles=[Line2D([], [], color=c, marker="o", lw=0, label=a) for a, c in ACOL.items()], loc=loc, **kw)


grid = {(c["B"], c["act"]): c for c in L("grid.json")["cache"]}
GA = {s: L(f"ga_s{s}.json") for s in (0, 1, 2)}
BO = {s: L(f"bo_s{s}.json") for s in (0, 1, 2)}
RS = {s: L(f"random_s{s}.json") for s in (0, 1, 2)}


# ----------------------------------------------------------------------------- 1. GA fitness vs generation
def ga_fitness():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    st = GA[0]["stats"]; g = [s["gen"] for s in st]
    ax.fill_between(g, [s["min"] for s in st], [s["max"] for s in st], color=MCOL["GA"], alpha=0.12, lw=0,
                    label="min-max range")
    ax.plot(g, [s["max"] for s in st], color=MCOL["GA"], label="highest fitness")
    ax.plot(g, [s["mean"] for s in st], color=MCOL["GA"], ls="--", label="average fitness")
    ax.set(xlabel="generation", ylabel="validation macro-F1", title="GA run (seed 0)", ylim=(0.88, 0.97))
    ax.legend(loc="lower right"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax = axs[1]
    for s, sty in zip((0, 1, 2), ("-", "--", ":")):
        st = GA[s]["stats"]
        ax.plot([x["gen"] for x in st], [x["mean"] for x in st], color="#555555", ls=sty, lw=1.5, label=f"seed {s}")
    ax.set(xlabel="generation", ylabel="average fitness", title="Average fitness, 3 GA seeds")
    ax.legend(loc="lower right"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, "ga_fitness")


# ----------------------------------------------------------------------------- 2. GA lifelines (non-standard)
def ga_lifelines():
    h = GA[0]; G = h["params"]["generations"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    f = np.array([p["fit"] for p in h["people"]])
    lo, hi = np.percentile(f, 5), f.max()
    for p in h["people"]:
        start = p["born"] if p["born"] > 0 else -p.get("age0", 0)
        end = p["died"] if p["died"] is not None else G + 0.9
        w = 1 + 5 * np.clip((p["fit"] - lo) / (hi - lo), 0, 1)
        ax.plot([max(start, -0.4), end], [p["B"]] * 2, color=ACOL[p["act"]], lw=w, solid_capstyle="butt", alpha=0.8)
        ax.plot([max(start, -0.4)], [p["B"]], marker="|", color=ACOL[p["act"]], ms=6)
    fb = h["final_best"]
    ax.plot([G + 0.9], [fb["B"]], marker="*", ms=14, color="#191919", zorder=5, lw=0)
    ax.set_yscale("log", base=2); ax.set_yticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_yticklabels([16, 32, 64, 128, 256, 512, 1024])
    ax.set(xlabel="generation", ylabel="batch size B (log scale)", xlim=(-0.5, G + 1),
           title="Lifelines of all GA individuals (seed 0): bar = lifetime, thickness = fitness")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    hs = [Line2D([], [], color=c, lw=4, label=a) for a, c in ACOL.items()]
    hs.append(Line2D([], [], color="#191919", marker="*", ms=12, lw=0, label=f"chosen: B={fb['B']}, {fb['act']}"))
    ax.legend(handles=hs, loc="upper right", ncol=4, fontsize=9, bbox_to_anchor=(1, 1.0), framealpha=1,
              frameon=True, edgecolor="white")
    save(fig, "ga_lifelines")


# ----------------------------------------------------------------------------- 3. landscape + evaluated points
def landscape():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    Bs = sorted({k[0] for k in grid})
    ax = axs[0]
    for a in core.ACTS:
        ax.plot(Bs, [grid[(B, a)]["val_f1"] for B in Bs], color=ACOL[a], marker="o", ms=4, label=a)
    gp = {(c["B"], c["act"]): c["val_f1"] for c in GA[0]["fitness"]["cache"]}
    bp = {(c["B"], c["act"]): c["val_f1"] for c in BO[0]["fitness"]["cache"]}
    ax.scatter([k[0] for k in gp], list(gp.values()), marker="x", s=22, color=MCOL["GA"], lw=1, label="GA probes",
               zorder=3)
    ax.scatter([k[0] for k in bp], list(bp.values()), marker="+", s=50, color="#222222", lw=1, label="BO probes",
               zorder=3)
    ax.set_xscale("log", base=2); ax.set(xlabel="batch size B", ylabel="validation macro-F1", ylim=(0.84, 0.97),
                                          title="Black-box landscape (13x3 grid)")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax = axs[1]
    n = 7614
    for a in core.ACTS:
        ax.plot(Bs, [grid[(B, a)]["best_epoch"] * np.ceil(n / B) for B in Bs], color=ACOL[a], marker="o", ms=4,
                label=a)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set(xlabel="batch size B", ylabel="SGD updates until best val F1", title="Updates needed to converge")
    ax.legend(fontsize=8)
    save(fig, "landscape")


# ----------------------------------------------------------------------------- 4. BO progress + anytime comparison
def bo_progress():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axs[0]
    rows = BO[0]["rows"]
    for r in rows:
        ax.scatter(r["it"], r["f1"], color=ACOL[r["act"]], s=26, zorder=3, edgecolor="white", lw=0.5)
    ax.plot([r["it"] for r in rows], np.maximum.accumulate([r["f1"] for r in rows]), color=MCOL["BO"],
            label="best so far")
    ax.axvline(5.5, color="#999", lw=1, ls=":"); ax.text(5.8, 0.885, "random init | GP-UCB", fontsize=8, color="#666")
    ax.set(xlabel="BO iteration", ylabel="validation macro-F1", title="BO progress (seed 0)", ylim=(0.88, 0.97))
    act_legend(ax, loc="lower right", fontsize=8)
    ax = axs[1]
    for s in (0, 1, 2):
        b = [r["f1"] for r in BO[s]["rows"]]
        ax.plot(range(1, len(b) + 1), np.maximum.accumulate(b), color=MCOL["BO"], lw=1.5, label="BO" if s == 0 else None)
        rr = [r["f1"] for r in RS[s]["rows"]]
        ax.plot(range(1, len(rr) + 1), np.maximum.accumulate(rr), color=MCOL["Random"], lw=1.5, ls="--",
                label="random search" if s == 0 else None)
        # GA: best so far against the number of distinct trainings
        seen, best, xs, ys = set(), -1, [], []
        for c in GA[s]["fitness"]["calls"]:
            if (c["B"], c["act"]) not in seen:
                seen.add((c["B"], c["act"])); best = max(best, c["f1"]); xs.append(len(seen)); ys.append(best)
        ax.plot(xs, ys, color=MCOL["GA"], lw=1.5, ls="-.", label="GA" if s == 0 else None)
    gbest = max(v["val_f1"] for v in grid.values())
    ax.axhline(gbest, color="#333", lw=0.8, ls=":"); ax.text(45, gbest + 0.0005, "best grid point", fontsize=8)
    ax.set(xlabel="number of distinct trainings", ylabel="best validation F1 so far", ylim=(0.945, 0.966),
           title="Search efficiency, 3 seeds each")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "bo_progress")


# ----------------------------------------------------------------------------- 5. GP posterior (non-standard)
def bo_posterior():
    post = BO[0].get("posterior")
    if not post:
        return
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    x = np.array(post["grid"])
    for ax, a in zip(axs, core.ACTS):
        mu, sd = np.array(post[a]["mu"]), np.array(post[a]["sd"])
        ax.fill_between(2 ** x, mu - 2 * sd, mu + 2 * sd, color=ACOL[a], alpha=0.15, lw=0, label="±2 sd")
        ax.plot(2 ** x, mu, color=ACOL[a], label="GP mean")
        Bs = sorted({k[0] for k in grid})
        ax.plot(Bs, [grid[(B, a)]["val_f1"] for B in Bs], color="#333", lw=1, ls=":", label="true (grid)")
        pr = [r for r in BO[0]["rows"] if r["act"] == a]
        ax.scatter([r["B"] for r in pr], [r["f1"] for r in pr], color="#222", s=14, zorder=3, label="probes")
        ax.set_xscale("log", base=2); ax.set(title=a, xlabel="batch size B", ylim=(0.84, 0.98))
    axs[0].set_ylabel("validation macro-F1"); axs[0].legend(fontsize=7, loc="lower left")
    save(fig, "bo_posterior")


# ----------------------------------------------------------------------------- 6. final training curves
def final():
    fin = L("final.json")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    cols = {"GA": MCOL["GA"], "BO": MCOL["BO"], "worst grid point": MCOL["Random"]}
    for name, d in fin.items():
        T = np.array([r["train_f1"] for r in d["runs"]])
        e = np.arange(1, T.shape[1] + 1)
        ax.fill_between(e, T.min(0), T.max(0), color=cols[name], alpha=0.2, lw=0)
        ax.plot(e, T.mean(0), color=cols[name], ls="-" if name != "BO" else "--",
                label=f"{name}: B={d['B']}, {d['act']}, test F1 = {d['test_mean']:.4f} ± {d['test_std']:.4f}")
    ax.set(xlabel="epoch", ylabel="training macro-F1", ylim=(0.0, 1.02),
           title="Retraining on train + validation (mean and range of 3 seeds)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "final")


# ----------------------------------------------------------------------------- 7. validation tests summary
def tests():
    T = L("tests.json")
    if "surrogate" not in T:
        return
    s = T["surrogate"]
    names = [k for k in s if isinstance(s[k], dict) and "success" in s[k]]
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.9))
    y = np.arange(len(names))[::-1].astype(float)
    a1 = [100 * s[n]["success"] for n in names]
    a2 = [100 * s[n].get("best_ever_success", s[n]["success"]) for n in names]
    axs[0].set_axisbelow(True)
    axs[0].barh(y + 0.19, a1, color="#257de0", height=0.36, label="best of last generation")
    axs[0].barh(y - 0.19, a2, color="#00b894", height=0.36, label="best ever seen")
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=8)
    axs[0].set(xlabel="% runs within 0.002 of optimum", xlim=(0, 112))
    for yi, v1, v2 in zip(y, a1, a2):
        axs[0].text(v1 + 1, yi + 0.19, f"{v1:.0f}", va="center", fontsize=7)
        axs[0].text(v2 + 1, yi - 0.19, f"{v2:.0f}", va="center", fontsize=7)
    axs[0].legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    axs[1].plot(range(len(s["ga_mean_curve"])), s["ga_mean_curve"], color=MCOL["GA"])
    axs[1].set(xlabel="generation", ylabel="population average F1", title="Default GA, average of 30 seeds")
    axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, "tests")


for fn in (ga_fitness, ga_lifelines, landscape, bo_progress, bo_posterior, final, tests):
    try:
        fn(); print("ok", fn.__name__)
    except FileNotFoundError as e:
        print("skip", fn.__name__, e)
