"""Validation tests for the GA and BO. Most use cheap synthetic fitness functions, so each optimizer can be repeated
many times and compared with known optima. Usage:  python src/tests.py [name ...]   (no name = all)

  roulette   empirical selection frequencies match the roulette probabilities (chi-square); edge inputs
  encoding   every 12-bit chromosome decodes to a valid (B, act); B covers [16, 1024]; boundaries
  age        every individual lives exactly `lifetime` generations; N/lifetime replacements per generation
  surrogate  GA variants vs random search on a surrogate of the real landscape (100 seeds each)
  bo_surr    BO vs random search on the same surrogate (30 seeds)
  moved      move the optimum to (B=600, sigmoid): both tuners must follow it (no built-in bias)
  flat       constant fitness: roulette is uniform, GA keeps diversity, nothing crashes
  noisy      fitness + Gaussian noise (sigma measured on the real black box): how much do the tuners degrade?
"""
import json, os, sys, time
import numpy as np
from scipy.stats import chisquare

import core, ga, bo

OUT = os.path.join(core.RESULTS, "tests.json")
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(name, obj):
    RES[name] = obj
    core.save_json(RES, "tests.json")
    print(f"--- {name}: {json.dumps(obj, default=float)[:600]}", flush=True)


# ----------------------------------------------------------------------------- synthetic fitness functions
def surrogate():
    """Real landscape from results/grid.json, linearly interpolated in log2(B) for each activation."""
    g = core.load_json("grid.json")["cache"]
    tab = {a: sorted((np.log2(c["B"]), c["val_f1"]) for c in g if c["act"] == a) for a in core.ACTS}
    def f(B, act):
        x, y = zip(*tab[act]); return float(np.interp(np.log2(B), x, y))
    allv = [(f(B, a), B, a) for a in core.ACTS for B in range(16, 1025)]
    return f, max(allv)


def moved(B, act):
    """Same shape as the real landscape but the optimum is at B = 600 with sigmoid."""
    d = (np.log2(B) - np.log2(600)) ** 2
    return float(0.96 - 0.01 * d + {"relu": -0.02, "sigmoid": 0.0, "tanh": -0.01}[act])


class Counter:
    """Wraps a fitness function: caches like the real black box and counts unique evaluations."""
    def __init__(self, f, noise=0.0, seed=0):
        self.f, self.noise, self.cache = f, noise, {}
        self.rng = np.random.default_rng(seed)
    def __call__(self, B, act):
        if (B, act) not in self.cache:
            self.cache[(B, act)] = self.f(B, act) + (self.rng.normal(0, self.noise) if self.noise else 0.0)
        return self.cache[(B, act)]


def random_search(f, n, seed):
    rng = np.random.default_rng(seed)
    best = (-1, None)
    for _ in range(n):
        B = bo.to_B(rng.uniform(4, 10)); act = core.ACTS[rng.integers(3)]
        best = max(best, (f(B, act), (B, act)))
    return best


def summarize(regrets, hits, n_eval):
    return dict(mean_regret=float(np.mean(regrets)), median_regret=float(np.median(regrets)),
                p90_regret=float(np.percentile(regrets, 90)), success=float(np.mean(hits)),
                mean_unique_evals=float(np.mean(n_eval)))


# ----------------------------------------------------------------------------- tests
def t_roulette():
    rng = np.random.default_rng(0)
    out = {}
    fit = np.array([0.96, 0.95, 0.94, 0.93, 0.90, 0.85])
    for sc in ("raw", "window"):
        p = ga.roulette_probs(fit, sc)
        n, reps = 20_000, 200
        cnts = [np.bincount(ga.roulette(fit, n, rng, sc), minlength=len(fit)) for _ in range(reps)]
        pv = np.array([chisquare(c, p * n).pvalue for c in cnts])
        # if the wheel is correct, p-values are uniform on [0, 1]: about 5% below 0.05, mean about 0.5
        out[sc] = dict(expected=p.round(4).tolist(), observed=(np.sum(cnts, 0) / (n * reps)).round(4).tolist(),
                       frac_p_below_0_05=float(np.mean(pv < 0.05)), mean_p=float(pv.mean()),
                       best_to_worst=float(p[0] / p[-1]))
    edges = {"all equal": [0.9] * 5, "all zero": [0.0] * 5, "one non-zero": [0, 0, 0.5, 0, 0], "single": [0.7]}
    out["edges"] = {k: ga.roulette_probs(v, "window").round(3).tolist() for k, v in edges.items()}
    out["edges_raw"] = {k: ga.roulette_probs(v, "raw").round(3).tolist() for k, v in edges.items()}
    save("roulette", out)


def t_encoding():
    rng = np.random.default_rng(0)
    Bs, acts, repaired = set(), {a: 0 for a in core.ACTS}, 0
    for v in range(2 ** ga.N_BITS):
        bits = np.array([int(c) for c in format(v, "012b")], np.int8)
        repaired += int(bits[10] == 1 and bits[11] == 1)
        B, act = ga.decode(ga.repair(bits.copy(), rng))
        assert core.B_MIN <= B <= core.B_MAX and act in core.ACTS
        Bs.add(B); acts[act] += 1
    rt = max(abs(ga.decode(ga.encode(B, "relu"))[0] - B) / B for B in range(16, 1025))
    # one-point crossover: children take a prefix from one parent and the suffix from the other
    a, b = np.zeros(12, np.int8), np.ones(12, np.int8)
    c1, c2, k = ga.crossover(a, b, np.random.default_rng(3), pc=1.0)
    ok = c1[:k].sum() == 0 and c1[k:].all() and c2[:k].all() and c2[k:].sum() == 0
    save("encoding", dict(n_chromosomes=2 ** 12, distinct_B=len(Bs), min_B=min(Bs), max_B=max(Bs),
                          act_counts_after_repair=acts, n_invalid_code_repaired=repaired,
                          max_round_trip_rel_error=float(rt), crossover_ok=bool(ok), cut=k,
                          bo_bounds=[bo.to_B(4.0), bo.to_B(10.0), bo.to_B(3.99), bo.to_B(10.01)]))


def t_age():
    f = Counter(moved)
    out = {}
    for L in (1, 3, 6):
        h = ga.run_ga(f, pop_size=12, generations=20, lifetime=L, seed=1)
        life = [p["died"] - p["born"] for p in h["people"] if p["died"] is not None and p["born"] > 0]
        newc = [s["n_new"] for s in h["stats"][1:]]
        out[f"L={L}"] = dict(lifespans=sorted(set(life)), replaced_per_gen=sorted(set(newc)),
                             n_individuals=h["n_individuals"])
    save("age", out)


def t_surrogate():
    f, (opt, Bo, ao) = surrogate()
    tol = 0.002
    variants = {"GA window (default)": dict(scaling="window"), "GA raw roulette": dict(scaling="raw"),
                "GA no selection": dict(scaling="uniform"), "GA no mutation": dict(pm=0.0),
                "GA no crossover": dict(pc=0.0)}
    out = dict(optimum=dict(B=Bo, act=ao, f1=opt), tol=tol)
    budgets = []
    for name, kw in variants.items():
        reg, hit, ne, div, regbe = [], [], [], [], []
        for s in range(100):
            c = Counter(f)
            h = ga.run_ga(c, seed=s, **dict(dict(pop_size=12, generations=20, lifetime=3), **kw))
            r = opt - h["final_best"]["fit"]
            reg.append(r); hit.append(r <= tol); ne.append(len(c.cache)); div.append(h["stats"][-1]["n_unique"])
            regbe.append(opt - h["best_ever"]["fit"])
        out[name] = summarize(reg, hit, ne); out[name]["final_unique_genotypes"] = float(np.mean(div))
        out[name]["best_ever_success"] = float(np.mean(np.array(regbe) <= tol))
        out[name]["best_ever_mean_regret"] = float(np.mean(regbe))
        budgets.append(np.mean(ne))
    n = int(round(np.mean(budgets[:1])))
    reg, hit = [], []
    for s in range(100):
        v, _ = random_search(f, n, 500 + s); reg.append(opt - v); hit.append(opt - v <= tol)
    out[f"random search ({n} evals)"] = summarize(reg, hit, [n])
    # mean/max curves of the default GA (averaged over seeds) to check that the population improves
    curves = np.array([[s["mean"] for s in ga.run_ga(Counter(f), seed=s)["stats"]] for s in range(30)])
    out["ga_mean_curve"] = curves.mean(0).round(4).tolist()
    save("surrogate", out)


def t_bo_surr():
    f, (opt, Bo, ao) = surrogate()
    tol = 0.002
    reg, hit, regr, hitr = [], [], [], []
    for s in range(30):
        r = bo.run_bo(Counter(f), seed=s, verbose=0)
        reg.append(opt - r["best"]["f1"]); hit.append(reg[-1] <= tol)
        v, _ = random_search(f, 30, 900 + s); regr.append(opt - v); hitr.append(opt - v <= tol)
    save("bo_surr", {"BO (30 evals)": summarize(reg, hit, [30]), "random search (30 evals)": summarize(regr, hitr, [30])})


def t_moved():
    out = {}
    gres = [ga.run_ga(Counter(moved), seed=s)["final_best"] for s in range(30)]
    bres = [bo.run_bo(Counter(moved), seed=s, verbose=0)["best"] for s in range(10)]
    for name, rs in (("GA", gres), ("BO", bres)):
        Bs = np.array([r["B"] for r in rs])
        out[name] = dict(runs=len(rs), frac_sigmoid=float(np.mean([r["act"] == "sigmoid" for r in rs])),
                         median_B=float(np.median(Bs)), B_within_25pct=float(np.mean(np.abs(Bs - 600) <= 150)))
    save("moved", out)


def t_flat():
    h = ga.run_ga(lambda B, a: 0.5, seed=0)
    r = bo.run_bo(lambda B, a: 0.5, seed=0, verbose=0)
    save("flat", dict(ga_unique_final=h["stats"][-1]["n_unique"], ga_mean=h["stats"][-1]["mean"],
                      ga_roulette=ga.roulette_probs([0.5] * 4).tolist(),
                      bo_distinct_points=len({(x["B"], x["act"]) for x in r["rows"]})))


def t_noisy():
    f, (opt, Bo, ao) = surrogate()
    sig = 0.003
    if os.path.exists(os.path.join(core.RESULTS, "noise.json")):
        sig = float(np.mean([c["std"] for c in core.load_json("noise.json")]))
    out = dict(sigma=sig)
    for name, run in (("GA", lambda c, s: ga.run_ga(c, seed=s)["final_best"]["fit"]),
                      ("BO", lambda c, s: bo.run_bo(c, seed=s, verbose=0)["best"]["f1"])):
        true_reg, optimism = [], []
        for s in range(30 if name == "GA" else 15):
            c = Counter(f, noise=sig, seed=s)
            reported = run(c, s)
            key = [k for k, v in c.cache.items() if v == reported][0]
            true_reg.append(opt - f(*key)); optimism.append(reported - f(*key))
        out[name] = dict(mean_true_regret=float(np.mean(true_reg)), success=float(np.mean(np.array(true_reg) <= 0.002)),
                         mean_optimism=float(np.mean(optimism)))
    save("noisy", out)


TESTS = dict(roulette=t_roulette, encoding=t_encoding, age=t_age, surrogate=t_surrogate, bo_surr=t_bo_surr,
             moved=t_moved, flat=t_flat, noisy=t_noisy)

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    for n in (sys.argv[1:] or TESTS):
        t = time.time(); TESTS[n](); print(f"    ({time.time() - t:.0f}s)")
