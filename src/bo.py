"""Bayesian Optimization with the `bayesian-optimization` package (fmfn/BayesianOptimization, v3).

Search space given to the package:
  log2B in [4, 10] (continuous, B = round(2 ** log2B), so B covers [16, 1024] on a log scale)
  act   in {relu, sigmoid, tanh} (categorical; the package one-hot encodes it for the GP kernel)
Default acquisition: Upper Confidence Bound (kappa = 2.576), GP with a Matern 2.5 kernel.

Duplicate guard (guard=True): once the GP is confident everywhere, UCB keeps suggesting a point that maps to an
already-trained (B, act). The package refuses to register duplicates, its state never changes, and it proposes the
same point for the rest of the budget (seen in my first seed-0 run). With the guard, such a suggestion is replaced
by a random point, so every iteration trains a new configuration.
"""
import warnings
import numpy as np
from bayes_opt import BayesianOptimization, acquisition

ACTS = ("relu", "sigmoid", "tanh")


def to_B(log2B):
    """Round to an integer batch size and clip to [16, 1024] (the package may return values at the exact bounds)."""
    return int(min(max(round(2 ** float(log2B)), 16), 1024))


def run_bo(fitness, init_points=5, n_iter=25, seed=0, kappa=2.576, verbose=2, guard=True):
    """fitness(B, act) -> float. Returns the progress table (every probe in order) and the best point."""
    warnings.filterwarnings("ignore", message="Non-float parameters")
    rows = []

    def f(log2B, act, kind):
        B = to_B(log2B)
        y = fitness(B, act)
        rows.append(dict(it=len(rows) + 1, log2B=float(log2B), B=B, act=act, f1=float(y), kind=kind))
        if verbose:
            best = max(r["f1"] for r in rows)
            print(f"| {rows[-1]['it']:4d} | {kind:9s} | {float(log2B):6.3f} | {B:5d} | {act:8s} | {y:.4f} | "
                  f"{best:.4f} |{' *' if y == best else ''}", flush=True)
        return y

    opt = BayesianOptimization(None, {"log2B": (4.0, 10.0), "act": ACTS}, random_state=seed, verbose=0,
                               acquisition_function=acquisition.UpperConfidenceBound(kappa=kappa, random_state=seed))
    if verbose:
        print("| iter | step      | log2B  |     B | act      | val F1 | best   |")
    rng = np.random.RandomState(seed)
    seen = set()
    for i in range(init_points + n_iter):
        kind = "random" if i < init_points else "GP-UCB"
        if i < init_points:
            p = opt.space.random_sample(random_state=rng)
            p = opt.space.array_to_params(p)
        else:
            p = opt.suggest()
            if guard and (to_B(p["log2B"]), p["act"]) in seen:
                kind = "dup->rand"
                p = opt.space.array_to_params(opt.space.random_sample(random_state=rng))
        key = (to_B(p["log2B"]), p["act"])
        y = f(p["log2B"], p["act"], kind)
        seen.add(key)
        try:
            opt.register(params=p, target=y)
        except Exception:                        # exact duplicate (only possible without the guard): skip
            pass
    best = opt.max
    out = dict(rows=rows, best=dict(B=to_B(best["params"]["log2B"]), act=best["params"]["act"],
                                    log2B=float(best["params"]["log2B"]), f1=float(best["target"])),
               params=dict(init_points=init_points, n_iter=n_iter, seed=seed, kappa=kappa))
    # GP posterior over log2B for each activation (for the posterior plot)
    try:
        grid = np.linspace(4, 10, 121)
        post = {}
        for a in ACTS:
            mu, sd = opt.predict([{"log2B": x, "act": a} for x in grid], return_std=True)
            post[a] = dict(mu=np.asarray(mu).tolist(), sd=np.asarray(sd).tolist())
        out["posterior"] = dict(grid=grid.tolist(), **post)
    except Exception as e:                       # plotting extra only; never fail the run because of it
        out["posterior_error"] = repr(e)
    return out
