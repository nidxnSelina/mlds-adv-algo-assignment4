"""Experiments on the real black box (MLP on EMNIST digits).

Usage (from the repo root):  python src/experiments.py <step> [--device cpu|cuda] [--seed S]
  grid     ground-truth landscape: 13 batch sizes x 3 activations
  ga       Part 1: Genetic Algorithm (pop 12, 20 generations, lifetime 3)          -> results/ga_s{S}.json
  bo       Part 2: Bayesian Optimization (5 random + 25 guided probes)              -> results/bo_s{S}.json
  random   baseline: random search with the same number of trainings as BO          -> results/random_s{S}.json
  final    retrain GA / BO choices on train+val, test F1 (3 seeds)                  -> results/final.json
  noise    seed-to-seed noise of the black box (5 training seeds, 7 configs)        -> results/noise.json
  shuffle  label-shuffle sanity check (black box + a short GA)                      -> results/shuffle.json
  recheck  re-evaluate the GA and BO choices with 5 fresh training seeds (winner's curse) -> results/recheck.json
  longrun  3000-epoch runs: is the batch-size ranking an artifact of early stopping? -> results/longrun.json
"""
import argparse, contextlib, io, re, sys, time
import numpy as np
import torch

import core, ga, bo

GRID_B = [16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024]
GA_KW = dict(pop_size=12, generations=20, lifetime=3, pc=0.9, pm=1 / 12, scaling="window")
BO_KW = dict(init_points=5, n_iter=25)


class Tee(io.TextIOBase):
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s); st.flush()
        return len(s)


def step_grid(a):
    F = core.Fitness(a.device)
    for act in core.ACTS:
        for B in GRID_B:
            F(B, act)
    core.save_json(F.dump(), "grid.json")


def step_ga(a):
    F = core.Fitness(a.device)
    t = time.time()
    h = ga.run_ga(F, seed=a.seed, verbose=True, **GA_KW)
    h.update(fitness=F.dump(), n_train=F.n_train, seconds=time.time() - t)
    core.save_json(h, f"ga_s{a.seed}.json")
    print("final best:", h["final_best"], "best ever:", h["best_ever"], "trainings:", F.n_train)


def step_bo(a):
    F = core.Fitness(a.device, verbose=False)
    buf = io.StringIO()
    t = time.time()
    with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
        r = bo.run_bo(F, seed=a.seed, **BO_KW)
    r.update(progress=re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue()), fitness=F.dump(), n_train=F.n_train,
             seconds=time.time() - t)
    core.save_json(r, f"bo_s{a.seed}.json")
    print("best:", r["best"], "trainings:", F.n_train)


def step_random(a):
    F = core.Fitness(a.device)
    rng = np.random.default_rng(1000 + a.seed)
    n = BO_KW["init_points"] + BO_KW["n_iter"]
    rows = []
    for i in range(n):
        B = bo.to_B(rng.uniform(4, 10)); act = core.ACTS[rng.integers(3)]
        rows.append(dict(it=i + 1, B=B, act=act, f1=F(B, act)))
    best = max(rows, key=lambda r: r["f1"])
    core.save_json(dict(rows=rows, best=best, fitness=F.dump()), f"random_s{a.seed}.json")


def final_train(B, act, epochs, seed, device):
    """Train on train+val (no early stopping, fixed number of epochs), report training F1 per epoch and test F1."""
    xtr, ytr, xva, yva, xte, yte = core.get_data()
    X = np.concatenate([xtr, xva]); Y = np.concatenate([ytr, yva])
    r = core.train(B, act, seed=seed, xtr=X, ytr=Y, epochs=epochs, device=device, log_train=True)
    test = core.macro_f1(yte, core.predict(r["model"], torch.as_tensor(xte, device=device)))
    return dict(B=B, act=act, seed=seed, epochs=epochs, train_f1=r["hist"]["train_f1"], loss=r["hist"]["loss"],
                test_f1=test)


def step_final(a):
    out = {}
    g = core.load_json("ga_s0.json"); b = core.load_json("bo_s0.json")
    cache = {(c["B"], c["act"]): c for c in g["fitness"]["cache"] + b["fitness"]["cache"]}
    grid = {(c["B"], c["act"]): c for c in core.load_json("grid.json")["cache"]}
    chosen = {"GA": (g["final_best"]["B"], g["final_best"]["act"]), "BO": (b["best"]["B"], b["best"]["act"]),
              "worst grid point": min(grid, key=lambda k: grid[k]["val_f1"])}
    for name, (B, act) in chosen.items():
        ep = (cache.get((B, act)) or grid[(B, act)])["best_epoch"]   # epochs where tuning found the best val F1
        runs = [final_train(B, act, ep, s, a.device) for s in (0, 1, 2)]
        out[name] = dict(B=B, act=act, epochs=ep, runs=runs, test_mean=float(np.mean([r["test_f1"] for r in runs])),
                         test_std=float(np.std([r["test_f1"] for r in runs])))
        print(name, B, act, ep, "test F1 %.4f +- %.4f" % (out[name]["test_mean"], out[name]["test_std"]), flush=True)
    core.save_json(out, "final.json")


def step_noise(a):
    configs = [(16, "relu"), (32, "relu"), (64, "relu"), (128, "relu"), (512, "relu"), (16, "tanh"), (64, "sigmoid")]
    out = []
    for B, act in configs:
        vals = []
        for s in range(1, 6):
            F = core.Fitness(a.device, base_seed=s, verbose=False)
            vals.append(F(B, act))
        out.append(dict(B=B, act=act, vals=vals, mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1))))
        print(out[-1], flush=True)
    core.save_json(out, "noise.json")


def step_shuffle(a):
    F = core.Fitness(a.device, shuffle_labels=True)
    pts = [(16, "relu"), (128, "tanh"), (1024, "sigmoid")]
    direct = [dict(B=B, act=act, f1=F(B, act)) for B, act in pts]
    h = ga.run_ga(F, seed=0, verbose=True, **dict(GA_KW, generations=6))
    core.save_json(dict(direct=direct, ga=h["stats"], fitness=F.dump()), "shuffle.json")


def step_recheck(a):
    out = {}
    for name, f, key in (("GA", "ga_s0.json", "final_best"), ("BO", "bo_s0.json", "best")):
        d = core.load_json(f)[key]
        vals = [core.Fitness(a.device, base_seed=s, verbose=False)(d["B"], d["act"]) for s in range(1, 6)]
        out[name] = dict(B=d["B"], act=d["act"], tuned=d.get("fit", d.get("f1")), fresh=vals,
                         fresh_mean=float(np.mean(vals)), fresh_std=float(np.std(vals, ddof=1)))
        print(name, out[name], flush=True)
    core.save_json(out, "recheck.json")


def step_longrun(a):
    xtr, ytr, xva, yva, _, _ = core.get_data()
    out = []
    for B in (16, 128, 1024):
        r = core.train(B, "relu", seed=core.config_seed(B, "relu"), xtr=xtr, ytr=ytr, xva=xva, yva=yva,
                       patience=10 ** 9, max_epochs=3000, device=a.device)
        v = r["hist"]["val_f1"]
        out.append(dict(B=B, act="relu", best=r["val_f1"], best_epoch=r["best_epoch"], curve=v[::10],
                        f1_at={e: v[e - 1] for e in (100, 300, 1000, 3000)}))
        print(B, out[-1]["best"], out[-1]["best_epoch"], out[-1]["f1_at"], flush=True)
    core.save_json(out, "longrun.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step"); p.add_argument("--device", default="cpu"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(1)
    globals()[f"step_{a.step}"](a)
