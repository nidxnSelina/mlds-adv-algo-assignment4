"""Genetic Algorithm (no GA packages): binary chromosome, roulette-wheel parent selection, one-point crossover,
bit-flip mutation, and age-based survivor selection.

Chromosome = 12 bits
  bits 0-9  : v in [0, 1023]  ->  log2(B) = 4 + 6 * v / 1023  ->  B = round(2 ** log2(B))   (B in [16, 1024], log scale)
  bits 10-11: activation code 00 = relu, 01 = sigmoid, 10 = tanh, 11 = invalid -> repaired to a random valid code

Age-based selection: every individual lives for exactly `lifetime` generations, whatever its fitness. Initial ages
are spread evenly over 0..lifetime-1, so N/lifetime individuals die each generation and are replaced by offspring of
the current population (parents are chosen before the old ones die).
"""
import numpy as np

ACTS = ("relu", "sigmoid", "tanh")
N_BITS_B, N_BITS = 10, 12
B_MIN, B_MAX = 16, 1024


def decode(bits):
    v = int("".join(map(str, bits[:N_BITS_B])), 2)
    B = int(round(2 ** (np.log2(B_MIN) + (np.log2(B_MAX) - np.log2(B_MIN)) * v / (2 ** N_BITS_B - 1))))
    code = 2 * bits[N_BITS_B] + bits[N_BITS_B + 1]
    if code > 2:
        raise ValueError("invalid activation code 11 (should have been repaired)")
    return min(max(B, B_MIN), B_MAX), ACTS[code]


def encode(B, act):
    v = int(round((np.log2(B) - np.log2(B_MIN)) / (np.log2(B_MAX) - np.log2(B_MIN)) * (2 ** N_BITS_B - 1)))
    code = ACTS.index(act)
    return np.array([int(c) for c in format(v, "010b")] + [code // 2, code % 2], dtype=np.int8)


def repair(bits, rng):
    """Activation code 11 does not exist: replace it with one of the 3 valid codes, chosen uniformly."""
    if bits[N_BITS_B] == 1 and bits[N_BITS_B + 1] == 1:
        code = rng.integers(3)
        bits[N_BITS_B], bits[N_BITS_B + 1] = code // 2, code % 2
    return bits


def roulette_probs(fit, scaling="window"):
    """Selection probability of each individual.
    raw   : p_i = f_i / sum f            (F1 values are all ~0.9, so this is almost uniform)
    window: p_i ~ f_i - min f + 0.1 (max f - min f)   (keeps the order, stronger pressure, worst still has p > 0)
    Equal fitness (or all zero) -> uniform.
    """
    f = np.asarray(fit, float)
    if scaling == "window":
        w = f - f.min() + 0.1 * (f.max() - f.min())
    elif scaling == "raw":
        w = np.clip(f, 0, None)
    elif scaling == "uniform":                 # ablation: no selection pressure
        w = np.ones_like(f)
    else:
        raise ValueError(scaling)
    if not np.isfinite(w).all() or w.sum() <= 1e-12:
        return np.full(len(f), 1.0 / len(f))
    return w / w.sum()


def roulette(fit, n, rng, scaling="window"):
    """Spin the wheel n times (with replacement): cumulative-sum lookup of a uniform random number."""
    c = np.cumsum(roulette_probs(fit, scaling))
    c[-1] = 1.0                                 # guard against round-off
    return np.searchsorted(c, rng.random(n), side="right")


def crossover(a, b, rng, pc):
    """One-point crossover: cut point k in 1..N_BITS-1, children = a[:k]+b[k:], b[:k]+a[k:]."""
    if rng.random() >= pc:
        return a.copy(), b.copy(), None
    k = int(rng.integers(1, N_BITS))
    return np.concatenate([a[:k], b[k:]]), np.concatenate([b[:k], a[k:]]), k


def mutate(bits, rng, pm):
    flip = rng.random(N_BITS) < pm
    bits = bits.copy(); bits[flip] ^= 1
    return bits


def run_ga(fitness, pop_size=12, generations=20, lifetime=3, pc=0.9, pm=1.0 / N_BITS, scaling="window", seed=0,
           init=None, verbose=False):
    """fitness(B, act) -> float. Returns a history dict (per-generation stats, all individuals, final best)."""
    if pop_size < 2:
        raise ValueError("population needs at least 2 individuals for crossover")
    if lifetime < 1:
        raise ValueError("lifetime must be >= 1")
    rng = np.random.default_rng(seed)
    if init is None:
        pop = [repair(rng.integers(0, 2, N_BITS).astype(np.int8), rng) for _ in range(pop_size)]
    else:
        pop = [encode(B, a) for B, a in init]
    ages = list(rng.permutation([i % lifetime for i in range(pop_size)]))   # balanced: N/lifetime die per generation
    ids = list(range(pop_size)); next_id = pop_size
    people = {}                                  # id -> record (for the lifeline plot)
    fit = []
    for i, ch in zip(ids, pop):
        B, act = decode(ch)
        fit.append(fitness(B, act))
        people[i] = dict(id=i, B=B, act=act, fit=fit[-1], born=0, died=None, parents=None, cut=None,
                         age0=int(ages[len(fit) - 1]))
    stats = []

    def record(g, n_new):
        f = np.array(fit)
        stats.append(dict(gen=g, mean=float(f.mean()), max=float(f.max()), min=float(f.min()),
                          best=dict(zip(("B", "act"), decode(pop[int(f.argmax())]))),
                          n_unique=len({tuple(c) for c in pop}), n_new=n_new,
                          members=[dict(id=ids[j], B=decode(pop[j])[0], act=decode(pop[j])[1], fit=fit[j],
                                        age=int(ages[j])) for j in range(len(pop))]))
        if verbose:
            s = stats[-1]
            print(f"gen {g:2d}: mean {s['mean']:.4f} max {s['max']:.4f} best {s['best']} unique {s['n_unique']} "
                  f"new {n_new}", flush=True)

    record(0, pop_size)
    for g in range(1, generations + 1):
        ages = [a + 1 for a in ages]
        dead = [j for j in range(pop_size) if ages[j] >= lifetime]
        children = []
        while len(children) < len(dead):
            p1, p2 = roulette(fit, 2, rng, scaling)
            c1, c2, k = crossover(pop[p1], pop[p2], rng, pc)
            for c in (c1, c2):
                children.append((repair(mutate(c, rng, pm), rng), (ids[p1], ids[p2]), k))
        for j, (ch, par, k) in zip(dead, children):     # extra child of the last pair is dropped
            people[ids[j]]["died"] = g
            B, act = decode(ch)
            pop[j], ages[j], ids[j] = ch, 0, next_id
            fit[j] = fitness(B, act)
            people[next_id] = dict(id=next_id, B=B, act=act, fit=fit[j], born=g, died=None, parents=par, cut=k)
            next_id += 1
        record(g, len(dead))
    f = np.array(fit); j = int(f.argmax())
    B, act = decode(pop[j])
    allfit = [p["fit"] for p in people.values()]
    best_ever = max(people.values(), key=lambda p: p["fit"])
    return dict(stats=stats, people=list(people.values()), final_best=dict(B=B, act=act, fit=float(f[j])),
                best_ever=dict(B=best_ever["B"], act=best_ever["act"], fit=best_ever["fit"]),
                n_individuals=len(allfit),
                params=dict(pop_size=pop_size, generations=generations, lifetime=lifetime, pc=pc, pm=pm,
                            scaling=scaling, seed=seed))
