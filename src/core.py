"""Shared code: digit data, the MLP, SGD training to convergence, macro-F1, and the cached black-box fitness.

The black-box function used by both tuners is
    f(B, act) = validation macro-F1 at convergence of an MLP trained with mini-batch SGD (batch size B, hidden activation act).
"Convergence" = early stopping: training stops when the validation F1 has not improved for PATIENCE epochs
(or after MAX_EPOCHS); f is the best validation F1 seen.
"""
import json, math, os, time, zlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
ACTS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024
N_CLASSES = 10

# training settings (fixed, not tuned)
HIDDEN = 128
LR = 0.1
MAX_EPOCHS = 1000
PATIENCE = 20
SPLIT_SEED = 0


# ----------------------------------------------------------------------------- data
def preprocess(x):
    """Flip so background = 0 and ink = 1, flatten to 784 values."""
    return (1.0 - np.asarray(x, np.float32)).reshape(len(x), -1)


def load_digits():
    """All writers pooled, keep labels 0-9 only. Returns (x_train_full, y_train_full), (x_test, y_test)."""
    tr = np.load(os.path.join(DATA, "train_data.npy"), allow_pickle=True)
    te = np.load(os.path.join(DATA, "test_data.npy"), allow_pickle=True)
    x = np.concatenate([c["images"] for c in tr]); y = np.concatenate([c["labels"] for c in tr]).astype(np.int64)
    xt = np.asarray(te[0]["images"]); yt = np.asarray(te[0]["labels"], np.int64)
    m, mt = y < N_CLASSES, yt < N_CLASSES
    return (preprocess(x[m]), y[m]), (preprocess(xt[mt]), yt[mt])


def stratified_split(y, val_frac=0.2, seed=SPLIT_SEED):
    """80/20 split that keeps the class proportions; every class gets at least one sample on each side."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_va = min(max(1, int(round(val_frac * len(idx)))), len(idx) - 1)
        va.append(idx[:n_va]); tr.append(idx[n_va:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


_CACHE = {}


def get_data(shuffle_labels=False):
    """(xtr, ytr, xva, yva, xte, yte) as numpy arrays. The test set is returned only for the final evaluation."""
    key = ("data", shuffle_labels)
    if key not in _CACHE:
        (x, y), (xt, yt) = load_digits()
        tr, va = stratified_split(y)
        ytr = y[tr].copy()
        if shuffle_labels:                       # sanity test: break the image-label link in the training split
            np.random.default_rng(123).shuffle(ytr)
        _CACHE[key] = (x[tr], ytr, x[va], y[va], xt, yt)
    return _CACHE[key]


# ----------------------------------------------------------------------------- model
ACT_LAYERS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


def make_model(act, hidden=HIDDEN):
    """784 -> hidden (act) -> 10."""
    if act not in ACT_LAYERS:
        raise ValueError(f"activation must be one of {ACTS}, got {act!r}")
    return nn.Sequential(nn.Linear(784, hidden), ACT_LAYERS[act](), nn.Linear(hidden, N_CLASSES))


def macro_f1(y_true, y_pred):
    # zero_division=0: a class that is never predicted counts as F1 = 0 instead of raising a warning
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0))


@torch.no_grad()
def predict(model, x, bs=4096):
    model.eval()
    out = torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])
    model.train()
    return out.cpu().numpy()


def check_batch(B):
    if isinstance(B, bool) or int(B) != B:
        raise ValueError(f"batch size must be an integer, got {B!r}")
    B = int(B)
    if not B_MIN <= B <= B_MAX:
        raise ValueError(f"batch size must be in [{B_MIN}, {B_MAX}], got {B}")
    return B


def train(B, act, seed=0, xtr=None, ytr=None, xva=None, yva=None, epochs=None, lr=LR, patience=PATIENCE,
          max_epochs=MAX_EPOCHS, device="cpu", log_train=False):
    """Mini-batch SGD. If xva is given: early stopping on val F1. If epochs is given: train exactly that many epochs.

    Returns a dict with the best val F1, the epoch it happened, per-epoch curves, and flags for divergence / no
    convergence. The last partial batch of every epoch is kept, so every sample is used once per epoch.
    """
    B = check_batch(B)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make_model(act).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.as_tensor(xtr, device=device); Ytr = torch.as_tensor(ytr, device=device)
    Xva = torch.as_tensor(xva, device=device) if xva is not None else None
    n = len(Ytr)
    hist = dict(val_f1=[], train_f1=[], loss=[])
    best, best_ep, best_state, bad = -1.0, 0, None, 0
    diverged = False
    n_ep = epochs if epochs is not None else max_epochs
    for ep in range(1, n_ep + 1):
        perm = torch.randperm(n, generator=g).to(device)
        tot = torch.zeros((), device=device)
        for i in range(0, n, B):
            idx = perm[i:i + B]
            loss = lossf(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.detach() * len(idx)
        tot = tot.item() / n
        hist["loss"].append(tot)
        if not math.isfinite(tot):              # divergence: stop, fitness = best so far (0 if never finite)
            diverged = True
            break
        if log_train:
            hist["train_f1"].append(macro_f1(ytr, predict(model, Xtr)))
        if Xva is not None:
            f = macro_f1(yva, predict(model, Xva))
            hist["val_f1"].append(f)
            if f > best:
                best, best_ep, bad = f, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if epochs is None and bad >= patience:
                    break
    converged = Xva is None or (bad >= patience)
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(B=B, act=act, seed=seed, val_f1=max(best, 0.0), best_epoch=best_ep, epochs_run=len(hist["loss"]),
                converged=bool(converged and not diverged), diverged=diverged, hist=hist, model=model)


# ----------------------------------------------------------------------------- black-box fitness
def config_seed(B, act, base=0):
    """Deterministic seed per configuration, so f(B, act) is a fixed function and caching is valid."""
    return zlib.crc32(f"{B}-{act}-{base}".encode()) % (2 ** 31)


class Fitness:
    """Cached black box f(B, act). Records every call (for plots) and the number of real trainings."""

    def __init__(self, device="cpu", shuffle_labels=False, base_seed=0, log=None, verbose=True):
        self.device, self.shuffle, self.base, self.verbose = device, shuffle_labels, base_seed, verbose
        self.cache, self.calls, self.log = {}, [], log
        self.t0 = time.time()

    def __call__(self, B, act):
        B = check_batch(B)
        key = (B, act)
        hit = key in self.cache
        if not hit:
            xtr, ytr, xva, yva, _, _ = get_data(self.shuffle)
            r = train(B, act, seed=config_seed(B, act, self.base), xtr=xtr, ytr=ytr, xva=xva, yva=yva,
                      device=self.device)
            self.cache[key] = {k: r[k] for k in ("val_f1", "best_epoch", "epochs_run", "converged", "diverged")}
            self.cache[key]["val_curve"] = r["hist"]["val_f1"]
            if self.verbose:
                c = self.cache[key]
                print(f"  [{time.time() - self.t0:6.0f}s] B={B:4d} {act:7s} F1={c['val_f1']:.4f} "
                      f"best_ep={c['best_epoch']:3d} ran={c['epochs_run']:3d}"
                      f"{'' if c['converged'] else ' (NOT CONVERGED)'}", flush=True)
        self.calls.append(dict(B=B, act=act, f1=self.cache[key]["val_f1"], cached=hit))
        return self.cache[key]["val_f1"]

    @property
    def n_train(self):
        return len(self.cache)

    def dump(self):
        return dict(cache=[dict(B=k[0], act=k[1], **v) for k, v in self.cache.items()], calls=self.calls)


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)
