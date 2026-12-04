"""Pooled, local, FedAvg and other federated strategies on FLamby's Fed-ISIC2019, on one GPU.

    python isic.py --method pooled --seed 0
    python isic.py --method fedavg --T 100 --seed 0
    python isic.py --method local --seed 0
    python isic.py --method fedavg --T 1 --keep-opt --out results_keepopt
    python isic.py --method fedprox --mu 0.01 --T 97 --keep-opt --out results_algos
    python isic.py --method fedadam --server-lr 0.01 --T 97 --keep-opt --out results_algos
    python isic.py --method pooled --epochs 1 --max-images 512    # quick smoke test

Six hospitals, 8 skin-lesion classes, about 23k dermoscopy images. Model,
loss, batch size and augmentations are FLamby's: EfficientNet-b0 pretrained on
ImageNet, weighted focal loss, batch 64, random crops of 200 px.

Training budget is counted in pooled-equivalent epochs, as in
fl-tabular/local_steps.py: one epoch = the SGD steps one pass over the pooled
training data takes. Pooled runs that many steps. FedAvg runs budget / T
rounds; each round every hospital starts from the global model, takes T steps
on its own data, and the server averages the six models weighted by hospital
size. Local trains one model per hospital for --epochs passes over its own
data only.

Every method uses the same optimizer (--opt, default Adam at FLamby's lr
5e-4). FedAvg starts a fresh optimizer at each hospital every round, so Adam's
moment estimates never cross between hospitals. With --keep-opt each hospital
instead keeps its own optimizer for the whole run: every round it loads the
global weights but carries its Adam moments (or SGD momentum) over from its
previous round. The state still never leaves the hospital, and the run is
logged with opt "<opt>-keep".

Other federated strategies run the same rounds as FedAvg (same budget, T,
hospital sampling and weighting) and change one side of it:

  on the hospitals
    fedprox     adds mu/2 * ||w - w_global||^2 to each hospital's loss, pulling
                its weights back toward the round's global model (Li et al. 2020).
    scaffold    adds c - c_i to every gradient, where c_i estimates hospital
                i's mean gradient last round and c their size-weighted average,
                so each hospital steps roughly along the global gradient
                (Karimireddy et al. 2020). c_i is the mean of the hospital's raw
                minibatch gradients over its T steps: with plain SGD that equals
                the paper's option II, and it stays well defined under Adam.
                c and c_i start at zero, so round 1 is plain FedAvg.
  on the server, which gets delta = average of the hospitals' models - global model
    fedavgm     m = beta1 * m + delta;  w += server_lr * m  (Hsu et al. 2019).
                server_lr 1, beta1 0 is FedAvg. Default 0.1 and 0.9: the
                steady-state step server_lr / (1 - beta1) is FedAvg's.
    fedadam     Adam on delta (Reddi et al. 2021, no bias correction):
    fedyogi     m = beta1 * m + (1 - beta1) * delta, v updated per the method,
    fedadagrad  w += server_lr * m / (sqrt(v) + tau).
                Their server_lr needs tuning: it caps how far a weight moves
                per round, so few-round runs (large T) need a larger one.

Only trainable weights get the server optimizer and SCAFFOLD's correction;
BatchNorm's running statistics are averaged as in FedAvg. Hyperparameters go
into the method name in the CSVs (e.g. "fedprox-mu0.01", "fedadam-slr0.01"),
so runs with different settings stay apart in summarize.py.

Writes, under results/:
    isic.csv              test scores along the way, per hospital and over all patients
    isic_predictions.csv  final model's class probabilities per test image
"""
import argparse
import csv
import fcntl
import os
import random
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader, Subset

from flamby.datasets.fed_isic2019 import (BATCH_SIZE, LR, NUM_CLIENTS, Baseline,
                                          BaselineLoss, FedIsic2019)

p = argparse.ArgumentParser()
CLIENT_SIDE = ["fedavg", "fedprox", "scaffold"]
SERVER_SIDE = ["fedavgm", "fedadam", "fedyogi", "fedadagrad"]
FEDERATED = CLIENT_SIDE + SERVER_SIDE
p.add_argument("--method", choices=["pooled", "local", *FEDERATED], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=float, default=20, help="pooled-equivalent epochs (FLamby: 20)")
p.add_argument("--T", type=int, default=100, help="federated: local steps per round")
p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
p.add_argument("--lr", type=float, default=LR)
p.add_argument("--keep-opt", action="store_true",
               help="federated: each hospital keeps its optimizer state across rounds "
                    "instead of starting a fresh one every round")
p.add_argument("--mu", type=float, default=0.01, help="fedprox: weight of the proximal term")
p.add_argument("--server-lr", type=float, default=None,
               help="fedavgm (default 0.1) and fedadam/fedyogi/fedadagrad (default 0.01)")
p.add_argument("--beta1", type=float, default=0.9,
               help="server momentum: fedavgm, and first moment of fedadam/fedyogi/fedadagrad")
p.add_argument("--beta2", type=float, default=0.99, help="fedadam/fedyogi: second moment")
p.add_argument("--tau", type=float, default=1e-3,
               help="fedadam/fedyogi/fedadagrad: adaptivity, added to sqrt(v)")
p.add_argument("--eval-every", type=float, default=1.0, help="evaluate about this often, in epochs")
p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", 4)),
               help="data-loading processes (shared by all hospitals' loaders)")
p.add_argument("--max-images", type=int, default=None,
               help="cap every train and test set at this many images (smoke tests)")
p.add_argument("--data-path", default=None,
               help="folder holding ISIC_2019_Training_Input_preprocessed "
                    "(default: where download_isic.py recorded it)")
p.add_argument("--out", default="results")
args = p.parse_args()
FED = args.method in FEDERATED
if args.keep_opt and not FED:
    p.error("--keep-opt only applies to the federated methods")
OPT_LABEL = args.opt + ("-keep" if args.keep_opt else "")
if args.server_lr is None:
    args.server_lr = 0.1 if args.method == "fedavgm" else 0.01

# Method name as written to the CSVs, with the settings that tell runs apart.
LABEL = args.method
if args.method == "fedprox":
    LABEL += f"-mu{args.mu:g}"
elif args.method == "fedavgm":
    LABEL += f"-slr{args.server_lr:g}-b{args.beta1:g}"
elif args.method in SERVER_SIDE:
    LABEL += f"-slr{args.server_lr:g}"
    if args.tau != 1e-3:
        LABEL += f"-tau{args.tau:g}"
    if args.beta1 != 0.9:
        LABEL += f"-b{args.beta1:g}"
    if args.beta2 != 0.99 and args.method != "fedadagrad":
        LABEL += f"-bb{args.beta2:g}"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
TAG = LABEL + (f"_T{args.T}" if FED else "")
print(f"{TAG} {OPT_LABEL} seed {args.seed} on {DEVICE}"
      + (f" ({torch.cuda.get_device_name()})" if DEVICE.type == "cuda" else ""), flush=True)

random.seed(args.seed)  # FLamby picks its CoarseDropout hole count with `random`
torch.manual_seed(args.seed)
np.random.seed(args.seed)


# ---------------------------------------------------------------- data
def dataset(center, train):
    ds = FedIsic2019(center=center, train=train, pooled=False, data_path=args.data_path)
    if args.max_images and len(ds) > args.max_images:
        ds = Subset(ds, range(args.max_images))
    return ds


TRAIN = [dataset(i, True) for i in range(NUM_CLIENTS)]
TEST = [dataset(i, False) for i in range(NUM_CLIENTS)]
SIZES = [len(d) for d in TRAIN]
print("train images per hospital:", SIZES, " test:", [len(d) for d in TEST], flush=True)

# FedAvg keeps all six hospitals' loaders open at once, so the workers are
# split between them; pooled and local only ever have one open.
n_loaders = NUM_CLIENTS if FED else 1
WORKERS = max(1, args.workers // n_loaders)


def train_loader(ds, seed):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False,
                      num_workers=WORKERS, persistent_workers=True, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed))


TEST_LOADERS = [DataLoader(d, batch_size=128, num_workers=args.workers, pin_memory=True)
                for d in TEST]


def batches(loader):
    """Endless minibatches, reshuffled at every pass."""
    while True:
        yield from loader


# ---------------------------------------------------------------- model
def make_model():
    torch.manual_seed(args.seed)  # same initial head for every method at a given seed
    return Baseline(pretrained=True).to(DEVICE)


def make_opt(model):
    if args.opt == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr)
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)


LOSS = BaselineLoss()


def train_steps(model, it, opt, steps, on_grad=None):
    """`on_grad`, if given, runs between backward and the optimizer step and
    may change the gradients (FedProx's pull, SCAFFOLD's correction)."""
    model.train()
    for _ in range(steps):
        xb, yb = next(it)
        xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
        opt.zero_grad()
        LOSS(model(xb), yb).backward()
        if on_grad:
            on_grad()
        opt.step()


def prox_pull(local, anchor):
    """FedProx: the gradient of mu/2 * ||w - anchor||^2 is mu * (w - anchor)."""
    params = list(local.parameters())

    @torch.no_grad()
    def on_grad():
        for p_, a in zip(params, anchor):
            if p_.grad is not None:
                p_.grad.add_(p_ - a, alpha=args.mu)
    return on_grad


def scaffold_correction(local, c, c_i):
    """SCAFFOLD: adds c - c_i to each gradient, and sums the raw gradients so
    the caller can set the hospital's new c_i to their mean."""
    params = list(local.parameters())
    shift = [a - b for a, b in zip(c, c_i)]
    grad_sum = [torch.zeros_like(p_) for p_ in params]

    @torch.no_grad()
    def on_grad():
        for p_, s, g in zip(params, shift, grad_sum):
            if p_.grad is not None:
                g.add_(p_.grad)
                p_.grad.add_(s)
    return on_grad, grad_sum


class Server:
    """Turns the size-weighted average of the hospitals' models into the next
    global model: the average itself (fedavg, fedprox, scaffold), or one step
    of a server optimizer along delta = average - global."""

    def __init__(self, model):
        self.params = [k for k, _ in model.named_parameters()]
        self.m, self.v = {}, {}

    @torch.no_grad()
    def step(self, model, avg):
        if args.method not in SERVER_SIDE:
            return avg
        x = model.state_dict()
        new = dict(avg)                       # buffers (BatchNorm stats) stay averaged
        b1, b2, tau, lr = args.beta1, args.beta2, args.tau, args.server_lr
        for k in self.params:
            w = x[k].float()
            d = avg[k] - w
            if k not in self.m:
                self.m[k] = torch.zeros_like(d)
                self.v[k] = torch.full_like(d, tau ** 2)
            m, v = self.m[k], self.v[k]
            if args.method == "fedavgm":
                m.mul_(b1).add_(d)
                new[k] = w + lr * m
                continue
            m.mul_(b1).add_(d, alpha=1 - b1)
            d2 = d * d
            if args.method == "fedadam":
                v.mul_(b2).add_(d2, alpha=1 - b2)
            elif args.method == "fedyogi":
                v.sub_((1 - b2) * d2 * torch.sign(v - d2))
            else:  # fedadagrad
                v.add_(d2)
            new[k] = w + lr * m / (v.sqrt() + tau)
        return new


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        ps.append(torch.softmax(model(xb.to(DEVICE)), 1).cpu())
        ys.append(yb)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def scores(y, p):
    """Balanced accuracy is FLamby's metric for ISIC. AUC is one-vs-rest,
    averaged over the classes that have both positives and negatives here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bal = balanced_accuracy_score(y, p.argmax(1))
    aucs = [roc_auc_score(y == c, p[:, c]) for c in range(p.shape[1])
            if 0 < (y == c).sum() < len(y)]
    return {"accuracy": float((p.argmax(1) == y).mean()), "balanced_accuracy": float(bal),
            "auc": float(np.mean(aucs)) if aucs else float("nan"), "n": len(y)}


@contextmanager
def locked(path):
    """Append to `path` holding an exclusive lock, so jobs running at once
    don't splice their lines together. Falls back to an unlocked append on a
    filesystem without locks; summarize.py drops any spliced rows."""
    with open(path, "a", newline="") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError:
            pass
        f.seek(0, os.SEEK_END)
        yield f
        f.flush()
    # closing the file releases the lock


FIELDS = ["method", "T", "seed", "round", "steps", "epochs", "client",
          "accuracy", "balanced_accuracy", "auc", "n", "lr", "opt", "seconds"]
RESULTS = OUT / "isic.csv"
T0 = time.time()


def log(model, round_, steps, epochs, hospitals=range(NUM_CLIENTS), final=False):
    preds = {i: predict(model, TEST_LOADERS[i]) for i in hospitals}
    rows = [{"client": str(i), **scores(*preds[i])} for i in hospitals]
    if len(preds) > 1:
        y = np.concatenate([preds[i][0] for i in preds])
        pr = np.concatenate([preds[i][1] for i in preds])
        rows.append({"client": "all", **scores(y, pr)})
    with locked(RESULTS) as f:
        w = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            w.writeheader()
        for r in rows:
            w.writerow({"method": LABEL, "T": args.T if FED else "",
                        "seed": args.seed, "round": round_, "steps": steps,
                        "epochs": round(epochs, 3), "lr": args.lr, "opt": OPT_LABEL,
                        "seconds": round(time.time() - T0), **r})
    last = rows[-1]
    print(f"  epoch {epochs:6.2f}  round {round_:4d}  {last['client']:>4}: "
          f"bal acc {last['balanced_accuracy']:.3f}  auc {last['auc']:.3f}  "
          f"({time.time() - T0:.0f}s)", flush=True)
    if final:
        with locked(OUT / "isic_predictions.csv") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["method", "seed", "client", "image", "label",
                            *[f"p{c}" for c in range(8)]])
            for i, (y, pr) in preds.items():
                for k, (yk, pk) in enumerate(zip(y, pr)):
                    w.writerow([TAG, args.seed, i, k, int(yk), *[f"{v:.5f}" for v in pk]])


# ---------------------------------------------------------------- methods
STEPS_PER_EPOCH = -(-sum(SIZES) // BATCH_SIZE)
TOTAL = max(1, round(args.epochs * STEPS_PER_EPOCH))
EVAL_EVERY = max(1, round(args.eval_every * STEPS_PER_EPOCH))
print(f"{STEPS_PER_EPOCH} steps per pooled epoch, {TOTAL} steps in total", flush=True)

if args.method == "pooled":
    model = make_model()
    opt = make_opt(model)
    it = batches(train_loader(ConcatDataset(TRAIN), args.seed))
    log(model, 0, 0, 0)
    done = 0
    while done < TOTAL:
        n = min(EVAL_EVERY, TOTAL - done)
        train_steps(model, it, opt, n)
        done += n
        log(model, 0, done, done / STEPS_PER_EPOCH, final=done >= TOTAL)

elif FED:
    model = make_model()
    server = Server(model)
    if args.keep_opt:
        # One model and one optimizer per hospital. load_state_dict copies the
        # global weights into the same parameter tensors, so each optimizer's
        # state stays attached to them from round to round.
        locals_ = [make_model() for _ in range(NUM_CLIENTS)]
        opts = [make_opt(m) for m in locals_]
    else:
        local = make_model()
    its = [batches(train_loader(d, args.seed * 1000 + i)) for i, d in enumerate(TRAIN)]
    rounds = -(-TOTAL // args.T)
    weights = [n / sum(SIZES) for n in SIZES]
    if args.method == "scaffold":
        def zeros():
            return [torch.zeros_like(p_) for p_ in model.parameters()]
        c, c_hosp = zeros(), [zeros() for _ in range(NUM_CLIENTS)]
    print(f"{LABEL}: {rounds} rounds of {args.T} local steps", flush=True)
    log(model, 0, 0, 0)
    next_eval = EVAL_EVERY
    for r in range(1, rounds + 1):
        avg = None
        anchor = [p_.detach().clone() for p_ in model.parameters()]
        for i, (it, wgt) in enumerate(zip(its, weights)):
            if args.keep_opt:
                local, opt = locals_[i], opts[i]
            else:
                opt = None
            local.load_state_dict(model.state_dict())
            on_grad = None
            if args.method == "fedprox":
                on_grad = prox_pull(local, anchor)
            elif args.method == "scaffold":
                on_grad, grad_sum = scaffold_correction(local, c, c_hosp[i])
            train_steps(local, it, opt or make_opt(local), args.T, on_grad)
            if args.method == "scaffold":
                c_hosp[i] = [g / args.T for g in grad_sum]
            sd = local.state_dict()
            if avg is None:
                avg = {k: v.float() * wgt for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    avg[k] += v.float() * wgt
        # BatchNorm's running stats are averaged like the weights; its integer
        # batch counter is cast back to its own type.
        if args.method == "scaffold":
            # every hospital takes part every round, so c is just the weighted mean of the c_i
            c = [sum(wgt * ci[j] for ci, wgt in zip(c_hosp, weights)) for j in range(len(c))]
        new = server.step(model, avg)
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in new.items()})
        steps = r * args.T
        if steps >= next_eval or r == rounds:
            log(model, r, steps, steps / STEPS_PER_EPOCH, final=r == rounds)
            next_eval = (steps // EVAL_EVERY + 1) * EVAL_EVERY

else:  # local: each hospital alone, --epochs passes over its own data
    for i, d in enumerate(TRAIN):
        model = make_model()
        opt = make_opt(model)
        it = batches(train_loader(d, args.seed * 1000 + i))
        own_epoch = -(-len(d) // BATCH_SIZE)
        total = max(1, round(args.epochs * own_epoch))
        print(f"hospital {i}: {total} steps", flush=True)
        done = 0
        while done < total:
            n = min(max(1, round(args.eval_every * own_epoch)), total - done)
            train_steps(model, it, opt, n)
            done += n
            log(model, 0, done, done / own_epoch, hospitals=[i], final=done >= total)
        it.close()  # shuts down this hospital's loader workers before the next one starts

print(f"done in {(time.time() - T0) / 60:.1f} min", flush=True)
