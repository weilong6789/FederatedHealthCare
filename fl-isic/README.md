# fl-isic — FedAvg and other federated strategies on Fed-ISIC2019

FLamby's Fed-ISIC2019: dermoscopy images of skin lesions, 8 diagnosis
classes, split by the hospital (or archive) each image came from.

| hospital | train | test |
|---|---|---|
| 0 | 9930 | 2483 |
| 1 | 3163 | 791 |
| 2 | 2691 | 672 |
| 3 | 1807 | 452 |
| 4 | 655 | 164 |
| 5 | 351 | 88 |

Unlike Fed-Heart-Disease, the hospitals' label mixes differ a lot, so this is
where FedAvg can actually fall behind pooled training. Model, loss and
augmentations are FLamby's: EfficientNet-b0 pretrained on ImageNet (about 4M
parameters), weighted focal loss, batch 64, random 200 px crops. Needs a GPU.

## Setup on ICE (once)

```bash
module load anaconda3 && conda activate ~/scratch/envs/flamby
pip install -e "$HOME/FLamby[isic2019]" "albumentations==1.3.1" "numpy<2"
```

`albumentations` must be 1.3.1: FLamby's augmentations use `Flip` and the old
`CoarseDropout` arguments, which 2.x removed, so `FedIsic2019(train=True)`
fails on a newer version.

Data (about 10 GB download). ISIC moved its files, so point FLamby's script at
the new bucket first:

```bash
cd ~/FLamby/flamby/datasets/fed_isic2019/dataset_creation_scripts
sed -i 's#isic-challenge-data.s3.amazonaws.com/2019/#isic-archive.s3.amazonaws.com/challenges/2019/#' download_isic.py
python download_isic.py --output-folder ~/scratch/isic2019
python resize_images.py
```

## Run

Smoke test first, on a GPU node (a couple of minutes):

```bash
salloc -N1 --cpus-per-task=8 --gres=gpu:1 -t 0:30:00
module load anaconda3 && conda activate ~/scratch/envs/flamby
cd ~/FederatedHealthCare/fl-isic
python isic.py --method fedavg --T 5 --epochs 1 --max-images 256 --out results_smoke
```

Real runs as batch jobs, one per method and seed:

```bash
mkdir -p logs
for s in 0 1 2; do
  sbatch isic.sbatch --method pooled --seed $s
  sbatch isic.sbatch --method fedavg --T 100 --seed $s
  sbatch isic.sbatch --method local --seed $s
done
squeue -u $USER
tail -f logs/isic-<jobid>.out
```

Every run appends to `results/isic.csv`, so jobs running at once can share
it. Arguments (see `python isic.py -h`):

| argument | default | what it is |
|---|---|---|
| `--method` | | `pooled`, `local`, `fedavg`, `fedprox`, `scaffold`, `fedavgm`, `fedadam`, `fedyogi` or `fedadagrad` |
| `--epochs` | 20 | training budget in pooled-equivalent epochs (FLamby's pooled default) |
| `--T` | 100 | FedAvg local steps per round |
| `--opt`, `--lr` | adam, 5e-4 | same for every method (FLamby's pooled setting) |
| `--keep-opt` | off | federated: each hospital keeps its optimizer state across rounds |
| `--mu` | 0.01 | FedProx: weight of the pull toward the global model |
| `--server-lr` | 0.1 / 0.01 | FedAvgM / FedAdam, FedYogi, FedAdagrad |
| `--beta1`, `--beta2`, `--tau` | 0.9, 0.99, 1e-3 | server optimizer momentum, second moment, adaptivity |
| `--eval-every` | 1 | evaluate about this often, in epochs |
| `--max-images` | | cap every train/test set, for quick tests |

### Longer runs

Write a different budget to its own folder so it doesn't mix with the 20-epoch
rows in `results/`. For 40 epochs (FedAvg takes about 3 hours, inside the
8-hour job limit):

```bash
for s in 0 1 2; do
  sbatch isic.sbatch --method pooled --epochs 40 --seed $s --out results40
  sbatch isic.sbatch --method fedavg --T 100 --epochs 40 --seed $s --out results40
done
python summarize.py results40
```

The trend table then fits over epochs 20-40, the second half of training.

### Sweep of T (local steps per round)

`sweep_T.sh` submits FedAvg at 20 epochs for T = 1, 5, 20, 97, 291, 970 and
5820, seeds 0-2, into `results/`, next to the pooled and T = 100 rows already
there. Every T divides the 5820-step budget, so every run takes exactly the
steps pooled does:

| T | 1 | 5 | 20 | 97 | 291 | 970 | 5820 |
|---|---|---|---|---|---|---|---|
| rounds | 5820 | 1164 | 291 | 60 | 20 | 6 | 1 |

T = 1 averages after every step; T = 5820 trains each hospital alone for the
whole budget and averages once. Each hospital still gets a fresh Adam every
round, as in the T = 100 runs. Time a short T = 1 run first: its 5820 rounds
of copying and averaging weights come on top of the training, and every job
must finish inside the 8-hour limit.

```bash
python isic.py --method fedavg --T 1 --epochs 0.5 --out results_smoke   # on a GPU node
bash sweep_T.sh                          # 21 jobs
TS="1 5" SEEDS="0" bash sweep_T.sh       # or a subset
python summarize.py
```

With more than one T, `summarize.py` adds a table of final scores by T to
`summary.md` and plots them against pooled in `results/isic_T_sweep.png`.
`python plot_T_sweep.py` (seconds) makes the sweep figures from runs that
finished: `results/T_final.png` (score vs T), `T_curves.png` (one panel per T),
`T_hospitals.png` (each hospital vs pooled and local) and `T_classes.png`
(recall per class).
Jobs lock the CSVs while appending, so runs finishing at once don't splice
lines together. Expect `summarize.py` to take a few minutes per T: the
bootstrap rescoring is the slow part.

### Keeping Adam's state across rounds

By default every hospital starts a fresh Adam each round, and at K = 1 that
means FedAvg only ever takes Adam's first step, which is close to
`lr × sign(gradient)`. `--keep-opt` gives each hospital one optimizer for the
whole run, so its Adam moments carry over from round to round (they still never
leave the hospital). Rows are logged with `opt = adam-keep`; write them to
their own folder so they don't mix with the fresh-Adam rows in `results/`.

Quick check, one K = 1 run (about an hour on an H100):

```bash
mkdir -p logs && sbatch keepopt_check.sbatch
```

The log ends with the final balanced accuracy on all test images. Near 0.7 or
above supports the explanation; near 0.49 rules it out.

If it holds, run K = 1, 5 and 20 with 3 seeds into the same folder. The quick
check is already seed 0 at K = 1, so K = 1 only needs seeds 1 and 2. Append
the pooled rows from `results/` so `summarize.py` has its reference:

```bash
for f in isic.csv isic_predictions.csv; do awk -F, '$1=="pooled"' results/$f >> results_keepopt/$f; done
TS="1" SEEDS="1 2" bash sweep_T.sh --keep-opt --out results_keepopt
TS="5 20" bash sweep_T.sh --keep-opt --out results_keepopt
python summarize.py results_keepopt
```

Or all of it in one command, without waiting on the quick check: 9 jobs plus a
summary job that runs once they all end, so `results_keepopt/summary.md` is
ready in the morning:

```bash
bash run_keepopt.sh
```

### Other federated strategies

`isic.py` also runs FedProx, SCAFFOLD, FedAvgM, FedAdam, FedYogi and
FedAdagrad. They use FedAvg's rounds unchanged (same budget, T, weighting and
`--keep-opt`) and change one side:

| method | changes | what it does |
|---|---|---|
| `fedprox` | hospitals | adds mu/2 · ‖w − w_global‖² to the loss, pulling each hospital back toward the round's global model |
| `scaffold` | hospitals | adds c − c_i to every gradient, so each hospital steps roughly along the global gradient instead of its own |
| `fedavgm` | server | momentum on the round's update: m = β1·m + Δ, w += server_lr · m |
| `fedadam`, `fedyogi`, `fedadagrad` | server | Adam / Yogi / Adagrad on Δ (Reddi et al. 2021) |

Δ is the size-weighted average of the hospitals' models minus the global
model. SCAFFOLD's c_i is the mean of hospital i's raw gradients over its last
round (the paper's option II under plain SGD, still defined under Adam), and c
is their size-weighted mean; both start at zero, so round 1 is FedAvg. The
server optimizers and SCAFFOLD only touch trainable weights; BatchNorm's
running statistics are averaged as in FedAvg. Settings go into the method name
in the CSVs (`fedprox-mu0.01`, `fedadam-slr0.01`, `fedavgm-slr0.1-b0.9`), so
`summarize.py` keeps different settings apart. It does not separate kept from
fresh Adam, so keep those in different folders.

They target client drift, which is what we think pulls the right side of the
T sweep down (hospitals 1 and 5 are 84–94% nevus, and hundreds of local steps
fit that mix). Expect FedProx and SCAFFOLD to matter most at large T, and the
server optimizers to matter at small T, where there are many rounds for them to
act on. At T = 5820 (one round) only FedProx changes anything.

`sweep_algos.sh` submits every method at T = 20, 291 and 970 (291, 20 and 6
rounds), seeds 0–2, with kept Adam, into `results_algos/`, copies pooled's rows
in as the reference and runs `summarize.py` when the jobs end. 63 GPU jobs;
T = 20 took about 85 minutes per job with kept Adam on an H100, larger T less.

The server learning rate needs tuning before the full sweep. With FedAdam a
weight moves at most about server_lr per round, so at T = 970 (6 rounds) the
default 0.01 can leave the model close to its ImageNet start. A one-seed tune
at T = 97 and 970 first (30 jobs):

```bash
SEEDS=0 TS="97 970" ALGOS="fedprox" MUS="0.001 0.01 0.1" OUT=results_algos_tune bash sweep_algos.sh
SEEDS=0 TS="97 970" ALGOS="fedavgm fedadam fedyogi" SLRS="0.003 0.01 0.03 0.1" OUT=results_algos_tune bash sweep_algos.sh
```

then pass the best values to the full run, one method at a time if they differ:

```bash
ALGOS="fedavg scaffold" bash sweep_algos.sh
ALGOS=fedprox MUS=0.01 bash sweep_algos.sh
ALGOS="fedadam fedyogi" SLRS=0.03 bash sweep_algos.sh
```

`summary.md` gets a table of balanced accuracy with one row per method and one
column per T, and `isic_T_sweep.png` plots every method against T with its
score labelled at the end of its line. `results_*/` folders are ignored by git,
so add the finished folder with `git add -f results_algos`. Pooled's copied
rows are 20-epoch runs; for another `--epochs`, put matching pooled rows in a
fresh `OUT` first.

Every method is checked on a CPU in about 3 minutes against a stand-in for
FLamby (tiny model, random images; no GPU or data needed): it runs end to end
with and without `--keep-opt`, FedProx with mu = 0 and FedAvgM with server lr
1 and β1 = 0 reproduce FedAvg exactly, single-round SCAFFOLD equals FedAvg,
and FedProx, SCAFFOLD and FedAdam do change the result.

```bash
pip install pytest && python -m pytest tests -q
```

### Results: federated strategies (3 seeds, 20 epochs, kept Adam)

Tuned on seed 0 at T = 97 and 970 (`results_algos_tune/`): FedProx mu 0.01,
FedAvgM server lr 0.1, FedAdam 0.01, FedYogi 0.003. FedAdagrad was not tuned
and uses FedAdam's 0.01. Full runs in `results_algos/`.

Balanced accuracy on all 4650 test images, mean ± std over seeds (pooled
0.748 ± 0.006):

| method | T = 20 (291 rounds) | T = 291 (20 rounds) | T = 970 (6 rounds) |
|---|---|---|---|
| FedAvg | 0.711 ± 0.034 | 0.688 ± 0.013 | 0.654 ± 0.024 |
| FedProx | 0.703 ± 0.022 | 0.725 ± 0.018 | **0.713 ± 0.013** |
| SCAFFOLD | 0.700 ± 0.009 | **0.738 ± 0.004** | 0.675 ± 0.024 |
| FedAvgM | 0.720 ± 0.015 | 0.702 ± 0.024 | 0.643 ± 0.019 |
| FedAdam | 0.656 ± 0.029 | 0.671 ± 0.009 | 0.641 ± 0.010 |
| FedYogi | 0.723 ± 0.006 | 0.696 ± 0.018 | 0.628 ± 0.013 |
| FedAdagrad | **0.739 ± 0.003** | 0.688 ± 0.008 | 0.433 ± 0.028 |

Method minus FedAvg at the same T, paired bootstrap over test images (500
resamples within each hospital, averaged over seeds; `*` excludes 0). The
interval covers test-set sampling only, not seed-to-seed spread, which is
0.01–0.03 here, so read differences under about 0.03 as ties.

| method | T = 20 | T = 291 | T = 970 |
|---|---|---|---|
| FedProx | −0.008 [−0.019, +0.006] | +0.037 [+0.026, +0.049]* | +0.059 [+0.047, +0.072]* |
| SCAFFOLD | −0.010 [−0.023, +0.002] | +0.050 [+0.038, +0.063]* | +0.021 [+0.007, +0.035]* |
| FedAvgM | +0.009 [−0.006, +0.023] | +0.014 [+0.001, +0.026]* | −0.011 [−0.024, +0.005] |
| FedAdam | −0.055 [−0.070, −0.040]* | −0.017 [−0.028, −0.005]* | −0.013 [−0.026, −0.001]* |
| FedYogi | +0.012 [−0.000, +0.024] | +0.008 [−0.005, +0.020] | −0.027 [−0.040, −0.012]* |
| FedAdagrad | +0.029 [+0.015, +0.041]* | +0.000 [−0.013, +0.014] | −0.221 [−0.239, −0.203]* |

- With many rounds (T = 20) every method is within about 0.03 of FedAvg; there
  is little drift to correct.
- With few rounds, the two client-side fixes help. FedProx gains 0.06 over
  FedAvg at T = 970 and loses only 0.025 from T = 291 to 970, where FedAvg
  loses 0.034. SCAFFOLD at T = 291 (0.738) is the closest any federated run
  gets to pooled: −0.010 [−0.025, +0.006], a tie.
- The server optimizers don't help at large T. FedAdagrad's collapse at
  T = 970 is its untuned server lr: without bias correction its first steps
  are about 10 times smaller than FedAdam's, so 6 rounds barely move the model
  from its ImageNet start.
- Hospital 4 is still the problem. Its balanced accuracy at T = 291 is 0.41
  (FedAvg), 0.46 (FedProx) and 0.45 (SCAFFOLD) against pooled's 0.65.
  Hospital 3 recovers most of the way under SCAFFOLD (0.61 against FedAvg's
  0.47 and pooled's 0.64).

## Budget

One pooled epoch is 291 steps of batch 64, so the default 20 epochs is 5820
steps. FedAvg spends the same steps on the global model (5820 / T rounds), but
all six hospitals train each round, so it does six times the compute of
pooled. Local trains each hospital for 20 passes over its own data, about the
same compute as pooled.

## Output

`results/isic.csv`: one row per evaluation per hospital, plus `client = all`
(all 4650 test images together). Metrics: `balanced_accuracy` (FLamby's
metric for ISIC, the mean recall over the 8 classes), `accuracy`, and `auc`
(one-vs-rest, averaged over the classes present). Accuracy is mostly a
measure of the common classes; read balanced accuracy first.

`results/isic_predictions.csv`: the final model's 8 class probabilities for
every test image.

```bash
python summarize.py     # about 2 minutes, runs on a laptop too
```

builds `results/summary.md` (tables, label mix per hospital, paired bootstrap
interval for FedAvg − pooled) and `results/isic_curve_<metric>.png` (score on
all test images vs epochs). `results/` is tracked by git; smoke-test folders
(`results_*/`) and `logs/` are not.

## First results (3 seeds, 20 epochs, FedAvg T = 100)

On all 4650 test images, FedAvg's balanced accuracy is 0.684 against pooled's
0.748: −0.064, 95% CI [−0.081, −0.047]. Unlike Fed-Heart-Disease, FedAvg
falls clearly behind here, and the gap holds from epoch 3 to the end. Plain
accuracy hides it (FedAvg is +0.009): FedAvg leans toward class 1, the most
common class and 84–94% of the images at hospitals 1 and 5. Its class-1
recall is 0.94 against pooled's 0.84, while it drops 6–19 points on classes
0, 2, 3 and 7. So it does worst at hospitals 3 and 4, which have the fewest
class-1 images (34% and 40%), and best at hospital 5. Full tables in
`results/summary.md`.
