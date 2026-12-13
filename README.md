# FederatedHealthCare
Federated learning and differential privacy.
Using the Flamby datasets to evaluate the privacy costs of federated learning.
Finding ways to improve privacy.

## Progress log

Notation: K is FedAvg local steps per round, T is total communication rounds (T = budget / K). Before Nov 13 the code called K "T".

### Nov 9 (Mon)
- ISIC: table and plot of whether scores were still rising at epoch 20 (pooled and FedAvg K=100, straight-line fit over epochs 10-20). They were, so the run was repeated at 40 epochs.

### Nov 10 (Tue)
- `fl-isic/summarize.py` takes a results folder (40-epoch runs go in `results40/`), fits the trend over the second half of training, and skips rows spliced together by jobs writing at once.
- ISIC 40 epochs: pooled still rising at epoch 40 on all three metrics (3/3 seeds), balanced accuracy 0.767. FedAvg K=100 flat on balanced accuracy (0.686), slightly ahead on accuracy (0.800 vs 0.783).
- Heart disease: `local_steps.py` sweeps K from 1 step per round to a single round, with every run taking the same number of SGD steps. Default budget is 20 epochs (2440 steps), where pooled has peaked. Every K lands at 0.744-0.749 accuracy, same as pooled.
- ISIC: `sweep_K.sh` (then `sweep_T.sh`) submits FedAvg at 20 epochs for K = 1, 5, 20, 97, 291, 970, 5820, seeds 0-2. `isic.py` locks the CSVs while appending.
- ISIC K sweep, balanced accuracy on all test images (pooled 0.748): K=1 0.485, K=5 0.538, K=20 0.609, K=97 0.689, K=291 0.714, K=970 0.682, K=5820 (one round) 0.350. FedAvg is below pooled everywhere. K=291 is closest (-0.034). Accuracy at K=97 and K=100 is statistically tied with pooled.

### Nov 11 (Wed)
- ISIC K=20 seed 1 hit its time limit and was rerun. Added `plot_K_sweep.py` (score vs K, curves per K, per hospital, per class).
- Added a DP-SGD slot (`fltab/privacy.py`) behind `--dp` in `baselines.py`, `local_steps.py` and `lr_T_grid.py`. Plain SGD results are unchanged. `--dp` goes to a stub `DPSGDTrainer` for Opacus.

### Nov 12 (Thu)
- `fl-tabular`: removed the bytes-uploaded plot and column (redundant with accuracy vs round) and the stale SCAFFOLD guide.

### Nov 13 (Fri)
- Renamed the FedAvg local-steps parameter T to K in `fl-isic` and `fl-tabular` (flag, CSV column, run tags, scripts, result files). ISIC figures regenerated.

### Nov 16 (Mon)
- Added `RUN_GUIDE.md` (setup, running, outputs for both experiments).
- Heart disease: `budget_sweep.py` repeats the K sweep at budgets from 2440 steps (20 epochs) down to 2, with a paired bootstrap over test patients. Scores hold pooled-at-20-epochs down to about 600 steps (4.9 epochs) on accuracy and balanced accuracy, and 840 steps (6.9 epochs) on AUC. `budget_sweep.md` still labels runs "FedAvg T=" for local steps (old naming).

### Nov 27 (Fri)
- ISIC: `--keep-opt` lets each hospital keep its Adam state across rounds instead of starting a fresh Adam every round. Rerun K = 1, 5, 20 with 3 seeds (`results_keepopt/`). Balanced accuracy goes from 0.485 to 0.693 at K = 1, 0.538 to 0.704 at K = 5, and 0.609 to 0.702 at K = 20. The many-rounds drop was the optimizer reset, not FedAvg. Still 0.04–0.05 below pooled.

### Nov 28 (Sat)
- `IDEAS.md`: notes on whether heart disease needs a learned model, where healthcare FL is used, why the same patients are always wrong, FLamby's setup, and resetting Adam each round.
- Heart disease: `diamond_forrester.py` scores the Diamond-Forrester table (age, sex, chest pain type, no training). Below chance on the test patients (accuracy 0.421, AUC 0.386), because asymptomatic patients are 76% sick in this referral cohort and the table ranks them lowest. The same 3 inputs with learned weights reach 0.783 / 0.839. FLamby's per-hospital scaling costs the 13-feature logistic regression about 0.07 accuracy and 0.08 AUC against one global scaling.

### Nov 29 (Sun)
- `diamond_forrester.py` adds a bootstrap of the age+sex+cp model against pooled (a tie: accuracy +0.037 [−0.014, +0.088]) and a feature table, each feature alone and the full model without it. ST depression, chest pain type, exercise angina and max heart rate carry the signal; age and sex are weak alone; cholesterol, blood pressure, resting ECG and fasting sugar add nothing.

### Dec 4 (Fri)
- ISIC: `isic.py` adds FedProx, SCAFFOLD, FedAvgM, FedAdam, FedYogi and FedAdagrad on top of FedAvg's rounds, all compatible with `--keep-opt`. The local-steps flag is still `--T` in `isic.py`. `sweep_algos.sh` submits methods × K × seeds with a summary job; `summarize.py` groups runs by method and K. `fl-isic/tests/` checks every method on a CPU against a stand-in for FLamby, including that FedProx with mu = 0, FedAvgM with server lr 1 and momentum 0, and single-round SCAFFOLD all reproduce FedAvg.

### Dec 8–9 (Tue–Wed)
- ISIC tuning, seed 0, K = 97 and 970, kept Adam (`results_algos_tune/`). Picked FedProx mu 0.01, FedAvgM server lr 0.1, FedAdam 0.01, FedYogi 0.003. Server lr 0.03 and above wrecks FedAdam and FedYogi at K = 970. 7 jobs failed for cluster reasons (a disk read error, and 6 jobs that never launched) and were rerun.

### Dec 11–12 (Fri–Sat)
- ISIC full run: 7 methods × K = 20, 291, 970 × 3 seeds, kept Adam (`results_algos/`, table in `fl-isic/README.md`). Balanced accuracy, pooled 0.748:
  - Many rounds (K = 20): every method within about 0.03 of FedAvg (0.711), except FedAdam, which is 0.055 below.
  - Few rounds: FedProx beats FedAvg by 0.059 at K = 970 (0.713 vs 0.654). SCAFFOLD at K = 291 reaches 0.738, statistically tied with pooled (−0.010 [−0.025, +0.006]) and 0.050 above FedAvg.
  - Server-side optimizers don't help at large K. FedAdagrad collapses at K = 970 (0.433) because its server lr was never tuned.
  - Hospital 4 is still about 0.2 below pooled under every method. Hospital 3 recovers most of the way under SCAFFOLD (0.61 vs FedAvg 0.47, pooled 0.64).
- Client drift explains the large-K drop: correcting the hospitals' local training recovers most of the gap, and changing the server update doesn't.

### Open
- Whether pooled keeps improving past 40 epochs on ISIC.
- Whether the ISIC K sweep needs a 40-epoch version.
- SCAFFOLD and FedProx at K = 97, between the tested values.
- FedAdagrad with a tuned server lr; its K = 970 result reflects the step size, not the method.
- What would close hospital 4's gap, which no strategy here touches.
