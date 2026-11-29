# Ideas and open questions (Nov 28)

Notes from a discussion of where the project goes next. The Diamond-Forrester run from item 1 is in [`fl-tabular/results/diamond_forrester.md`](fl-tabular/results/diamond_forrester.md).

## 1. Does heart disease need a learned model?

Hand-built clinical scores already exist for this task. Diamond-Forrester (NEJM 1979) gives the probability of coronary disease from age decade, sex and chest pain type, and all three are features in Fed-Heart-Disease. Framingham and the ASCVD pooled cohort equations do the same for longer-term risk. A fixed rule has nothing to train, so it has nothing to federate.

Result of running the Diamond-Forrester table on the 254 test patients (`fl-tabular/diamond_forrester.py`):

| method | accuracy | balanced accuracy | AUC |
|---|---|---|---|
| Diamond-Forrester (fixed table) | 0.421 | 0.433 | 0.386 |
| age + sex + chest pain, logistic regression (unscaled) | 0.783 | 0.783 | 0.839 |
| pooled, 13 features (FLamby per-hospital scaling) | 0.746 | 0.746 | 0.815 |

- The fixed table does worse than chance (AUC 0.39) because it gets chest pain type backwards for this population. It treats asymptomatic patients as lowest risk, but here 76% of asymptomatic patients have disease, against 38% with typical angina. These are patients already referred for angiography: someone with no chest pain was usually sent for some other strong reason. A score built for patients walking into a clinic doesn't carry over to a referral cohort.
- The same three inputs with learned weights beat the 13-feature models. Most of that gap comes from FLamby's scaling, not the features: FLamby z-scores each hospital with its own statistics, which erases site differences in age and cholesterol that track each site's disease rate (Switzerland's cholesterol is 0 for every patient and 98% of its patients are sick). sklearn logistic regression on all 13 features gets 0.724 accuracy / 0.800 AUC with per-hospital scaling and 0.795 / 0.881 with one global scaling. Part of the global-scaling gain is the model recognising the hospital (for example, cholesterol = 0 means Switzerland), so it isn't a fair "clinical" improvement either.
- The 3-input model's lead over pooled is not significant (paired bootstrap: accuracy +0.037 [−0.014, +0.088], AUC +0.024 [−0.023, +0.071]), so read it as a tie. With FLamby's per-hospital scaling, the same 3 inputs drop to 0.740 accuracy / 0.748 AUC, below pooled, so the tie comes from scaling, not from the 3 features being better.
- Age, sex and chest pain type are not the 3 strongest features. Each feature on its own (test AUC, per-hospital scaling): ST depression on exercise 0.726, chest pain type 0.711, exercise-induced angina 0.694, max heart rate 0.682, then resting blood pressure 0.597, sex 0.547, age 0.544, and cholesterol, resting ECG and fasting sugar at 0.44–0.53. The top four all measure symptoms or the heart under stress and overlap, so removing any one from the full model costs at most about 0.03 AUC. Chest pain type plus age and sex covers most of what the four say together. Cholesterol and blood pressure predict disease developing over years, not whether an angiogram today shows a blockage, so they add nothing here. Full table in `diamond_forrester.md`.
- Conclusion: trying to get heart disease to show a communication effect is a dead end. The problem is convex, has 14 parameters, and the hospitals look alike after per-hospital scaling. It's still a useful fast testbed for the DP code, and DP may hurt a lot here: with 30–200 training patients per hospital, DP-SGD noise is large relative to the signal.

## 2. Where federated learning is used in healthcare

Mostly where the data is high-dimensional, large, or can't be moved:

- brain tumor segmentation on MRI (FeTS, about 70 sites)
- chest X-ray plus EHR (EXAM, 20 hospitals, predicting oxygen needs in COVID patients, Nature Medicine 2021)
- mammography and histopathology slides (FLamby's Camelyon16 and TCGA-BRCA)
- transcriptomics (Swarm Learning on leukemia gene expression, Nature 2021)
- drug discovery across companies (MELLODDY, 10 pharma companies, compound activity models)
- EHR prediction on large cohorts with hundreds of features (e.g. eICU), not 13

Tabular heart disease mainly serves to test the DP setup. DP never improves accuracy; it is a privacy guarantee paid for in accuracy, and the cost is usually larger on small datasets because the noise is fixed while the signal shrinks with n.

## 3. The patients every model gets wrong

Pooled and FedAvg miss the same 54 test patients at every K. They are mostly not borderline (0.21 from the cutoff on average). Likely reasons, in order:

- **The strongest predictors are gone.** FLamby drops raw columns 10–12 (`df.drop([10, 11, 12], axis=1)`): ST slope, number of vessels on fluoroscopy (ca) and thallium stress test (thal). ca and thal are among the most predictive variables in the Cleveland data.
- **The label is an angiogram threshold.** A patient counts as sick if any major vessel is more than 50% narrowed. The remaining features are symptoms, a stress ECG and vitals. Silent ischemia (blockage, no symptoms) and symptomatic patients with under 50% narrowing (small-vessel disease, spasm) honestly look like the other class.
- **Chest pain type drives a lot of it.** 33 of the 54 are asymptomatic, the category whose meaning is distorted by referral.
- Genetic disease is unlikely to be the main factor; familial hypercholesterolemia, for one, would show in cholesterol, which is a feature.

Diamond-Forrester gets 28 of the 54 right, but it is below chance overall, so that doesn't make it useful on them.

## 4. What FLamby did and why

From the FLamby repo (`owkin/FLamby`). The paper could not be read from this session, so the stated justifications are still unchecked.

- **Rounds:** `(n_train // n_clients // batch_size) * NUM_EPOCHS_POOLED // num_updates` with 100 local updates: 15 rounds on heart, 9 on ISIC. The global model takes one client's share of pooled's steps. The ISIC constant has a `# TODO find out true number` comment.
- **Baselines vs FL use different optimizers.** Pooled and local: Adam, lr 0.001, batch 4, 50 epochs (heart); Adam, lr 5e-4, batch 64, 20 epochs (ISIC). Every FL strategy: plain SGD. FedAvg lr 0.001 on heart and 0.01 on ISIC.
- **Strategy hyperparameters** are all powers of √10 (0.00316, 0.0316, 0.316, ...), which points to a log grid over client lr, server lr and FedProx mu. Which split it was tuned on needs the paper.
- **Heart preprocessing:** drop columns 10–12 and rows with any missing value, one-hot chest pain type and resting ECG (drop first), z-score per hospital with training statistics, label = any narrowing grade > 0, 66/34 split per hospital with `random_state=43`.
- **Client optimizer lifetime:** `_Model.__init__` builds the optimizer once and FedAvg reuses the same client objects every round, so client optimizer state persists across rounds. It makes no difference in their benchmark because plain SGD has no state.

## 5. Resetting Adam every round

Why it is usually reset: cross-device FL samples phones rarely and they keep no state, and the original FedAvg used plain SGD. There is also a real argument: after averaging, a client's moment estimates describe its own trajectory, not the averaged weights. For hospitals that take part in every round, keeping state is legitimate (FLamby's code does).

Keeping Adam state fixed the left side of the ISIC K sweep (many rounds). It won't fix the right side:

- K = 5820 is a single round with no reset, so persistent state gives an identical run. K = 970 has only 6 resets in 5820 steps.
- The right side drops because of client drift: each hospital spends hundreds to thousands of steps fitting its own label mix (hospitals 1 and 5 are 84–94% nevus), and averaging networks that far apart lands somewhere bad.
- Things aimed at drift: FedProx or SCAFFOLD on the clients, server momentum or FedAdam on the server (the principled way to get Adam into FL), or fewer local steps per round, which persistent Adam now makes cheap in accuracy (though not in communication).
- With persistent state the curve should fall from left to right, with the best K at the small end.

## Next steps from this

- Stop trying to get heart disease to show communication effects; use it to debug and measure DP.
- Rerun the ISIC right side (K = 970, 5820) with FedProx or server-side Adam to test the drift explanation.
- Add persistent-Adam ISIC results to the results summary once they are in the repo.
- Read the FLamby paper's benchmark section and appendix for how they justify 100 local steps and how they tuned.
