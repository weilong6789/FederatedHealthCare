## Final test scores (mean ± std over seeds 0, 1, 2)

`local` is each hospital's own model scored on its own test set; it has no `all` row. `all` is the 4650 test images together.

Balanced accuracy:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.753 ± 0.009 | 0.811 ± nan | 0.116 ± nan | 0.802 ± nan | 0.799 ± nan | 0.812 ± nan | 0.757 ± nan | 0.545 ± nan | 0.143 ± nan | 0.631 ± nan | 0.116 ± nan |
| 1 | 791 | 0.689 ± 0.031 | 0.645 ± nan | 0.044 ± nan | 0.652 ± nan | 0.665 ± nan | 0.747 ± nan | 0.725 ± nan | 0.679 ± nan | 0.022 ± nan | 0.717 ± nan | 0.044 ± nan |
| 2 | 672 | 0.700 ± 0.100 | 0.758 ± nan | 0.167 ± nan | 0.799 ± nan | 0.779 ± nan | 0.786 ± nan | 0.759 ± nan | 0.731 ± nan | 0.168 ± nan | 0.755 ± nan | 0.167 ± nan |
| 3 | 452 | 0.642 ± 0.029 | 0.591 ± nan | 0.112 ± nan | 0.579 ± nan | 0.546 ± nan | 0.591 ± nan | 0.501 ± nan | 0.548 ± nan | 0.144 ± nan | 0.565 ± nan | 0.112 ± nan |
| 4 | 164 | 0.653 ± 0.033 | 0.437 ± nan | 0.007 ± nan | 0.424 ± nan | 0.467 ± nan | 0.505 ± nan | 0.463 ± nan | 0.432 ± nan | 0.000 ± nan | 0.439 ± nan | 0.007 ± nan |
| 5 | 88 | 0.680 ± 0.052 | 0.734 ± nan | 0.000 ± nan | 0.765 ± nan | 0.748 ± nan | 0.867 ± nan | 0.623 ± nan | 0.753 ± nan | 0.056 ± nan | 0.728 ± nan | 0.000 ± nan |
| all | 4650 | 0.748 ± 0.006 | 0.744 ± nan | 0.121 ± nan | 0.743 ± nan | 0.733 ± nan | 0.754 ± nan | 0.701 ± nan | 0.561 ± nan | 0.135 ± nan | 0.620 ± nan | 0.121 ± nan |

Accuracy:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.744 ± 0.023 | 0.807 ± nan | 0.070 ± nan | 0.811 ± nan | 0.745 ± nan | 0.803 ± nan | 0.688 ± nan | 0.538 ± nan | 0.081 ± nan | 0.590 ± nan | 0.070 ± nan |
| 1 | 791 | 0.954 ± 0.016 | 0.958 ± nan | 0.003 ± nan | 0.957 ± nan | 0.822 ± nan | 0.938 ± nan | 0.766 ± nan | 0.776 ± nan | 0.001 ± nan | 0.855 ± nan | 0.003 ± nan |
| 2 | 672 | 0.765 ± 0.037 | 0.763 ± nan | 0.016 ± nan | 0.781 ± nan | 0.725 ± nan | 0.772 ± nan | 0.695 ± nan | 0.661 ± nan | 0.013 ± nan | 0.692 ± nan | 0.016 ± nan |
| 3 | 452 | 0.634 ± 0.008 | 0.622 ± nan | 0.040 ± nan | 0.635 ± nan | 0.602 ± nan | 0.646 ± nan | 0.562 ± nan | 0.549 ± nan | 0.064 ± nan | 0.573 ± nan | 0.040 ± nan |
| 4 | 164 | 0.671 ± 0.018 | 0.488 ± nan | 0.006 ± nan | 0.470 ± nan | 0.506 ± nan | 0.549 ± nan | 0.506 ± nan | 0.476 ± nan | 0.000 ± nan | 0.488 ± nan | 0.006 ± nan |
| 5 | 88 | 0.837 ± 0.017 | 0.750 ± nan | 0.000 ± nan | 0.773 ± nan | 0.716 ± nan | 0.716 ± nan | 0.705 ± nan | 0.568 ± nan | 0.023 ± nan | 0.648 ± nan | 0.000 ± nan |
| all | 4650 | 0.771 ± 0.020 | 0.796 ± nan | 0.044 ± nan | 0.802 ± nan | 0.732 ± nan | 0.795 ± nan | 0.684 ± nan | 0.596 ± nan | 0.052 ± nan | 0.646 ± nan | 0.044 ± nan |

AUC:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.957 ± 0.003 | 0.973 ± nan | 0.507 ± nan | 0.974 ± nan | 0.966 ± nan | 0.974 ± nan | 0.954 ± nan | 0.893 ± nan | 0.553 ± nan | 0.920 ± nan | 0.507 ± nan |
| 1 | 791 | 0.965 ± 0.015 | 0.933 ± nan | 0.474 ± nan | 0.936 ± nan | 0.908 ± nan | 0.927 ± nan | 0.905 ± nan | 0.921 ± nan | 0.550 ± nan | 0.918 ± nan | 0.474 ± nan |
| 2 | 672 | 0.958 ± 0.011 | 0.965 ± nan | 0.513 ± nan | 0.959 ± nan | 0.952 ± nan | 0.962 ± nan | 0.943 ± nan | 0.914 ± nan | 0.605 ± nan | 0.932 ± nan | 0.513 ± nan |
| 3 | 452 | 0.920 ± 0.006 | 0.907 ± nan | 0.469 ± nan | 0.913 ± nan | 0.883 ± nan | 0.912 ± nan | 0.867 ± nan | 0.874 ± nan | 0.536 ± nan | 0.892 ± nan | 0.469 ± nan |
| 4 | 164 | 0.851 ± 0.002 | 0.787 ± nan | 0.512 ± nan | 0.751 ± nan | 0.766 ± nan | 0.766 ± nan | 0.774 ± nan | 0.727 ± nan | 0.534 ± nan | 0.757 ± nan | 0.512 ± nan |
| 5 | 88 | 0.907 ± 0.014 | 0.920 ± nan | 0.375 ± nan | 0.906 ± nan | 0.885 ± nan | 0.925 ± nan | 0.834 ± nan | 0.882 ± nan | 0.571 ± nan | 0.866 ± nan | 0.375 ± nan |
| all | 4650 | 0.962 ± 0.003 | 0.958 ± nan | 0.491 ± nan | 0.957 ± nan | 0.945 ± nan | 0.959 ± nan | 0.934 ± nan | 0.894 ± nan | 0.539 ± nan | 0.917 ± nan | 0.491 ± nan |

## Test-set label mix per hospital (share of each class)

The hospitals see very different mixes of the 8 classes, which is what pulls FedAvg away from pooled here.

| hospital | class 0 | class 1 | class 2 | class 3 | class 4 | class 5 | class 6 | class 7 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.23 | 0.34 | 0.23 | 0.05 | 0.09 | 0.01 | 0.01 | 0.04 |
| 1 | 0.01 | 0.94 | 0.00 | 0.00 | 0.04 | 0.01 | 0.01 | 0.00 |
| 2 | 0.22 | 0.54 | 0.06 | 0.00 | 0.14 | 0.02 | 0.03 | 0.00 |
| 3 | 0.15 | 0.34 | 0.16 | 0.05 | 0.19 | 0.02 | 0.00 | 0.09 |
| 4 | 0.30 | 0.40 | 0.00 | 0.00 | 0.30 | 0.00 | 0.00 | 0.00 |
| 5 | 0.10 | 0.84 | 0.00 | 0.00 | 0.05 | 0.00 | 0.01 | 0.00 |

## Federated minus pooled on all test images (paired bootstrap)

Test images resampled with replacement within each hospital, 1000 times; both methods scored on the same resamples, averaged over seeds. `*` marks an interval that excludes 0.

| run | metric | run − pooled [95% CI] |
|---|---|---|
| fedprox-mu0.001 T=97 | balanced accuracy | -0.004 [-0.023, +0.016] |
| fedprox-mu0.001 T=97 | accuracy | +0.025 [+0.014, +0.035]* |
| fedprox-mu0.001 T=97 | AUC | -0.004 [-0.007, +0.000] |
| fedprox-mu0.001 T=970 | balanced accuracy | +nan [+nan, +nan] |
| fedprox-mu0.001 T=970 | accuracy | +nan [+nan, +nan] |
| fedprox-mu0.001 T=970 | AUC | +nan [+nan, +nan] |
| fedprox-mu0.01 T=97 | balanced accuracy | -0.005 [-0.026, +0.014] |
| fedprox-mu0.01 T=97 | accuracy | +0.030 [+0.020, +0.040]* |
| fedprox-mu0.01 T=97 | AUC | -0.004 [-0.009, -0.000]* |
| fedprox-mu0.01 T=970 | balanced accuracy | -0.015 [-0.035, +0.005] |
| fedprox-mu0.01 T=970 | accuracy | -0.039 [-0.052, -0.027]* |
| fedprox-mu0.01 T=970 | AUC | -0.016 [-0.021, -0.012]* |
| fedprox-mu0.1 T=97 | balanced accuracy | +0.006 [-0.013, +0.027] |
| fedprox-mu0.1 T=97 | accuracy | +0.024 [+0.014, +0.034]* |
| fedprox-mu0.1 T=97 | AUC | -0.003 [-0.006, +0.000] |
| fedprox-mu0.1 T=970 | balanced accuracy | -0.047 [-0.069, -0.028]* |
| fedprox-mu0.1 T=970 | accuracy | -0.087 [-0.100, -0.075]* |
| fedprox-mu0.1 T=970 | AUC | -0.028 [-0.033, -0.023]* |
| fedavgm-slr0.003-b0.9 T=97 | balanced accuracy | -0.187 [-0.213, -0.163]* |
| fedavgm-slr0.003-b0.9 T=97 | accuracy | -0.175 [-0.189, -0.163]* |
| fedavgm-slr0.003-b0.9 T=97 | AUC | -0.067 [-0.073, -0.062]* |
| fedavgm-slr0.003-b0.9 T=970 | balanced accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.003-b0.9 T=970 | accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.003-b0.9 T=970 | AUC | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=97 | balanced accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=97 | accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=97 | AUC | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=970 | balanced accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=970 | accuracy | +nan [+nan, +nan] |
| fedavgm-slr0.01-b0.9 T=970 | AUC | +nan [+nan, +nan] |

## Still improving at epoch 20? (all test images)

Final score, and the gain per 10 epochs from a straight-line fit to each seed's scores over epochs 10-20 (mean over seeds; `n/3 up` counts seeds with a positive slope; `-` when a run has fewer than 3 evaluations in that window, e.g. FedAvg with very few rounds).

| run | metric | final | gain per 10 epochs | seeds rising |
|---|---|---|---|---|
| pooled | balanced accuracy | 0.748 ± 0.006 | +0.025 | 2/3 up |
| pooled | accuracy | 0.771 ± 0.020 | +0.040 | 3/3 up |
| pooled | AUC | 0.962 ± 0.003 | +0.009 | 3/3 up |
| fedprox-mu0.001 T=97 | balanced accuracy | 0.744 ± nan | +0.012 | 1/1 up |
| fedprox-mu0.001 T=97 | accuracy | 0.796 ± nan | +0.016 | 1/1 up |
| fedprox-mu0.001 T=97 | AUC | 0.958 ± nan | +0.005 | 1/1 up |
| fedprox-mu0.001 T=970 | balanced accuracy | 0.121 ± nan | - | - |
| fedprox-mu0.001 T=970 | accuracy | 0.044 ± nan | - | - |
| fedprox-mu0.001 T=970 | AUC | 0.491 ± nan | - | - |
| fedprox-mu0.01 T=97 | balanced accuracy | 0.743 ± nan | +0.026 | 1/1 up |
| fedprox-mu0.01 T=97 | accuracy | 0.802 ± nan | +0.032 | 1/1 up |
| fedprox-mu0.01 T=97 | AUC | 0.957 ± nan | +0.007 | 1/1 up |
| fedprox-mu0.01 T=970 | balanced accuracy | 0.733 ± nan | +0.020 | 1/1 up |
| fedprox-mu0.01 T=970 | accuracy | 0.732 ± nan | -0.005 | 0/1 up |
| fedprox-mu0.01 T=970 | AUC | 0.945 ± nan | -0.001 | 0/1 up |
| fedprox-mu0.1 T=97 | balanced accuracy | 0.754 ± nan | +0.020 | 1/1 up |
| fedprox-mu0.1 T=97 | accuracy | 0.795 ± nan | +0.021 | 1/1 up |
| fedprox-mu0.1 T=97 | AUC | 0.959 ± nan | +0.005 | 1/1 up |
| fedprox-mu0.1 T=970 | balanced accuracy | 0.701 ± nan | +0.003 | 1/1 up |
| fedprox-mu0.1 T=970 | accuracy | 0.684 ± nan | -0.012 | 0/1 up |
| fedprox-mu0.1 T=970 | AUC | 0.934 ± nan | +0.000 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=97 | balanced accuracy | 0.561 ± nan | +0.107 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=97 | accuracy | 0.596 ± nan | +0.172 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=97 | AUC | 0.894 ± nan | +0.058 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=970 | balanced accuracy | 0.135 ± nan | +0.021 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=970 | accuracy | 0.052 ± nan | +0.015 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=970 | AUC | 0.539 ± nan | +0.055 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | balanced accuracy | 0.620 ± nan | +0.142 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | accuracy | 0.646 ± nan | +0.053 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | AUC | 0.917 ± nan | +0.025 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=970 | balanced accuracy | 0.121 ± nan | - | - |
| fedavgm-slr0.01-b0.9 T=970 | accuracy | 0.044 ± nan | - | - |
| fedavgm-slr0.01-b0.9 T=970 | AUC | 0.491 ± nan | - | - |

## Federated runs by local steps per round (T), all test images

Final score, mean ± std over seeds. Rounds = steps / T, so T = 1 averages after every step and the largest T averages once at the end. T values that don't divide the budget run a few extra steps (see `steps`).

| run | rounds | steps | balanced accuracy | accuracy | AUC |
|---|---|---|---|---|---|
| pooled | - | 5820 | 0.748 ± 0.006 | 0.771 ± 0.020 | 0.962 ± 0.003 |
| fedprox-mu0.001 T=97 | 60 | 5820 | 0.744 ± nan | 0.796 ± nan | 0.958 ± nan |
| fedprox-mu0.001 T=970 | 0 | 0 | 0.121 ± nan | 0.044 ± nan | 0.491 ± nan |
| fedprox-mu0.01 T=97 | 60 | 5820 | 0.743 ± nan | 0.802 ± nan | 0.957 ± nan |
| fedprox-mu0.01 T=970 | 6 | 5820 | 0.733 ± nan | 0.732 ± nan | 0.945 ± nan |
| fedprox-mu0.1 T=97 | 60 | 5820 | 0.754 ± nan | 0.795 ± nan | 0.959 ± nan |
| fedprox-mu0.1 T=970 | 6 | 5820 | 0.701 ± nan | 0.684 ± nan | 0.934 ± nan |
| fedavgm-slr0.003-b0.9 T=97 | 60 | 5820 | 0.561 ± nan | 0.596 ± nan | 0.894 ± nan |
| fedavgm-slr0.003-b0.9 T=970 | 5 | 4850 | 0.135 ± nan | 0.052 ± nan | 0.539 ± nan |
| fedavgm-slr0.01-b0.9 T=97 | 42 | 4074 | 0.620 ± nan | 0.646 ± nan | 0.917 ± nan |
| fedavgm-slr0.01-b0.9 T=970 | 0 | 0 | 0.121 ± nan | 0.044 ± nan | 0.491 ± nan |

## Methods side by side: balanced accuracy, all test images

Final score, mean ± std over seeds; best federated run at each T in bold. Pooled: 0.748 ± 0.006.

| method | T=97 | T=970 |
|---|---|---|
| fedprox-mu0.001 | 0.744 ± nan | 0.121 ± nan |
| fedprox-mu0.01 | 0.743 ± nan | **0.733 ± nan** |
| fedprox-mu0.1 | **0.754 ± nan** | 0.701 ± nan |
| fedavgm-slr0.003-b0.9 | 0.561 ± nan | 0.135 ± nan |
| fedavgm-slr0.01-b0.9 | 0.620 ± nan | 0.121 ± nan |

## Run settings

| run | seeds | optimizer | lr | epochs | longest run (min) |
|---|---|---|---|---|---|
| pooled | 0, 1, 2 | adam | 0.0005 | 20.0 | 5 |
| fedprox-mu0.001 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 106 |
| fedprox-mu0.001 T=970 | 0 | adam-keep | 0.0005 | 0.0 | 1 |
| fedprox-mu0.01 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 99 |
| fedprox-mu0.01 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 133 |
| fedprox-mu0.1 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 104 |
| fedprox-mu0.1 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 95 |
| fedavgm-slr0.003-b0.9 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 83 |
| fedavgm-slr0.003-b0.9 T=970 | 0 | adam-keep | 0.0005 | 16.7 | 72 |
| fedavgm-slr0.01-b0.9 T=97 | 0 | adam-keep | 0.0005 | 14.0 | 59 |
| fedavgm-slr0.01-b0.9 T=970 | 0 | adam-keep | 0.0005 | 0.0 | 1 |
