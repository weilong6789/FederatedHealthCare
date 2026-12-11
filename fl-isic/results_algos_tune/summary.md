## Final test scores (mean ± std over seeds 0, 1, 2)

`local` is each hospital's own model scored on its own test set; it has no `all` row. `all` is the 4650 test images together.

Balanced accuracy:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 | fedavgm-slr0.03-b0.9 T=97 | fedavgm-slr0.03-b0.9 T=970 | fedavgm-slr0.1-b0.9 T=97 | fedavgm-slr0.1-b0.9 T=970 | fedadam-slr0.003 T=97 | fedadam-slr0.003 T=970 | fedadam-slr0.01 T=97 | fedadam-slr0.01 T=970 | fedadam-slr0.03 T=97 | fedadam-slr0.03 T=970 | fedadam-slr0.1 T=97 | fedadam-slr0.1 T=970 | fedyogi-slr0.003 T=97 | fedyogi-slr0.003 T=970 | fedyogi-slr0.01 T=97 | fedyogi-slr0.01 T=970 | fedyogi-slr0.03 T=97 | fedyogi-slr0.03 T=970 | fedyogi-slr0.1 T=97 | fedyogi-slr0.1 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.753 ± 0.009 | 0.811 ± nan | 0.764 ± nan | 0.802 ± nan | 0.799 ± nan | 0.812 ± nan | 0.757 ± nan | 0.545 ± nan | 0.143 ± nan | 0.691 ± nan | 0.200 ± nan | 0.767 ± nan | 0.298 ± nan | 0.773 ± nan | 0.685 ± nan | 0.767 ± nan | 0.680 ± nan | 0.749 ± nan | 0.698 ± nan | 0.650 ± nan | 0.503 ± nan | 0.556 ± nan | 0.137 ± nan | 0.762 ± nan | 0.691 ± nan | 0.751 ± nan | 0.660 ± nan | 0.642 ± nan | 0.492 ± nan | 0.480 ± nan | 0.155 ± nan |
| 1 | 791 | 0.689 ± 0.031 | 0.645 ± nan | 0.637 ± nan | 0.652 ± nan | 0.665 ± nan | 0.747 ± nan | 0.725 ± nan | 0.679 ± nan | 0.022 ± nan | 0.754 ± nan | 0.133 ± nan | 0.729 ± nan | 0.200 ± nan | 0.696 ± nan | 0.743 ± nan | 0.701 ± nan | 0.699 ± nan | 0.659 ± nan | 0.627 ± nan | 0.603 ± nan | 0.576 ± nan | 0.746 ± nan | 0.233 ± nan | 0.737 ± nan | 0.735 ± nan | 0.821 ± nan | 0.702 ± nan | 0.732 ± nan | 0.589 ± nan | 0.759 ± nan | 0.298 ± nan |
| 2 | 672 | 0.700 ± 0.100 | 0.758 ± nan | 0.588 ± nan | 0.799 ± nan | 0.779 ± nan | 0.786 ± nan | 0.759 ± nan | 0.731 ± nan | 0.158 ± nan | 0.763 ± nan | 0.190 ± nan | 0.786 ± nan | 0.364 ± nan | 0.615 ± nan | 0.728 ± nan | 0.746 ± nan | 0.706 ± nan | 0.782 ± nan | 0.724 ± nan | 0.583 ± nan | 0.725 ± nan | 0.702 ± nan | 0.141 ± nan | 0.608 ± nan | 0.749 ± nan | 0.764 ± nan | 0.761 ± nan | 0.661 ± nan | 0.517 ± nan | 0.692 ± nan | 0.222 ± nan |
| 3 | 452 | 0.642 ± 0.029 | 0.591 ± nan | 0.493 ± nan | 0.579 ± nan | 0.546 ± nan | 0.591 ± nan | 0.501 ± nan | 0.548 ± nan | 0.138 ± nan | 0.612 ± nan | 0.130 ± nan | 0.553 ± nan | 0.206 ± nan | 0.521 ± nan | 0.514 ± nan | 0.495 ± nan | 0.555 ± nan | 0.572 ± nan | 0.507 ± nan | 0.347 ± nan | 0.419 ± nan | 0.500 ± nan | 0.164 ± nan | 0.511 ± nan | 0.594 ± nan | 0.476 ± nan | 0.533 ± nan | 0.515 ± nan | 0.399 ± nan | 0.399 ± nan | 0.141 ± nan |
| 4 | 164 | 0.653 ± 0.033 | 0.437 ± nan | 0.405 ± nan | 0.424 ± nan | 0.467 ± nan | 0.505 ± nan | 0.463 ± nan | 0.432 ± nan | 0.000 ± nan | 0.465 ± nan | 0.000 ± nan | 0.485 ± nan | 0.010 ± nan | 0.410 ± nan | 0.459 ± nan | 0.444 ± nan | 0.404 ± nan | 0.400 ± nan | 0.373 ± nan | 0.393 ± nan | 0.419 ± nan | 0.434 ± nan | 0.393 ± nan | 0.463 ± nan | 0.417 ± nan | 0.387 ± nan | 0.417 ± nan | 0.377 ± nan | 0.371 ± nan | 0.431 ± nan | 0.303 ± nan |
| 5 | 88 | 0.680 ± 0.052 | 0.734 ± nan | 0.706 ± nan | 0.765 ± nan | 0.748 ± nan | 0.867 ± nan | 0.623 ± nan | 0.753 ± nan | 0.000 ± nan | 0.714 ± nan | 0.250 ± nan | 0.706 ± nan | 0.250 ± nan | 0.744 ± nan | 0.644 ± nan | 0.755 ± nan | 0.729 ± nan | 0.734 ± nan | 0.614 ± nan | 0.683 ± nan | 0.646 ± nan | 0.737 ± nan | 0.389 ± nan | 0.700 ± nan | 0.705 ± nan | 0.814 ± nan | 0.583 ± nan | 0.355 ± nan | 0.727 ± nan | 0.575 ± nan | 0.473 ± nan |
| all | 4650 | 0.748 ± 0.006 | 0.744 ± nan | 0.687 ± nan | 0.743 ± nan | 0.733 ± nan | 0.754 ± nan | 0.701 ± nan | 0.561 ± nan | 0.131 ± nan | 0.671 ± nan | 0.187 ± nan | 0.710 ± nan | 0.304 ± nan | 0.709 ± nan | 0.638 ± nan | 0.698 ± nan | 0.645 ± nan | 0.706 ± nan | 0.650 ± nan | 0.600 ± nan | 0.512 ± nan | 0.560 ± nan | 0.144 ± nan | 0.698 ± nan | 0.664 ± nan | 0.686 ± nan | 0.634 ± nan | 0.607 ± nan | 0.481 ± nan | 0.483 ± nan | 0.176 ± nan |

Accuracy:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 | fedavgm-slr0.03-b0.9 T=97 | fedavgm-slr0.03-b0.9 T=970 | fedavgm-slr0.1-b0.9 T=97 | fedavgm-slr0.1-b0.9 T=970 | fedadam-slr0.003 T=97 | fedadam-slr0.003 T=970 | fedadam-slr0.01 T=97 | fedadam-slr0.01 T=970 | fedadam-slr0.03 T=97 | fedadam-slr0.03 T=970 | fedadam-slr0.1 T=97 | fedadam-slr0.1 T=970 | fedyogi-slr0.003 T=97 | fedyogi-slr0.003 T=970 | fedyogi-slr0.01 T=97 | fedyogi-slr0.01 T=970 | fedyogi-slr0.03 T=97 | fedyogi-slr0.03 T=970 | fedyogi-slr0.1 T=97 | fedyogi-slr0.1 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.744 ± 0.023 | 0.807 ± nan | 0.713 ± nan | 0.811 ± nan | 0.745 ± nan | 0.803 ± nan | 0.688 ± nan | 0.538 ± nan | 0.065 ± nan | 0.623 ± nan | 0.064 ± nan | 0.707 ± nan | 0.085 ± nan | 0.755 ± nan | 0.654 ± nan | 0.758 ± nan | 0.633 ± nan | 0.724 ± nan | 0.612 ± nan | 0.678 ± nan | 0.568 ± nan | 0.516 ± nan | 0.211 ± nan | 0.757 ± nan | 0.591 ± nan | 0.755 ± nan | 0.584 ± nan | 0.665 ± nan | 0.571 ± nan | 0.433 ± nan | 0.296 ± nan |
| 1 | 791 | 0.954 ± 0.016 | 0.958 ± nan | 0.813 ± nan | 0.957 ± nan | 0.822 ± nan | 0.938 ± nan | 0.766 ± nan | 0.776 ± nan | 0.001 ± nan | 0.901 ± nan | 0.008 ± nan | 0.951 ± nan | 0.011 ± nan | 0.936 ± nan | 0.851 ± nan | 0.953 ± nan | 0.802 ± nan | 0.919 ± nan | 0.608 ± nan | 0.922 ± nan | 0.826 ± nan | 0.731 ± nan | 0.513 ± nan | 0.923 ± nan | 0.777 ± nan | 0.853 ± nan | 0.757 ± nan | 0.893 ± nan | 0.660 ± nan | 0.627 ± nan | 0.886 ± nan |
| 2 | 672 | 0.765 ± 0.037 | 0.763 ± nan | 0.685 ± nan | 0.781 ± nan | 0.725 ± nan | 0.772 ± nan | 0.695 ± nan | 0.661 ± nan | 0.007 ± nan | 0.713 ± nan | 0.012 ± nan | 0.766 ± nan | 0.051 ± nan | 0.756 ± nan | 0.704 ± nan | 0.740 ± nan | 0.667 ± nan | 0.744 ± nan | 0.595 ± nan | 0.722 ± nan | 0.696 ± nan | 0.576 ± nan | 0.357 ± nan | 0.746 ± nan | 0.673 ± nan | 0.738 ± nan | 0.668 ± nan | 0.692 ± nan | 0.607 ± nan | 0.582 ± nan | 0.524 ± nan |
| 3 | 452 | 0.634 ± 0.008 | 0.622 ± nan | 0.551 ± nan | 0.635 ± nan | 0.602 ± nan | 0.646 ± nan | 0.562 ± nan | 0.549 ± nan | 0.053 ± nan | 0.606 ± nan | 0.051 ± nan | 0.617 ± nan | 0.100 ± nan | 0.586 ± nan | 0.577 ± nan | 0.584 ± nan | 0.555 ± nan | 0.622 ± nan | 0.493 ± nan | 0.502 ± nan | 0.478 ± nan | 0.504 ± nan | 0.279 ± nan | 0.597 ± nan | 0.588 ± nan | 0.562 ± nan | 0.540 ± nan | 0.560 ± nan | 0.496 ± nan | 0.498 ± nan | 0.336 ± nan |
| 4 | 164 | 0.671 ± 0.018 | 0.488 ± nan | 0.451 ± nan | 0.470 ± nan | 0.506 ± nan | 0.549 ± nan | 0.506 ± nan | 0.476 ± nan | 0.000 ± nan | 0.512 ± nan | 0.000 ± nan | 0.530 ± nan | 0.012 ± nan | 0.463 ± nan | 0.506 ± nan | 0.494 ± nan | 0.451 ± nan | 0.445 ± nan | 0.409 ± nan | 0.445 ± nan | 0.470 ± nan | 0.470 ± nan | 0.396 ± nan | 0.506 ± nan | 0.463 ± nan | 0.433 ± nan | 0.457 ± nan | 0.421 ± nan | 0.421 ± nan | 0.463 ± nan | 0.366 ± nan |
| 5 | 88 | 0.837 ± 0.017 | 0.750 ± nan | 0.739 ± nan | 0.773 ± nan | 0.716 ± nan | 0.716 ± nan | 0.705 ± nan | 0.568 ± nan | 0.000 ± nan | 0.682 ± nan | 0.011 ± nan | 0.818 ± nan | 0.011 ± nan | 0.784 ± nan | 0.693 ± nan | 0.784 ± nan | 0.568 ± nan | 0.750 ± nan | 0.591 ± nan | 0.614 ± nan | 0.534 ± nan | 0.398 ± nan | 0.466 ± nan | 0.716 ± nan | 0.568 ± nan | 0.739 ± nan | 0.568 ± nan | 0.420 ± nan | 0.443 ± nan | 0.216 ± nan | 0.761 ± nan |
| all | 4650 | 0.771 ± 0.020 | 0.796 ± nan | 0.702 ± nan | 0.802 ± nan | 0.732 ± nan | 0.795 ± nan | 0.684 ± nan | 0.596 ± nan | 0.041 ± nan | 0.679 ± nan | 0.042 ± nan | 0.744 ± nan | 0.065 ± nan | 0.760 ± nan | 0.683 ± nan | 0.763 ± nan | 0.651 ± nan | 0.741 ± nan | 0.590 ± nan | 0.699 ± nan | 0.618 ± nan | 0.556 ± nan | 0.302 ± nan | 0.758 ± nan | 0.629 ± nan | 0.739 ± nan | 0.617 ± nan | 0.684 ± nan | 0.576 ± nan | 0.491 ± nan | 0.445 ± nan |

AUC:

| hospital | test n | pooled | fedprox-mu0.001 T=97 | fedprox-mu0.001 T=970 | fedprox-mu0.01 T=97 | fedprox-mu0.01 T=970 | fedprox-mu0.1 T=97 | fedprox-mu0.1 T=970 | fedavgm-slr0.003-b0.9 T=97 | fedavgm-slr0.003-b0.9 T=970 | fedavgm-slr0.01-b0.9 T=97 | fedavgm-slr0.01-b0.9 T=970 | fedavgm-slr0.03-b0.9 T=97 | fedavgm-slr0.03-b0.9 T=970 | fedavgm-slr0.1-b0.9 T=97 | fedavgm-slr0.1-b0.9 T=970 | fedadam-slr0.003 T=97 | fedadam-slr0.003 T=970 | fedadam-slr0.01 T=97 | fedadam-slr0.01 T=970 | fedadam-slr0.03 T=97 | fedadam-slr0.03 T=970 | fedadam-slr0.1 T=97 | fedadam-slr0.1 T=970 | fedyogi-slr0.003 T=97 | fedyogi-slr0.003 T=970 | fedyogi-slr0.01 T=97 | fedyogi-slr0.01 T=970 | fedyogi-slr0.03 T=97 | fedyogi-slr0.03 T=970 | fedyogi-slr0.1 T=97 | fedyogi-slr0.1 T=970 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2483 | 0.957 ± 0.003 | 0.973 ± nan | 0.960 ± nan | 0.974 ± nan | 0.966 ± nan | 0.974 ± nan | 0.954 ± nan | 0.893 ± nan | 0.550 ± nan | 0.933 ± nan | 0.643 ± nan | 0.959 ± nan | 0.796 ± nan | 0.969 ± nan | 0.939 ± nan | 0.968 ± nan | 0.924 ± nan | 0.956 ± nan | 0.938 ± nan | 0.934 ± nan | 0.896 ± nan | 0.893 ± nan | 0.554 ± nan | 0.966 ± nan | 0.922 ± nan | 0.962 ± nan | 0.935 ± nan | 0.937 ± nan | 0.892 ± nan | 0.871 ± nan | 0.520 ± nan |
| 1 | 791 | 0.965 ± 0.015 | 0.933 ± nan | 0.915 ± nan | 0.936 ± nan | 0.908 ± nan | 0.927 ± nan | 0.905 ± nan | 0.921 ± nan | 0.516 ± nan | 0.930 ± nan | 0.637 ± nan | 0.932 ± nan | 0.742 ± nan | 0.910 ± nan | 0.919 ± nan | 0.903 ± nan | 0.922 ± nan | 0.916 ± nan | 0.877 ± nan | 0.949 ± nan | 0.872 ± nan | 0.928 ± nan | 0.576 ± nan | 0.896 ± nan | 0.924 ± nan | 0.924 ± nan | 0.876 ± nan | 0.892 ± nan | 0.837 ± nan | 0.932 ± nan | 0.571 ± nan |
| 2 | 672 | 0.958 ± 0.011 | 0.965 ± nan | 0.944 ± nan | 0.959 ± nan | 0.952 ± nan | 0.962 ± nan | 0.943 ± nan | 0.914 ± nan | 0.532 ± nan | 0.941 ± nan | 0.616 ± nan | 0.961 ± nan | 0.807 ± nan | 0.958 ± nan | 0.939 ± nan | 0.952 ± nan | 0.927 ± nan | 0.955 ± nan | 0.914 ± nan | 0.940 ± nan | 0.925 ± nan | 0.911 ± nan | 0.568 ± nan | 0.957 ± nan | 0.923 ± nan | 0.951 ± nan | 0.927 ± nan | 0.926 ± nan | 0.901 ± nan | 0.894 ± nan | 0.550 ± nan |
| 3 | 452 | 0.920 ± 0.006 | 0.907 ± nan | 0.889 ± nan | 0.913 ± nan | 0.883 ± nan | 0.912 ± nan | 0.867 ± nan | 0.874 ± nan | 0.535 ± nan | 0.901 ± nan | 0.579 ± nan | 0.904 ± nan | 0.727 ± nan | 0.895 ± nan | 0.891 ± nan | 0.899 ± nan | 0.886 ± nan | 0.907 ± nan | 0.846 ± nan | 0.838 ± nan | 0.825 ± nan | 0.872 ± nan | 0.543 ± nan | 0.893 ± nan | 0.881 ± nan | 0.903 ± nan | 0.867 ± nan | 0.884 ± nan | 0.799 ± nan | 0.850 ± nan | 0.507 ± nan |
| 4 | 164 | 0.851 ± 0.002 | 0.787 ± nan | 0.781 ± nan | 0.751 ± nan | 0.766 ± nan | 0.766 ± nan | 0.774 ± nan | 0.727 ± nan | 0.515 ± nan | 0.774 ± nan | 0.526 ± nan | 0.771 ± nan | 0.556 ± nan | 0.764 ± nan | 0.761 ± nan | 0.770 ± nan | 0.743 ± nan | 0.770 ± nan | 0.703 ± nan | 0.732 ± nan | 0.716 ± nan | 0.688 ± nan | 0.582 ± nan | 0.769 ± nan | 0.715 ± nan | 0.738 ± nan | 0.727 ± nan | 0.721 ± nan | 0.709 ± nan | 0.685 ± nan | 0.516 ± nan |
| 5 | 88 | 0.907 ± 0.014 | 0.920 ± nan | 0.877 ± nan | 0.906 ± nan | 0.885 ± nan | 0.925 ± nan | 0.834 ± nan | 0.882 ± nan | 0.409 ± nan | 0.862 ± nan | 0.649 ± nan | 0.870 ± nan | 0.744 ± nan | 0.898 ± nan | 0.836 ± nan | 0.921 ± nan | 0.815 ± nan | 0.887 ± nan | 0.802 ± nan | 0.871 ± nan | 0.785 ± nan | 0.841 ± nan | 0.757 ± nan | 0.906 ± nan | 0.803 ± nan | 0.917 ± nan | 0.765 ± nan | 0.857 ± nan | 0.803 ± nan | 0.731 ± nan | 0.616 ± nan |
| all | 4650 | 0.962 ± 0.003 | 0.958 ± nan | 0.942 ± nan | 0.957 ± nan | 0.945 ± nan | 0.959 ± nan | 0.934 ± nan | 0.894 ± nan | 0.523 ± nan | 0.929 ± nan | 0.617 ± nan | 0.949 ± nan | 0.780 ± nan | 0.954 ± nan | 0.929 ± nan | 0.952 ± nan | 0.916 ± nan | 0.944 ± nan | 0.914 ± nan | 0.925 ± nan | 0.888 ± nan | 0.890 ± nan | 0.546 ± nan | 0.949 ± nan | 0.911 ± nan | 0.945 ± nan | 0.921 ± nan | 0.923 ± nan | 0.869 ± nan | 0.868 ± nan | 0.533 ± nan |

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
| fedprox-mu0.001 T=970 | balanced accuracy | -0.061 [-0.080, -0.042]* |
| fedprox-mu0.001 T=970 | accuracy | -0.070 [-0.082, -0.057]* |
| fedprox-mu0.001 T=970 | AUC | -0.020 [-0.024, -0.016]* |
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
| fedavgm-slr0.003-b0.9 T=970 | balanced accuracy | -0.617 [-0.640, -0.594]* |
| fedavgm-slr0.003-b0.9 T=970 | accuracy | -0.730 [-0.740, -0.720]* |
| fedavgm-slr0.003-b0.9 T=970 | AUC | -0.439 [-0.458, -0.421]* |
| fedavgm-slr0.01-b0.9 T=97 | balanced accuracy | -0.077 [-0.097, -0.058]* |
| fedavgm-slr0.01-b0.9 T=97 | accuracy | -0.092 [-0.106, -0.080]* |
| fedavgm-slr0.01-b0.9 T=97 | AUC | -0.033 [-0.037, -0.029]* |
| fedavgm-slr0.01-b0.9 T=970 | balanced accuracy | -0.561 [-0.589, -0.535]* |
| fedavgm-slr0.01-b0.9 T=970 | accuracy | -0.729 [-0.740, -0.718]* |
| fedavgm-slr0.01-b0.9 T=970 | AUC | -0.344 [-0.360, -0.327]* |
| fedavgm-slr0.03-b0.9 T=97 | balanced accuracy | -0.038 [-0.058, -0.018]* |
| fedavgm-slr0.03-b0.9 T=97 | accuracy | -0.027 [-0.038, -0.017]* |
| fedavgm-slr0.03-b0.9 T=97 | AUC | -0.013 [-0.016, -0.010]* |
| fedavgm-slr0.03-b0.9 T=970 | balanced accuracy | -0.445 [-0.469, -0.422]* |
| fedavgm-slr0.03-b0.9 T=970 | accuracy | -0.706 [-0.717, -0.695]* |
| fedavgm-slr0.03-b0.9 T=970 | AUC | -0.181 [-0.193, -0.170]* |
| fedavgm-slr0.1-b0.9 T=97 | balanced accuracy | -0.040 [-0.057, -0.022]* |
| fedavgm-slr0.1-b0.9 T=97 | accuracy | -0.011 [-0.024, -0.001]* |
| fedavgm-slr0.1-b0.9 T=97 | AUC | -0.008 [-0.012, -0.005]* |
| fedavgm-slr0.1-b0.9 T=970 | balanced accuracy | -0.110 [-0.132, -0.087]* |
| fedavgm-slr0.1-b0.9 T=970 | accuracy | -0.088 [-0.100, -0.076]* |
| fedavgm-slr0.1-b0.9 T=970 | AUC | -0.033 [-0.037, -0.028]* |
| fedadam-slr0.003 T=97 | balanced accuracy | -0.050 [-0.070, -0.031]* |
| fedadam-slr0.003 T=97 | accuracy | -0.009 [-0.021, +0.003] |
| fedadam-slr0.003 T=97 | AUC | -0.010 [-0.014, -0.006]* |
| fedadam-slr0.003 T=970 | balanced accuracy | -0.103 [-0.125, -0.082]* |
| fedadam-slr0.003 T=970 | accuracy | -0.120 [-0.133, -0.107]* |
| fedadam-slr0.003 T=970 | AUC | -0.046 [-0.051, -0.042]* |
| fedadam-slr0.01 T=97 | balanced accuracy | -0.043 [-0.063, -0.023]* |
| fedadam-slr0.01 T=97 | accuracy | -0.030 [-0.043, -0.019]* |
| fedadam-slr0.01 T=97 | AUC | -0.017 [-0.021, -0.013]* |
| fedadam-slr0.01 T=970 | balanced accuracy | -0.098 [-0.117, -0.079]* |
| fedadam-slr0.01 T=970 | accuracy | -0.181 [-0.195, -0.169]* |
| fedadam-slr0.01 T=970 | AUC | -0.047 [-0.053, -0.043]* |
| fedadam-slr0.03 T=97 | balanced accuracy | -0.148 [-0.174, -0.122]* |
| fedadam-slr0.03 T=97 | accuracy | -0.072 [-0.085, -0.059]* |
| fedadam-slr0.03 T=97 | AUC | -0.037 [-0.042, -0.033]* |
| fedadam-slr0.03 T=970 | balanced accuracy | -0.236 [-0.264, -0.211]* |
| fedadam-slr0.03 T=970 | accuracy | -0.154 [-0.167, -0.139]* |
| fedadam-slr0.03 T=970 | AUC | -0.075 [-0.084, -0.068]* |
| fedadam-slr0.1 T=97 | balanced accuracy | -0.188 [-0.215, -0.163]* |
| fedadam-slr0.1 T=97 | accuracy | -0.215 [-0.230, -0.200]* |
| fedadam-slr0.1 T=97 | AUC | -0.072 [-0.077, -0.067]* |
| fedadam-slr0.1 T=970 | balanced accuracy | -0.604 [-0.625, -0.584]* |
| fedadam-slr0.1 T=970 | accuracy | -0.470 [-0.486, -0.455]* |
| fedadam-slr0.1 T=970 | AUC | -0.440 [-0.449, -0.429]* |
| fedyogi-slr0.003 T=97 | balanced accuracy | -0.050 [-0.072, -0.031]* |
| fedyogi-slr0.003 T=97 | accuracy | -0.013 [-0.026, -0.002]* |
| fedyogi-slr0.003 T=97 | AUC | -0.012 [-0.017, -0.008]* |
| fedyogi-slr0.003 T=970 | balanced accuracy | -0.084 [-0.105, -0.063]* |
| fedyogi-slr0.003 T=970 | accuracy | -0.142 [-0.156, -0.130]* |
| fedyogi-slr0.003 T=970 | AUC | -0.050 [-0.056, -0.046]* |
| fedyogi-slr0.01 T=97 | balanced accuracy | -0.063 [-0.085, -0.040]* |
| fedyogi-slr0.01 T=97 | accuracy | -0.032 [-0.045, -0.020]* |
| fedyogi-slr0.01 T=97 | AUC | -0.017 [-0.021, -0.012]* |
| fedyogi-slr0.01 T=970 | balanced accuracy | -0.115 [-0.136, -0.095]* |
| fedyogi-slr0.01 T=970 | accuracy | -0.155 [-0.169, -0.141]* |
| fedyogi-slr0.01 T=970 | AUC | -0.041 [-0.046, -0.037]* |
| fedyogi-slr0.03 T=97 | balanced accuracy | -0.142 [-0.170, -0.114]* |
| fedyogi-slr0.03 T=97 | accuracy | -0.087 [-0.100, -0.075]* |
| fedyogi-slr0.03 T=97 | AUC | -0.039 [-0.044, -0.034]* |
| fedyogi-slr0.03 T=970 | balanced accuracy | -0.267 [-0.297, -0.239]* |
| fedyogi-slr0.03 T=970 | accuracy | -0.195 [-0.210, -0.181]* |
| fedyogi-slr0.03 T=970 | AUC | -0.094 [-0.102, -0.085]* |
| fedyogi-slr0.1 T=97 | balanced accuracy | -0.265 [-0.293, -0.239]* |
| fedyogi-slr0.1 T=97 | accuracy | -0.280 [-0.294, -0.266]* |
| fedyogi-slr0.1 T=97 | AUC | -0.093 [-0.100, -0.087]* |
| fedyogi-slr0.1 T=970 | balanced accuracy | -0.572 [-0.595, -0.548]* |
| fedyogi-slr0.1 T=970 | accuracy | -0.326 [-0.341, -0.312]* |
| fedyogi-slr0.1 T=970 | AUC | -0.432 [-0.441, -0.423]* |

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
| fedprox-mu0.001 T=970 | balanced accuracy | 0.687 ± nan | -0.005 | 0/1 up |
| fedprox-mu0.001 T=970 | accuracy | 0.702 ± nan | -0.002 | 0/1 up |
| fedprox-mu0.001 T=970 | AUC | 0.942 ± nan | +0.002 | 1/1 up |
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
| fedavgm-slr0.003-b0.9 T=970 | balanced accuracy | 0.131 ± nan | +0.009 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=970 | accuracy | 0.041 ± nan | +0.001 | 1/1 up |
| fedavgm-slr0.003-b0.9 T=970 | AUC | 0.523 ± nan | +0.031 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | balanced accuracy | 0.671 ± nan | +0.097 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | accuracy | 0.679 ± nan | +0.054 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=97 | AUC | 0.929 ± nan | +0.022 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=970 | balanced accuracy | 0.187 ± nan | +0.056 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=970 | accuracy | 0.042 ± nan | +0.008 | 1/1 up |
| fedavgm-slr0.01-b0.9 T=970 | AUC | 0.617 ± nan | +0.107 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=97 | balanced accuracy | 0.710 ± nan | +0.035 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=97 | accuracy | 0.744 ± nan | +0.062 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=97 | AUC | 0.949 ± nan | +0.022 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=970 | balanced accuracy | 0.304 ± nan | +0.144 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=970 | accuracy | 0.065 ± nan | +0.023 | 1/1 up |
| fedavgm-slr0.03-b0.9 T=970 | AUC | 0.780 ± nan | +0.203 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=97 | balanced accuracy | 0.709 ± nan | +0.023 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=97 | accuracy | 0.760 ± nan | +0.027 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=97 | AUC | 0.954 ± nan | +0.009 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=970 | balanced accuracy | 0.638 ± nan | +0.274 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=970 | accuracy | 0.683 ± nan | +0.570 | 1/1 up |
| fedavgm-slr0.1-b0.9 T=970 | AUC | 0.929 ± nan | +0.123 | 1/1 up |
| fedadam-slr0.003 T=97 | balanced accuracy | 0.698 ± nan | -0.001 | 0/1 up |
| fedadam-slr0.003 T=97 | accuracy | 0.763 ± nan | +0.023 | 1/1 up |
| fedadam-slr0.003 T=97 | AUC | 0.952 ± nan | +0.008 | 1/1 up |
| fedadam-slr0.003 T=970 | balanced accuracy | 0.645 ± nan | +0.284 | 1/1 up |
| fedadam-slr0.003 T=970 | accuracy | 0.651 ± nan | +0.551 | 1/1 up |
| fedadam-slr0.003 T=970 | AUC | 0.916 ± nan | +0.112 | 1/1 up |
| fedadam-slr0.01 T=97 | balanced accuracy | 0.706 ± nan | -0.016 | 0/1 up |
| fedadam-slr0.01 T=97 | accuracy | 0.741 ± nan | +0.006 | 1/1 up |
| fedadam-slr0.01 T=97 | AUC | 0.944 ± nan | -0.000 | 0/1 up |
| fedadam-slr0.01 T=970 | balanced accuracy | 0.650 ± nan | +0.025 | 1/1 up |
| fedadam-slr0.01 T=970 | accuracy | 0.590 ± nan | -0.087 | 0/1 up |
| fedadam-slr0.01 T=970 | AUC | 0.914 ± nan | -0.012 | 0/1 up |
| fedadam-slr0.03 T=97 | balanced accuracy | 0.600 ± nan | +0.033 | 1/1 up |
| fedadam-slr0.03 T=97 | accuracy | 0.699 ± nan | +0.034 | 1/1 up |
| fedadam-slr0.03 T=97 | AUC | 0.925 ± nan | +0.005 | 1/1 up |
| fedadam-slr0.03 T=970 | balanced accuracy | 0.512 ± nan | +0.015 | 1/1 up |
| fedadam-slr0.03 T=970 | accuracy | 0.618 ± nan | +0.008 | 1/1 up |
| fedadam-slr0.03 T=970 | AUC | 0.888 ± nan | +0.004 | 1/1 up |
| fedadam-slr0.1 T=97 | balanced accuracy | 0.560 ± nan | +0.174 | 1/1 up |
| fedadam-slr0.1 T=97 | accuracy | 0.556 ± nan | +0.113 | 1/1 up |
| fedadam-slr0.1 T=97 | AUC | 0.890 ± nan | +0.090 | 1/1 up |
| fedadam-slr0.1 T=970 | balanced accuracy | 0.144 ± nan | +0.010 | 1/1 up |
| fedadam-slr0.1 T=970 | accuracy | 0.302 ± nan | -0.183 | 0/1 up |
| fedadam-slr0.1 T=970 | AUC | 0.546 ± nan | +0.040 | 1/1 up |
| fedyogi-slr0.003 T=97 | balanced accuracy | 0.698 ± nan | +0.010 | 1/1 up |
| fedyogi-slr0.003 T=97 | accuracy | 0.758 ± nan | +0.022 | 1/1 up |
| fedyogi-slr0.003 T=97 | AUC | 0.949 ± nan | +0.005 | 1/1 up |
| fedyogi-slr0.003 T=970 | balanced accuracy | 0.664 ± nan | +0.313 | 1/1 up |
| fedyogi-slr0.003 T=970 | accuracy | 0.629 ± nan | +0.570 | 1/1 up |
| fedyogi-slr0.003 T=970 | AUC | 0.911 ± nan | +0.114 | 1/1 up |
| fedyogi-slr0.01 T=97 | balanced accuracy | 0.686 ± nan | +0.011 | 1/1 up |
| fedyogi-slr0.01 T=97 | accuracy | 0.739 ± nan | +0.011 | 1/1 up |
| fedyogi-slr0.01 T=97 | AUC | 0.945 ± nan | +0.004 | 1/1 up |
| fedyogi-slr0.01 T=970 | balanced accuracy | 0.634 ± nan | -0.015 | 0/1 up |
| fedyogi-slr0.01 T=970 | accuracy | 0.617 ± nan | -0.087 | 0/1 up |
| fedyogi-slr0.01 T=970 | AUC | 0.921 ± nan | -0.013 | 0/1 up |
| fedyogi-slr0.03 T=97 | balanced accuracy | 0.607 ± nan | +0.044 | 1/1 up |
| fedyogi-slr0.03 T=97 | accuracy | 0.684 ± nan | +0.015 | 1/1 up |
| fedyogi-slr0.03 T=97 | AUC | 0.923 ± nan | +0.010 | 1/1 up |
| fedyogi-slr0.03 T=970 | balanced accuracy | 0.481 ± nan | +0.087 | 1/1 up |
| fedyogi-slr0.03 T=970 | accuracy | 0.576 ± nan | +0.004 | 1/1 up |
| fedyogi-slr0.03 T=970 | AUC | 0.869 ± nan | +0.016 | 1/1 up |
| fedyogi-slr0.1 T=97 | balanced accuracy | 0.483 ± nan | +0.096 | 1/1 up |
| fedyogi-slr0.1 T=97 | accuracy | 0.491 ± nan | +0.004 | 1/1 up |
| fedyogi-slr0.1 T=97 | AUC | 0.868 ± nan | +0.020 | 1/1 up |
| fedyogi-slr0.1 T=970 | balanced accuracy | 0.176 ± nan | +0.029 | 1/1 up |
| fedyogi-slr0.1 T=970 | accuracy | 0.445 ± nan | +0.252 | 1/1 up |
| fedyogi-slr0.1 T=970 | AUC | 0.533 ± nan | +0.017 | 1/1 up |

## Federated runs by local steps per round (T), all test images

Final score, mean ± std over seeds. Rounds = steps / T, so T = 1 averages after every step and the largest T averages once at the end. T values that don't divide the budget run a few extra steps (see `steps`).

| run | rounds | steps | balanced accuracy | accuracy | AUC |
|---|---|---|---|---|---|
| pooled | - | 5820 | 0.748 ± 0.006 | 0.771 ± 0.020 | 0.962 ± 0.003 |
| fedprox-mu0.001 T=97 | 60 | 5820 | 0.744 ± nan | 0.796 ± nan | 0.958 ± nan |
| fedprox-mu0.001 T=970 | 6 | 5820 | 0.687 ± nan | 0.702 ± nan | 0.942 ± nan |
| fedprox-mu0.01 T=97 | 60 | 5820 | 0.743 ± nan | 0.802 ± nan | 0.957 ± nan |
| fedprox-mu0.01 T=970 | 6 | 5820 | 0.733 ± nan | 0.732 ± nan | 0.945 ± nan |
| fedprox-mu0.1 T=97 | 60 | 5820 | 0.754 ± nan | 0.795 ± nan | 0.959 ± nan |
| fedprox-mu0.1 T=970 | 6 | 5820 | 0.701 ± nan | 0.684 ± nan | 0.934 ± nan |
| fedavgm-slr0.003-b0.9 T=97 | 60 | 5820 | 0.561 ± nan | 0.596 ± nan | 0.894 ± nan |
| fedavgm-slr0.003-b0.9 T=970 | 6 | 5820 | 0.131 ± nan | 0.041 ± nan | 0.523 ± nan |
| fedavgm-slr0.01-b0.9 T=97 | 60 | 5820 | 0.671 ± nan | 0.679 ± nan | 0.929 ± nan |
| fedavgm-slr0.01-b0.9 T=970 | 6 | 5820 | 0.187 ± nan | 0.042 ± nan | 0.617 ± nan |
| fedavgm-slr0.03-b0.9 T=97 | 60 | 5820 | 0.710 ± nan | 0.744 ± nan | 0.949 ± nan |
| fedavgm-slr0.03-b0.9 T=970 | 6 | 5820 | 0.304 ± nan | 0.065 ± nan | 0.780 ± nan |
| fedavgm-slr0.1-b0.9 T=97 | 60 | 5820 | 0.709 ± nan | 0.760 ± nan | 0.954 ± nan |
| fedavgm-slr0.1-b0.9 T=970 | 6 | 5820 | 0.638 ± nan | 0.683 ± nan | 0.929 ± nan |
| fedadam-slr0.003 T=97 | 60 | 5820 | 0.698 ± nan | 0.763 ± nan | 0.952 ± nan |
| fedadam-slr0.003 T=970 | 6 | 5820 | 0.645 ± nan | 0.651 ± nan | 0.916 ± nan |
| fedadam-slr0.01 T=97 | 60 | 5820 | 0.706 ± nan | 0.741 ± nan | 0.944 ± nan |
| fedadam-slr0.01 T=970 | 6 | 5820 | 0.650 ± nan | 0.590 ± nan | 0.914 ± nan |
| fedadam-slr0.03 T=97 | 60 | 5820 | 0.600 ± nan | 0.699 ± nan | 0.925 ± nan |
| fedadam-slr0.03 T=970 | 6 | 5820 | 0.512 ± nan | 0.618 ± nan | 0.888 ± nan |
| fedadam-slr0.1 T=97 | 60 | 5820 | 0.560 ± nan | 0.556 ± nan | 0.890 ± nan |
| fedadam-slr0.1 T=970 | 6 | 5820 | 0.144 ± nan | 0.302 ± nan | 0.546 ± nan |
| fedyogi-slr0.003 T=97 | 60 | 5820 | 0.698 ± nan | 0.758 ± nan | 0.949 ± nan |
| fedyogi-slr0.003 T=970 | 6 | 5820 | 0.664 ± nan | 0.629 ± nan | 0.911 ± nan |
| fedyogi-slr0.01 T=97 | 60 | 5820 | 0.686 ± nan | 0.739 ± nan | 0.945 ± nan |
| fedyogi-slr0.01 T=970 | 6 | 5820 | 0.634 ± nan | 0.617 ± nan | 0.921 ± nan |
| fedyogi-slr0.03 T=97 | 60 | 5820 | 0.607 ± nan | 0.684 ± nan | 0.923 ± nan |
| fedyogi-slr0.03 T=970 | 6 | 5820 | 0.481 ± nan | 0.576 ± nan | 0.869 ± nan |
| fedyogi-slr0.1 T=97 | 60 | 5820 | 0.483 ± nan | 0.491 ± nan | 0.868 ± nan |
| fedyogi-slr0.1 T=970 | 6 | 5820 | 0.176 ± nan | 0.445 ± nan | 0.533 ± nan |

## Methods side by side: balanced accuracy, all test images

Final score, mean ± std over seeds; best federated run at each T in bold. Pooled: 0.748 ± 0.006.

| method | T=97 | T=970 |
|---|---|---|
| fedprox-mu0.001 | 0.744 ± nan | 0.687 ± nan |
| fedprox-mu0.01 | 0.743 ± nan | **0.733 ± nan** |
| fedprox-mu0.1 | **0.754 ± nan** | 0.701 ± nan |
| fedavgm-slr0.003-b0.9 | 0.561 ± nan | 0.131 ± nan |
| fedavgm-slr0.01-b0.9 | 0.671 ± nan | 0.187 ± nan |
| fedavgm-slr0.03-b0.9 | 0.710 ± nan | 0.304 ± nan |
| fedavgm-slr0.1-b0.9 | 0.709 ± nan | 0.638 ± nan |
| fedadam-slr0.003 | 0.698 ± nan | 0.645 ± nan |
| fedadam-slr0.01 | 0.706 ± nan | 0.650 ± nan |
| fedadam-slr0.03 | 0.600 ± nan | 0.512 ± nan |
| fedadam-slr0.1 | 0.560 ± nan | 0.144 ± nan |
| fedyogi-slr0.003 | 0.698 ± nan | 0.664 ± nan |
| fedyogi-slr0.01 | 0.686 ± nan | 0.634 ± nan |
| fedyogi-slr0.03 | 0.607 ± nan | 0.481 ± nan |
| fedyogi-slr0.1 | 0.483 ± nan | 0.176 ± nan |

## Run settings

| run | seeds | optimizer | lr | epochs | longest run (min) |
|---|---|---|---|---|---|
| pooled | 0, 1, 2 | adam | 0.0005 | 20.0 | 5 |
| fedprox-mu0.001 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 106 |
| fedprox-mu0.001 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 99 |
| fedprox-mu0.01 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 99 |
| fedprox-mu0.01 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 133 |
| fedprox-mu0.1 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 104 |
| fedprox-mu0.1 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 95 |
| fedavgm-slr0.003-b0.9 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 83 |
| fedavgm-slr0.003-b0.9 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 86 |
| fedavgm-slr0.01-b0.9 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 83 |
| fedavgm-slr0.01-b0.9 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 94 |
| fedavgm-slr0.03-b0.9 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 82 |
| fedavgm-slr0.03-b0.9 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 92 |
| fedavgm-slr0.1-b0.9 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 82 |
| fedavgm-slr0.1-b0.9 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 97 |
| fedadam-slr0.003 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 86 |
| fedadam-slr0.003 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 95 |
| fedadam-slr0.01 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 85 |
| fedadam-slr0.01 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 97 |
| fedadam-slr0.03 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 86 |
| fedadam-slr0.03 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 94 |
| fedadam-slr0.1 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 221 |
| fedadam-slr0.1 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 91 |
| fedyogi-slr0.003 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 85 |
| fedyogi-slr0.003 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 90 |
| fedyogi-slr0.01 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 87 |
| fedyogi-slr0.01 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 85 |
| fedyogi-slr0.03 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 90 |
| fedyogi-slr0.03 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 92 |
| fedyogi-slr0.1 T=97 | 0 | adam-keep | 0.0005 | 20.0 | 84 |
| fedyogi-slr0.1 T=970 | 0 | adam-keep | 0.0005 | 20.0 | 92 |
