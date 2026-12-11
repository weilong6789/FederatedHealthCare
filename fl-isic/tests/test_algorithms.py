"""CPU checks of the federated strategies in isic.py, against a stand-in for
FLamby (tests/fake_flamby). No GPU or ISIC data needed:

    cd fl-isic && python -m pytest tests -q

Every method must run end to end, and the settings that make a strategy
identical to FedAvg must give FedAvg's predictions exactly.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).parent
ISIC = HERE.parent / "isic.py"
# 2 epochs = 2 * ceil(184 / 8) = 46 steps
BASE = ["--epochs", "2", "--eval-every", "1", "--workers", "1"]


def run(tmp_path, name, *extra):
    out = tmp_path / name
    env = {**os.environ, "PYTHONPATH": str(HERE / "fake_flamby"), "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, str(ISIC), *BASE, "--out", str(out), *extra],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = pd.read_csv(out / "isic.csv")
    pred = pd.read_csv(out / "isic_predictions.csv")
    return rows, pred


def probs(pred):
    return pred.sort_values(["client", "image"])[[f"p{c}" for c in range(8)]].to_numpy()


@pytest.mark.parametrize("method,extra,label", [
    ("fedavg", [], "fedavg"),
    ("fedprox", ["--mu", "0.1"], "fedprox-mu0.1"),
    ("scaffold", [], "scaffold"),
    ("fedavgm", [], "fedavgm-slr0.1-b0.9"),
    ("fedadam", [], "fedadam-slr0.01"),
    ("fedyogi", ["--tau", "0.01"], "fedyogi-slr0.01-tau0.01"),
    ("fedadagrad", ["--server-lr", "0.03"], "fedadagrad-slr0.03"),
])
@pytest.mark.parametrize("keep", [False, True])
def test_runs(tmp_path, method, extra, label, keep):
    rows, pred = run(tmp_path, method, "--method", method, "--T", "5", *extra,
                     *(["--keep-opt"] if keep else []))
    assert set(rows.method) == {label}
    assert set(pred.method) == {f"{label}_T5"}
    final = rows[(rows.client == "all") & (rows.steps == rows.steps.max())]
    assert len(final) == 1 and final.balanced_accuracy.notna().all()
    assert rows["round"].max() == 10          # ceil(46 / 5)
    assert (pred[[f"p{c}" for c in range(8)]].sum(axis=1) - 1).abs().max() < 1e-3


@pytest.mark.parametrize("opt", ["adam", "sgd"])
def test_reductions_to_fedavg(tmp_path, opt):
    o = ["--opt", opt, "--T", "5"]
    ref = probs(run(tmp_path, "fedavg", "--method", "fedavg", *o)[1])
    # FedProx with no pull
    same = probs(run(tmp_path, "prox0", "--method", "fedprox", "--mu", "0", *o)[1])
    assert abs(same - ref).max() < 1e-4
    # server momentum 0 and server lr 1: the server just takes the average
    same = probs(run(tmp_path, "avgm", "--method", "fedavgm", "--server-lr", "1",
                     "--beta1", "0", *o)[1])
    assert abs(same - ref).max() < 1e-4


def test_strategies_change_something(tmp_path):
    """Guards against a strategy that silently does nothing. A larger client lr
    so the tiny model moves enough for the differences to show."""
    o = ["--T", "5", "--lr", "0.01"]
    ref = probs(run(tmp_path, "fedavg", "--method", "fedavg", *o)[1])
    for name, extra in [("prox", ["--method", "fedprox", "--mu", "10"]),
                        ("scaffold", ["--method", "scaffold"]),
                        ("adam", ["--method", "fedadam"])]:
        other = probs(run(tmp_path, name, *extra, *o)[1])
        assert abs(other - ref).max() > 1e-3, name


def test_scaffold_round_one_is_fedavg(tmp_path):
    """c and c_i start at zero, so a single-round SCAFFOLD run is FedAvg."""
    ref = probs(run(tmp_path, "fedavg", "--method", "fedavg", "--T", "46")[1])
    same = probs(run(tmp_path, "scaffold", "--method", "scaffold", "--T", "46")[1])
    assert abs(same - ref).max() < 1e-4


def test_keep_opt_rejected_for_pooled(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(HERE / "fake_flamby")}
    r = subprocess.run([sys.executable, str(ISIC), "--method", "pooled", "--keep-opt"],
                       env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "--keep-opt" in r.stderr
