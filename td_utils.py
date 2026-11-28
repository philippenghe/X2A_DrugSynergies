"""Helper functions for the drug combination lab.

This module does the work that is necessary but not instructive: it loads the
data, it makes the train/test splits, it runs the training loop, and it draws
the figures. The lab notebook contains the parts that you must write.

All functions run on the CPU. The module does not use CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DEVICE = torch.device("cpu")

#: One palette for every figure of the lab, so that colours stay consistent.
PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860"]

#: Drug representations in the data files. See the lab notebook, bonus part.
DRUG_FEATURES = ["morgan", "onehot", "maccs", "map4", "rdkit", "chembert"]

#: Cell line representations in the data files.
CELL_FEATURES = ["expression", "onehot"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class SynergyData:
    """A set of synergy measurements, ready for the network.

    Each measurement is one triplet: drug A, drug B, and a cell line. Each
    triplet has a synergy score and a label.

    Attributes
    ----------
    ia, ib : index of the two drugs, one integer for each measurement
    ic : index of the cell line, one integer for each measurement
    y : the label, 1.0 for a synergistic pair and 0.0 for the other pairs
    score : the Loewe synergy score
    drug_feat : the drug representation, one row for each drug
    cell_feat : the cell line representation, one row for each cell line
    """
    table: pd.DataFrame
    drugs: np.ndarray
    cells: np.ndarray
    tissues: np.ndarray
    drug_feat: np.ndarray
    cell_feat: np.ndarray
    ia: np.ndarray
    ib: np.ndarray
    ic: np.ndarray
    y: np.ndarray
    score: np.ndarray
    drug_feature_name: str = "morgan"
    cell_feature_name: str = "expression"

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_drug_feat(self) -> int:
        return self.drug_feat.shape[1]

    @property
    def n_cell_feat(self) -> int:
        return self.cell_feat.shape[1]

    @property
    def tissue_of_row(self) -> np.ndarray:
        return self.tissues[self.ic]

    def summary(self) -> str:
        return (f"{len(self):,} measurements · {len(self.drugs)} drugs · "
                f"{len(self.cells)} cell lines · {len(set(self.tissues))} tissues · "
                f"{self.y.mean():.2%} synergistic").replace(",", " ")


def load_data(data_dir: str | Path = "data",
              drug_features: str = "morgan",
              cell_features: str = "expression") -> SynergyData:
    """Load the lab data.

    Parameters
    ----------
    data_dir : the folder that contains measurements.csv and the two .npz files
    drug_features : the drug representation, one of DRUG_FEATURES
    cell_features : the cell line representation, one of CELL_FEATURES

    See data/README.md for the file format and the data source.
    """
    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / "measurements.csv")
    d = np.load(data_dir / "drug_features.npz", allow_pickle=True)
    c = np.load(data_dir / "cell_features.npz", allow_pickle=True)

    if drug_features not in d:
        raise ValueError(f"unknown drug representation: {drug_features}. "
                         f"Use one of {[k for k in d if k != 'drug']}")
    if cell_features not in c:
        raise ValueError(f"unknown cell representation: {cell_features}. "
                         f"Use one of {[k for k in c if k not in ('cell_line', 'tissue')]}")

    drugs, cells = np.asarray(d["drug"]), np.asarray(c["cell_line"])
    di = {n: i for i, n in enumerate(drugs)}
    ci = {n: i for i, n in enumerate(cells)}

    return SynergyData(
        table=table,
        drugs=drugs,
        cells=cells,
        tissues=np.asarray(c["tissue"]),
        drug_feat=d[drug_features].astype(np.float32),
        cell_feat=c[cell_features].astype(np.float32),
        ia=table["drug_a"].map(di).to_numpy(),
        ib=table["drug_b"].map(di).to_numpy(),
        ic=table["cell_line"].map(ci).to_numpy(),
        y=table["is_synergy"].to_numpy().astype(np.float32),
        score=table["synergy_score"].to_numpy().astype(np.float32),
        drug_feature_name=drug_features,
        cell_feature_name=cell_features,
    )


# ---------------------------------------------------------------------------
# Train and test splits
# ---------------------------------------------------------------------------

def split_random(data: SynergyData, frac_test: float = 0.2, seed: int = 0):
    """Split the measurements at random.

    The test set contains drug pairs that the training set also contains, but
    in other cell lines. This is the easy case.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))
    cut = int(len(data) * (1 - frac_test))
    return idx[:cut], idx[cut:]


def _leave_groups_out(keys: np.ndarray, groups: np.ndarray,
                      n_folds: int, n_out: int, seed: int):
    """Make folds that keep `n_out` groups out of the training set.

    The function does not divide all the groups between the folds. Each fold
    removes a small number of groups, as in the article. The training set thus
    keeps almost all the measurements, and the scenarios stay comparable.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(groups)
    for f in range(n_folds):
        start = (f * n_out) % len(order)
        held = order[start:start + n_out]
        if len(held) == 0:
            break
        test = np.isin(keys, held)
        yield np.flatnonzero(~test), np.flatnonzero(test)


def folds_leave_pair_out(data: SynergyData, n_folds: int = 3, seed: int = 0):
    """New pairs: the test set contains 20% of the drug pairs."""
    pair = np.array([f"{a}|{b}" for a, b in zip(data.table.drug_a, data.table.drug_b)])
    uniq = np.unique(pair)
    rng = np.random.default_rng(seed)
    n_out = max(1, int(round(0.2 * len(uniq))))
    for _ in range(n_folds):
        held = rng.choice(uniq, size=n_out, replace=False)
        test = np.isin(pair, held)
        yield np.flatnonzero(~test), np.flatnonzero(test)


def folds_leave_drug_out(data: SynergyData, n_folds: int = 3, seed: int = 0,
                         n_out: int = 1):
    """New drugs: the training set does not contain the drug at all."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.arange(len(data.drugs)))
    for f in range(n_folds):
        held = order[f * n_out: (f + 1) * n_out]
        if len(held) == 0:
            break
        test = np.isin(data.ia, held) | np.isin(data.ib, held)
        yield np.flatnonzero(~test), np.flatnonzero(test)


def folds_leave_cell_out(data: SynergyData, n_folds: int = 3, seed: int = 0,
                         n_out: int = 1):
    """New cell lines: the training set has no measurement on the cell line."""
    return _leave_groups_out(data.ic, np.arange(len(data.cells)),
                             n_folds, n_out, seed)


def folds_leave_tissue_out(data: SynergyData, n_folds: int = 3, seed: int = 0,
                           n_out: int = 1):
    """New tissues: the training set has no cell line from that tissue."""
    return _leave_groups_out(data.tissue_of_row, np.unique(data.tissues),
                             n_folds, n_out, seed)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Make the run repeatable."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _long(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))


def batch_tensors(data: SynergyData, idx: np.ndarray):
    """Give the three input tensors and the labels for the measurements `idx`.

    Returns (drug_a, drug_b, cell, y). The three first are what the model
    expects. `y` is 1.0 for a synergistic pair and 0.0 for the others.
    """
    drug_feat = torch.from_numpy(data.drug_feat)
    cell_feat = torch.from_numpy(data.cell_feat)
    return (drug_feat[_long(data.ia[idx])],
            drug_feat[_long(data.ib[idx])],
            cell_feat[_long(data.ic[idx])],
            torch.from_numpy(data.y[idx]))


def make_loss(data: SynergyData, train_idx: np.ndarray, balance: bool = True):
    """Build the loss, with more weight on the rare positive examples.

    Only 3.5% of the pairs are synergistic. Without this weight, the easiest
    way to make the loss small is to answer "no" every time.
    """
    n_pos = max(int(data.y[train_idx].sum()), 1)
    n_neg = max(len(train_idx) - n_pos, 1)
    weight = torch.tensor([n_neg / n_pos] if balance else [1.0])
    return nn.BCEWithLogitsLoss(pos_weight=weight)


def train_model(model: nn.Module,
                data: SynergyData,
                train_idx: np.ndarray,
                val_idx: np.ndarray | None = None,
                epochs: int = 30,
                batch_size: int = 256,
                lr: float = 1e-3,
                patience: int = 6,
                balance: bool = True,
                track: bool = False,
                verbose: bool = False) -> nn.Module:
    """Train the model with gradient descent on the cross-entropy loss.

    Synergistic pairs are rare. The loss thus gives more weight to the
    positive examples (`balance=True`). Without this weight, the model learns
    to answer "no" for all the pairs.

    If you give `val_idx`, the function keeps the weights of the epoch with the
    best validation PR-AUC. This is early stopping.

    If `track` is true, the function records the loss and the PR-AUC after each
    epoch in `model.history`. Use `plot_training(model)` to draw them.
    """
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    loss_fn = make_loss(data, train_idx, balance=balance)

    drug_feat = torch.from_numpy(data.drug_feat)
    cell_feat = torch.from_numpy(data.cell_feat)
    y_all = torch.from_numpy(data.y)

    rng = np.random.default_rng(0)
    track_idx = rng.choice(train_idx, size=min(3000, len(train_idx)),
                           replace=False) if track else None
    history = {"epoch": [], "train_loss": [], "val_loss": [],
               "train_pr_auc": [], "val_pr_auc": []}

    def mean_loss(idx):
        """Loss on a set of measurements, with no gradient."""
        if idx is None or len(idx) == 0:
            return float("nan")
        model.eval()
        with torch.no_grad():
            total, n = 0.0, 0
            for start in range(0, len(idx), 4096):
                b = idx[start:start + 4096]
                logits = model(drug_feat[_long(data.ia[b])],
                               drug_feat[_long(data.ib[b])],
                               cell_feat[_long(data.ic[b])])
                total += float(loss_fn(logits.squeeze(-1),
                                       y_all[_long(b)]).item()) * len(b)
                n += len(b)
        model.train()
        return total / max(n, 1)

    best_score, best_state, waited = -np.inf, None, 0

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        total, n_batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            b = order[start:start + batch_size]
            opt.zero_grad()
            logits = model(drug_feat[_long(data.ia[b])],
                           drug_feat[_long(data.ib[b])],
                           cell_feat[_long(data.ic[b])])
            loss = loss_fn(logits.squeeze(-1), y_all[_long(b)])
            loss.backward()
            opt.step()
            total += float(loss.item())
            n_batches += 1

        val_score = (pr_auc(data.y[val_idx], predict(model, data, val_idx))
                     if val_idx is not None and len(val_idx) > 0 else np.nan)

        if track:
            history["epoch"].append(epoch + 1)
            history["train_loss"].append(total / max(n_batches, 1))
            history["val_loss"].append(mean_loss(val_idx))
            history["train_pr_auc"].append(
                pr_auc(data.y[track_idx], predict(model, data, track_idx)))
            history["val_pr_auc"].append(val_score)

        if verbose:
            print(f"  epoch {epoch + 1:3d} · loss = {total / max(n_batches, 1):.4f}"
                  f" · validation PR-AUC = {val_score:.3f}")

        if not np.isnan(val_score):
            if val_score > best_score + 1e-4:
                best_score, waited = val_score, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.history = history
    return model


@torch.no_grad()
def predict(model: nn.Module, data: SynergyData, idx: np.ndarray,
            batch_size: int = 4096) -> np.ndarray:
    """Give the predicted probability of synergy for the measurements `idx`."""
    model.eval()
    drug_feat = torch.from_numpy(data.drug_feat)
    cell_feat = torch.from_numpy(data.cell_feat)
    out = []
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        logits = model(drug_feat[_long(data.ia[b])],
                       drug_feat[_long(data.ib[b])],
                       cell_feat[_long(data.ic[b])])
        out.append(torch.sigmoid(logits.squeeze(-1)).numpy())
    return np.concatenate(out) if out else np.array([])


def pr_auc(y_true, y_pred) -> float:
    """Calculate the area under the precision-recall curve.

    The function sorts the examples by decreasing score. Then it adds the
    precision at each step of the recall. The result is the same as
    average_precision_score from scikit-learn. It is written here to keep the
    number of necessary packages small.
    """
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_pred, dtype=np.float64)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]

    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)

    # Examples with the same score are one single threshold. Keep the last one.
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[last], fp[last]

    precision = tp / (tp + fp)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ---------------------------------------------------------------------------
# Ensembles: mean prediction and uncertainty
# ---------------------------------------------------------------------------

def predict_pool(model_factory,
                 data: SynergyData,
                 train_idx: np.ndarray,
                 pool_idx: np.ndarray,
                 n_models: int = 3,
                 seed: int = 0,
                 **train_kw):
    """Train `n_models` models and give a summary of their predictions.

    Two models with the same architecture do not converge to the same weights
    if they start from different random values. Where the models agree, the
    prediction is reliable. Where they disagree, the model does not know.

    Returns the mean and the standard deviation of the predicted probability
    for each measurement in `pool_idx`.
    """
    preds = []
    for m in range(n_models):
        set_seed(seed * 100 + m)
        model = model_factory()
        train_model(model, data, train_idx, val_idx=None, **train_kw)
        preds.append(predict(model, data, pool_idx))
    preds = np.stack(preds)
    return preds.mean(axis=0), preds.std(axis=0)


# ---------------------------------------------------------------------------
# Active learning campaign
# ---------------------------------------------------------------------------

def run_campaign(data: SynergyData,
                 acquisition,
                 model_factory,
                 pool_idx: np.ndarray | None = None,
                 n_init: int = 100,
                 k: int = 100,
                 n_rounds: int = 5,
                 n_models: int = 3,
                 seed: int = 0,
                 predictor=predict_pool,
                 verbose: bool = True,
                 **train_kw) -> dict:
    """Simulate a screening campaign that the model controls.

    In each round, the function trains the models on the measurements that are
    known. Then `acquisition` sorts the measurements that are not yet known.
    The function then reveals the labels of `k` of them, and starts again.

    `acquisition(mean, std, k, rng)` must give the indices of the k
    measurements to do next. The indices refer to the array that it receives.

    Returns the number of measurements and the number of synergistic pairs
    found after each round.
    """
    rng = np.random.default_rng(seed)
    pool_idx = np.arange(len(data)) if pool_idx is None else np.asarray(pool_idx)

    measured = rng.choice(pool_idx, size=n_init, replace=False)
    remaining = np.setdiff1d(pool_idx, measured)

    history = {"n_measured": [len(measured)],
               "n_found": [int(data.y[measured].sum())],
               "pr_auc": [np.nan],
               "total_synergies": int(data.y[pool_idx].sum()),
               "pool_size": len(pool_idx)}

    for r in range(n_rounds):
        if len(remaining) <= k:
            break
        mean, std = predictor(model_factory, data, measured, remaining,
                              n_models=n_models, seed=seed + r, **train_kw)
        chosen = np.asarray(acquisition(mean, std, k, rng), dtype=int)[:k]
        picked = remaining[chosen]

        history["pr_auc"].append(pr_auc(data.y[remaining], mean)
                                 if data.y[remaining].sum() > 0 else np.nan)
        measured = np.concatenate([measured, picked])
        remaining = np.setdiff1d(remaining, picked)
        history["n_measured"].append(len(measured))
        history["n_found"].append(int(data.y[measured].sum()))

        if verbose:
            print(f"  round {r + 1:2d} · {len(measured):5d} measurements · "
                  f"{history['n_found'][-1]:3d} synergistic pairs found "
                  f"({history['n_found'][-1] / history['total_synergies']:.0%} "
                  f"of the pool)")

    history["pr_auc"] += [np.nan] * (len(history["n_measured"])
                                     - len(history["pr_auc"]))
    return history


def acquisition_random(mean, std, k, rng):
    """Select at random. This is the campaign without a model."""
    return rng.choice(len(mean), size=min(k, len(mean)), replace=False)


def cells_subset(data: SynergyData, n_cells: int = 5, seed: int = 0) -> np.ndarray:
    """Keep only some cell lines, as a real screening platform does.

    An incubator holds a small number of cell lines at the same time. This
    also makes the lab run more quickly.
    """
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(data.cells), size=n_cells, replace=False)
    return np.flatnonzero(np.isin(data.ic, chosen))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_training(model, ax=None):
    """Draw the loss and then the PR-AUC after each epoch.

    Train the model with `track=True` before you call this function.

    The left panel is the usual picture of a training run: the loss on the
    training set and the loss on the validation set. The right panel repeats
    the same story with the measure that this lab uses to decide.
    """
    import matplotlib.pyplot as plt
    h = getattr(model, "history", None)
    if not h or not h["epoch"]:
        raise ValueError("no history. Train the model with track=True.")
    if ax is None:
        _, ax = plt.subplots(1, 2, figsize=(11, 3.8))

    best = int(np.nanargmax(h["val_pr_auc"])) if np.any(
        ~np.isnan(h["val_pr_auc"])) else None

    ax[0].plot(h["epoch"], h["train_loss"], color=PALETTE[0], lw=2,
               label="training")
    if np.any(~np.isnan(h["val_loss"])):
        ax[0].plot(h["epoch"], h["val_loss"], color=PALETTE[1], lw=2,
                   label="validation")
    ax[0].set_ylabel("cross-entropy loss")
    ax[0].set_title("loss")

    ax[1].plot(h["epoch"], h["train_pr_auc"], color=PALETTE[0], lw=2,
               label="training")
    ax[1].plot(h["epoch"], h["val_pr_auc"], color=PALETTE[1], lw=2,
               label="validation")
    ax[1].set_ylabel("PR-AUC")
    ax[1].set_title("quality on the rare class")

    for a in ax:
        if best is not None:
            a.axvline(h["epoch"][best], ls=":", c="grey", lw=1.2)
        a.set_xlabel("epoch")
        a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    if best is not None:
        ax[0].text(h["epoch"][best], ax[0].get_ylim()[1], " kept",
                   va="top", fontsize=8, color="grey")
    return ax


def plot_pr_curve(y_true, y_pred, ax=None, label="model"):
    """Draw the precision-recall curve, with the random level for comparison."""
    import matplotlib.pyplot as plt
    y = np.asarray(y_true, dtype=np.float64)
    order = np.argsort(-np.asarray(y_pred, dtype=np.float64))
    y = y[order]
    tp, fp = np.cumsum(y), np.cumsum(1.0 - y)
    precision, recall = tp / (tp + fp), tp / max(y.sum(), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color=PALETTE[0], lw=2, label=label)
    ax.axhline(y.mean(), ls="--", c=PALETTE[3], lw=1.2, label="random order")
    ax.set_xlabel("recall: share of the synergistic pairs that are found")
    ax.set_ylabel("precision: share of the selected pairs that are right")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_campaigns(histories: dict, ax=None):
    """Draw the number of synergistic pairs found against the cost."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    for i, (label, h) in enumerate(histories.items()):
        ax.plot(h["n_measured"], h["n_found"], marker="o", ms=4, lw=2,
                color=PALETTE[i % len(PALETTE)], label=label)
    any_h = next(iter(histories.values()))
    ax.axhline(any_h["total_synergies"], ls=":", c="grey", lw=1)
    ax.text(any_h["n_measured"][0], any_h["total_synergies"],
            " all the synergistic pairs in the pool",
            va="bottom", fontsize=8, color="grey")
    ax.set_xlabel("number of measurements")
    ax.set_ylabel("synergistic pairs found")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_scores(results: dict, ax=None, baseline: float | None = None,
                reference: dict | None = None, ylabel: str = "PR-AUC"):
    """Draw one bar for each item in `results`.

    `results` maps a name to a list of scores. `reference` adds a second set of
    bars, for example the values from the article.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    labels = list(results)
    x = np.arange(len(labels))
    width = 0.38 if reference else 0.6
    means = [np.mean(results[k]) for k in labels]
    errs = [np.std(results[k]) for k in labels]
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
    ax.bar(x - (width / 2 if reference else 0), means, width, yerr=errs,
           capsize=4, color=colours, label="this run" if reference else None)
    for i, k in enumerate(labels):                    # one point for each fold
        pts = np.atleast_1d(results[k])
        ax.plot(np.full(len(pts), x[i] - (width / 2 if reference else 0)), pts,
                "o", ms=4, color="black", alpha=0.55, zorder=3)
    if reference:
        ref = [reference.get(k, np.nan) for k in labels]
        ax.bar(x + width / 2, ref, width, color="#bbbbbb", label="article")
        ax.legend(frameon=False)
    if baseline is not None:
        ax.axhline(baseline, ls="--", c="crimson", lw=1)
        ax.text(len(labels) - 0.4, baseline, " random", va="bottom",
                fontsize=8, color="crimson")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
