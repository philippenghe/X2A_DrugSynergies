"""Check the order of magnitude of the lab scenarios.

The script uses a scikit-learn stand-in, and not the PyTorch network of the
lab. It does not look for the best score. It only confirms that the data in
place carries usable information, and it places the scenarios next to each
other.

Warning: with few folds, the standard deviations are as large as the
differences between the scenarios. See the notes in the README.

    python3 tools/check_dataset.py [n_folds]
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import td_utils as U

N_FOLDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

data = U.load_data(Path(__file__).resolve().parent.parent / "data")
print(data.summary())
print(f"\nrandom order gives PR-AUC = {data.y.mean():.4f}\n")

drug = data.drug_feat[data.ia] + data.drug_feat[data.ib]   # sum: no order


def run(X, train_idx, test_idx):
    clf = MLPClassifier((128, 64), max_iter=120, early_stopping=True,
                        n_iter_no_change=6, random_state=0)
    clf.fit(X[train_idx], data.y[train_idx])
    return U.pr_auc(data.y[test_idx], clf.predict_proba(X[test_idx])[:, 1])


# --- 1. effect of the cell description, on a random split ----------------
train_idx, test_idx = U.split_random(data, frac_test=0.2, seed=0)
for label, X in [("drugs only", drug),
                 ("drugs + cell identity",
                  np.hstack([drug, U.load_data(
                      Path(__file__).resolve().parent.parent / "data",
                      cell_features="onehot").cell_feat[data.ic]])),
                 ("drugs + gene expression",
                  np.hstack([drug, data.cell_feat[data.ic]]))]:
    print(f"  random split / {label:24s} PR-AUC = {run(X, train_idx, test_idx):.3f}")

# --- 2. generalization ----------------------------------------------------
X = np.hstack([drug, data.cell_feat[data.ic]])
print()
for name, make_folds in [("new pair", U.folds_leave_pair_out),
                         ("new cell line", U.folds_leave_cell_out),
                         ("new tissue", U.folds_leave_tissue_out),
                         ("new drug", U.folds_leave_drug_out)]:
    scores = [run(X, tr, te) for tr, te in make_folds(data, n_folds=N_FOLDS, seed=0)]
    print(f"  {name:14s} PR-AUC = {np.mean(scores):.3f} "
          f"(+/- {np.std(scores):.3f})   over {len(scores)} folds")

print("\nThe article reports, with its own network and 20 to 50 folds:")
print("  new pair 0.59 · new cell line 0.51 · new tissue 0.38 · new drug 0.37")
