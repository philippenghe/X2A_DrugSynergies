"""Check before the session: is everything installed, and is it fast enough?

    python3 check_install.py

The script runs a small version of what the lab does: it loads the data, it
builds the network, it trains, it predicts, and it runs a campaign of two
rounds. It prints the time of each step.

Run it once on the slowest machine before the session. The times tell you how
to set EPOCHS, N_FOLDS and AL_ROUNDS in the configuration cell of the
notebook.
"""

import os
import sys
import time

# Windows only. See the same comment in the notebook, and "Troubleshooting"
# in the README.
if sys.platform == "win32" and "KMP_DUPLICATE_LIB_OK" not in os.environ:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    print("Windows: OpenMP workaround is active. See the README.\n")

if not (os.path.exists("td_utils.py") and os.path.isdir("data")):
    print("This command must run in the folder of the lab. This folder holds\n"
          "TD_synergies.ipynb, td_utils.py and a data folder.\n\n"
          f"You are in:  {os.getcwd()}\n\n"
          "Go into the folder of the lab, then give the command again. If you\n"
          "do not have the files, see 'Get the files' in GETTING_STARTED.md.")
    sys.exit(1)

STEPS = []


def step(name):
    def decorator(f):
        STEPS.append((name, f))
        return f
    return decorator


@step("import the libraries")
def _imports():
    import numpy, pandas, matplotlib, torch  # noqa: F401
    import torch.nn as nn  # noqa: F401
    return (f"numpy {numpy.__version__} · pandas {pandas.__version__} · "
            f"matplotlib {matplotlib.__version__} · torch {torch.__version__}")


@step("load the data")
def _data():
    import td_utils as U
    global data
    data = U.load_data("data")
    return data.summary()


@step("build the network and run one forward pass")
def _forward():
    import numpy as np, torch, torch.nn as nn
    import td_utils as U

    class Mini(nn.Module):
        # A small copy of the architecture of the lab, for this test only.
        def __init__(self, n_drug, n_cell):
            super().__init__()
            self.drug = nn.Sequential(nn.Linear(n_drug, 256), nn.ReLU(),
                                      nn.Linear(256, 64), nn.ReLU())
            self.cell = nn.Sequential(nn.Linear(n_cell, 128), nn.ReLU(),
                                      nn.Linear(128, 32), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, drug_a, drug_b, cell):
            h = self.drug(drug_a) + self.drug(drug_b)     # a sum, so no order
            return self.head(torch.cat([h, self.cell(cell)], dim=-1))

    global factory
    factory = lambda: Mini(data.n_drug_feat, data.n_cell_feat)
    p = U.predict(factory(), data, np.arange(200))
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()
    assert U.predict(factory(), data, np.arange(0)).shape == (0,)
    return f"output of shape {p.shape}, probabilities inside [0, 1]"


@step("train on 4 000 measurements, 5 epochs")
def _train():
    import td_utils as U
    tr, te = U.split_random(data, frac_test=0.2, seed=0)
    U.set_seed(0)
    m = U.train_model(factory(), data, tr[:4000], val_idx=tr[4000:5000],
                      epochs=5, track=True)
    assert len(m.history["epoch"]) == 5, "the history is not complete"
    s = U.pr_auc(data.y[te], U.predict(m, data, te))
    return f"PR-AUC = {s:.3f} (random order: {data.y.mean():.3f})"


@step("all the drug and cell representations")
def _features():
    import td_utils as U
    sizes = []
    for name in U.DRUG_FEATURES:
        sizes.append(f"{name} {U.load_data('data', drug_features=name).n_drug_feat}")
    for name in U.CELL_FEATURES:
        sizes.append(f"cell/{name} {U.load_data('data', cell_features=name).n_cell_feat}")
    return " · ".join(sizes)


@step("active learning campaign, 2 rounds")
def _campaign():
    import td_utils as U
    pool = U.cells_subset(data, n_cells=5, seed=0)
    h = U.run_campaign(data, U.acquisition_random, model_factory=factory,
                       pool_idx=pool, n_init=100, k=100, n_rounds=2,
                       n_models=2, seed=1, epochs=5, verbose=False)
    assert len(h["n_measured"]) == 3
    return (f"{h['n_measured'][-1]} measurements, "
            f"{h['n_found'][-1]} synergistic pairs of {h['total_synergies']}")


def main():
    print(f"python {sys.version.split()[0]}\n")
    total = 0.0
    for name, f in STEPS:
        t0 = time.time()
        try:
            detail = f()
        except Exception as exc:                      # noqa: BLE001
            print(f"  FAILED {name}\n         {type(exc).__name__}: {exc}")
            if isinstance(exc, ModuleNotFoundError):
                print("\nA library is missing in the Python that runs this "
                      "script.\nInstall the libraries with this exact "
                      "command:\n\n"
                      f'    "{sys.executable}" -m pip install -r '
                      "requirements.txt\n\n"
                      "Use 'python -m pip', and not 'pip'. On Windows, 'pip' "
                      "can\npoint to a different Python than the one you run.")
            else:
                print("\nThe lab cannot run as it is. "
                      "See the installation instructions in the README.")
            return 1
        dt = time.time() - t0
        total += dt
        print(f"  OK     {name}  [{dt:.1f} s]\n         {detail}")

    print(f"\neverything is in place ({total:.0f} s in total)")
    if total > 90:
        print("Slow machine: lower EPOCHS, EPOCHS_FAST and AL_ROUNDS "
              "in the notebook.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
