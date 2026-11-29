# Discovery of optimal drug combinations

*Can AI find the few drug pairs that work together, among tens of thousands
of possibilities — without running every experiment?*

**Session 10 — Introduction to AI, 2A, École Polytechnique.**
90 minutes of lecture, 90 minutes of lab. Everything runs on the CPU.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/philippenghe/X2A_DrugSynergies/blob/main/TD_synergies.ipynb)

![Active learning cycle in synergistic drug discovery](images/image_drug_combinations.png)

## Summary

Cancer cells quickly become resistant to single drugs, so most chemotherapies
combine two already-approved molecules. The interesting pairs are the
synergistic ones, where the combined effect exceeds the sum of the individual
effects — and they are rare: 3.5% of the pairs in this data set. With
thousands of candidate drugs and hundreds of cancer cell lines, the search
space is far too large to explore exhaustively.

In this session you will train a network to predict synergy from a drug pair
and its cellular context, test how far its predictions generalise to drugs and
cell lines it has never seen, and finally let the model choose its own
experiments.

## Lecture

- Drug discovery challenges: resistance, repurposing, why combinations, and
  the cost of a real screening campaign
- Concepts in drug responses: dose-response, IC50, how synergy is quantified
  (Loewe and Bliss scores)
- Cell models: cancer cell lines, tissues of origin, gene expression as a
  description of the cellular environment
- Drug combinations: representing a molecule as a vector (fingerprints), the
  combinatorial explosion, and what a predictor can realistically learn
- Active learning: closing the loop between prediction and experiment, and
  the exploration-exploitation trade-off

## Lab

| Part | Subject | Time |
|---|---|---|
| 1 | The data, and how a synergy score is calculated | 15 min |
| 2 | Build a model, and train it | 35 min |
| 3 | How well does the model generalize? | 20 min |
| 4 | Let the model choose the experiments | 20 min |
| 5 | Bonus: which representation is important? | spare time |

Part 1 builds a dose-response grid, computes the expected inhibition under
Bliss independence, reads the excess as synergy, and shows the same experiment
as an isobologram against the Loewe additivity line — so that the score in the
data set means something. Part 2 is the main one: the students build the
network, check it, write one epoch of gradient descent, run the training loop,
read the train and validation loss curves, and end on the precision-recall
curve. Part 3
compares four generalization scenarios against the values published in the
article, one scenario per cell. Part 4 runs active learning campaigns and
varies the batch size. Part 5 compares six drug representations and two cell
representations.

### Data

The real screening campaign behind the article: 38 anticancer drugs, 22 of
them FDA-approved, combined pairwise across 29 cancer cell lines drawn from
six tissues — 15 117 measured combinations, of which 537 (3.55%) are
synergistic. Each pair was tested over a grid of concentrations in replicate
on a robotic platform, and the resulting dose-response surfaces were reduced
to a single Loewe synergy score. Each cell line comes with the expression
profile of 908 landmark genes.

Because every combination in this matrix has already been measured, the lab
can reveal them one batch at a time, and so replay a screening campaign that
originally took months of robot time.

Data from DrugComb and GDSC, as published by the authors in
[LBiophyEvo/DrugSynergy](https://github.com/LBiophyEvo/DrugSynergy) and
converted here to a dependency-free format — see
[`data/README.md`](data/README.md) for the schema, the provenance and how to
regenerate it.

### Methods

MLP with a shared drug encoder, gradient descent, cross-entropy loss with
class weighting, early stopping, evaluation on imbalanced data (PR-AUC and
precision at rank k), model ensembles for uncertainty estimation, acquisition
functions.

---

## For students: how to run the lab

A step-by-step guide, written for someone who has never used a notebook, is in
[`GETTING_STARTED.md`](GETTING_STARTED.md). The short version follows.

**On Google Colab** — click the badge above. Nothing to install. You need a
Google account. Download your results as you go: if the network drops, the
session loses its memory.

**If the clone fails** — on a network that blocks GitHub, for example — the
first cell falls back: it asks for `lab_files.zip`, which holds `td_utils.py`
and `data/`, and unpacks it into the session. The rest of the notebook then
runs normally. For that route the students need two files, the notebook and
the archive, both downloadable from this repository. Nothing to do in advance:
the fallback only appears when the clone does not work.

**On your own machine.** First get the files. This works the same on
Windows, macOS and Linux:

```
cd ~                  # or the folder where you want the project
git clone https://github.com/philippenghe/X2A_DrugSynergies.git
cd X2A_DrugSynergies
```

`git clone` makes the project folder in the directory where you are. The
first command decides which directory this is. `~` is your home folder; any
other folder is correct, if no cloud service synchronizes it. On Windows,
OneDrive usually synchronizes the `Documents` folder, and this is why the
example uses the home folder.

These commands need git. Without git, click the green **Code** button at the
top of this page, then **Download ZIP**, and unzip the archive into an empty
folder. Windows proposes a folder that has the name of the archive: accept
it, then open it, because you can find a second folder with the same name
inside. The files of the lab are in that second folder. Then open a terminal
in that second folder: on Windows, Shift + right-click inside it, then *Open
PowerShell window here*. The terminal must be in the folder that holds
`TD_synergies.ipynb`, and not above it.

**Then, if you already use Jupyter**, install nothing before you know what is
absent. The lab needs numpy, pandas, matplotlib and torch, and nothing else.
Run `python check_install.py` on Windows, or `python3 check_install.py` on
macOS and Linux.

If every step is `OK`, start the notebook from the same terminal with
`jupyter lab TD_synergies.ipynb`. Your browser opens on the notebook; if it
does not, the terminal prints an address that starts with
`http://localhost:8888/`. Keep that terminal open while you work, because it
holds the Jupyter server, and press Ctrl+C in it at the end.

If the first step fails, the message names the library that is absent.
Install that library only, with the same tool that installed your other
libraries. To know which tool this is, run `conda list numpy` and look at the
end of the line:

- the line ends with `pypi` — your libraries come from pip;
- the line does not end with `pypi` — they come from conda;
- `conda` is not a command on your machine — you have no conda, thus pip.

With conda, the name of the torch package is `pytorch-cpu`, and not `torch`:
`conda install conda-forge::pytorch-cpu`. The command `conda install torch`
fails. With pip, the name is `torch`: `python -m pip install torch`.

Do not mix the two tools. Libraries from conda and libraries from pip can
each bring their own copy of a file with the name `libiomp5md.dll`. Two
copies of it in one process stop the notebook at the first figure, with the
message `OMP: Error #15`. No setting repairs this. Make a new environment
instead, as below, and take the four libraries from one source only.

**If you have no Python yet**, make a new environment in the project folder.
The commands are not the same on all systems. Use the block for your system.
Give one command at a time, and wait until it is complete.

On **macOS** or **Linux**, in Terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 check_install.py
jupyter lab TD_synergies.ipynb
```

On **Windows**, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_install.py
jupyter lab TD_synergies.ipynb
```

The installation of the packages needs some minutes, and it stops for two to
five minutes on `torch`, which is 200 MB. This is normal.

Do not put two commands on one line with `&&`. PowerShell does not accept
this.

`git clone` makes the project folder inside the directory you are in. The
first command puts you in your home folder. Thus the project goes to
`X2A_DrugSynergies` directly in your home folder. Any other folder is correct,
if no cloud service synchronizes it.

The `venv` command makes a virtual environment. The command after it starts
the environment. Then the prompt starts with `(.venv)`.

**Write `python -m pip`, and not `pip`.** The two are not equivalent. `pip`
alone is a program that your system finds on the `PATH`, and it can be the
`pip` of a different Python. `python -m pip` is always the `pip` of the
Python that you run. On Windows, a virtual environment that comes from
Anaconda or Miniconda often has no `pip` program of its own. Then `pip`
installs the libraries in the Anaconda Python, the virtual environment stays
empty, and `check_install.py` says that numpy is missing. The `--upgrade pip`
command corrects this environment, and it is also a good idea in itself.

**If PowerShell refuses `.venv\Scripts\Activate.ps1`** with a message about
scripts that are disabled, give this command, then give the activation
command again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**Or use `conda`** in place of the `venv` and `pip` commands. The file in
this repository takes every package from conda-forge. These two commands are
the same on all systems:

```bash
conda env create -f environment.yml
conda activate td-synergies
```

Then give the `check_install.py` and `jupyter lab` commands of your block.

The two routes differ in where the environment lives. With `pip`, it is the
`.venv` folder inside `X2A_DrugSynergies`: delete that one folder and nothing
is left behind. With `conda`, it sits among your other conda environments, so
removing the project folder leaves it there; `conda env remove -n
td-synergies` takes it away.

The lab needs numpy, pandas, matplotlib and torch only. All four are already
installed on Colab.

**Do not install torch with `pip` in a conda environment.** This is the one
combination that breaks, and the conda channel does not change it. Use one
package manager, not two: either the `pip` route above in a new virtual
environment, or the conda file `environment.yml`. See Troubleshooting below.

**Before the session**: open the notebook and run the first cell, so that any
installation problem is solved in advance and not during the lab.

## Troubleshooting

**The kernel dies, and the terminal shows "OMP: Error #15".** This happens on
Windows, when one process loads two copies of `libiomp5md.dll`, the Intel
OpenMP runtime. A conda environment and a pip package can each bring a copy:
on conda-forge the file comes with the `llvm-openmp` package, which many
packages need, and the torch wheel from PyPI holds its own copy in
`site-packages/torch/lib`. The notebook sets `KMP_DUPLICATE_LIB_OK=TRUE` on
Windows, which lets the process continue. Intel calls this workaround unsafe,
because it can also give wrong results without any message.

Two clean solutions remove the conflict instead:

- use one single source for the packages. The conda file in this repository
  takes pytorch and numpy from conda-forge, so one copy of the file serves
  everything: `conda env create -f environment.yml`.
- or use a pip virtual environment, with no conda in it. There, only torch
  brings this file, thus there is one copy again.

To see the copies on your own machine, use `conda list llvm-openmp` for the
conda one, and look for `libiomp5md.dll` under `site-packages/torch/lib` for
the pip one.

A mix of the two package managers in the same environment is the usual cause.

**Colab has none of these problems.** It runs on Linux with one consistent set
of packages. If a laptop resists, use Colab.

## Repository layout

```
TD_synergies.ipynb           the lab, with four functions to write
TD_synergies_corrige.ipynb   the answers
lab_files.zip                td_utils.py and data/, for Colab without a repository
td_utils.py                  loading, splits, training loop, figures
check_install.py             installation check (~1 min)
data/                        the data; provenance in data/README.md
tools/build_notebooks.py     rebuilds both notebooks from one source
tools/prepare_data.py        regenerates data/ from the authors' repository
tools/check_dataset.py       checks the order of magnitude of each scenario
tools/ipc.py, torch_pickle.py  Feather and PyTorch-pickle readers, no dependency
```

## Notes for the teacher

**What the students write.** Five incomplete cells, eight tasks (`TODO 1` to
`TODO 4c`), about thirty lines: the Bliss expectation on a dose grid, the
three blocks of the network, the forward pass with a shared encoder, the five
steps of one training epoch, the precision at rank k, and the three
acquisition functions. The blocks and the forward pass share one cell, which
is why the six items above sit in five cells. Everything else is given,
otherwise 90 minutes is not enough.

Part 2 carries most of the work now. A test cell runs between the model and
the training: it checks the output shape, the range of the probabilities, that
the drug encoder is shared, and that exchanging the two drugs changes nothing.
That last check is the one that catches the interesting mistake, because a
model built with a concatenation trains and scores without ever complaining.
`admin/solutions_projection.html` holds the same answers on eight screens, in
large type, for the projector.

**Calculation cost.** The configuration cell at the top of the notebook holds
every knob (`EPOCHS`, `EPOCHS_FAST`, `N_FOLDS`, `AL_*`). Run `check_install.py`
on a slow machine for the orders of magnitude; if it takes more than 90
seconds, lower those values. The expensive cells are part 3 (nine trainings),
part 4 (four campaigns), and part 5 (nine trainings, which is why part 5 is a
bonus).

**Reference values.** The article reports, for its MLP on this data set:
0.59 ± 0.20 on a new pair, 0.51 ± 0.17 on a new cell line, 0.38 ± 0.07 on a
new tissue, 0.37 ± 0.23 on a new drug, against 0.036 for a random order. The
notebook draws these values next to the ones the students obtain.

**On part 3, a warning.** With three folds the standard deviations are as
large as the differences between scenarios, exactly as in the article, which
needed 20 to 50 folds. The notebook is written accordingly: it presents the
published numbers as the reference, it makes the error bars an object of
study, and it states the published conclusion — a new drug is harder than a
new cell line — as the article's result rather than as something three folds
can establish. If you want the published order to come out cleanly in the
session, raise `N_FOLDS` to about ten, which costs about ten minutes: better
run once at home and shown, than on 25 laptops.

**Active learning.** On a pool of 2 608 pairs with 71 synergistic ones, 700
model-driven measurements find about 66% of them, against 28% for random
selection.

**The two moments not to miss.** The train/validation curves in part 2, where
the two PR-AUC curves separate and early stopping becomes visible rather than
abstract. And the batch size in part 4: small batches find more per
measurement, which contradicts the throughput intuition and connects the lab
to real platform constraints.

**To modify the lab.** Do not edit the notebooks by hand. Both are produced
by `python3 tools/build_notebooks.py` from one source, which keeps the answers
from drifting away from the lab. The same command rebuilds `lab_files.zip`,
so run it again after any change to `data/` or to `td_utils.py`.

**The first cell of the notebook** points at
`github.com/philippenghe/X2A_DrugSynergies`. It clones that repository when
the files are not already there, and falls back to asking for
`lab_files.zip` if the clone fails. Change `REPO_URL` if you rename or move
the repository.

## Licence

The teaching material — the notebooks, `td_utils.py` and the scripts in
`tools/` — is under the MIT licence; see `LICENSE`. The files in `data/` are
derived from DrugComb and from GDSC and keep the conditions of those two
databases; see `data/README.md`.

## Reference

S. Wang, A. Allauzen, P. Nghe, V. Opuu, *A guide for active learning in
synergistic drug discovery*, Scientific Reports 15:3484 (2025),
[doi:10.1038/s41598-025-85600-3](https://doi.org/10.1038/s41598-025-85600-3).
Code: [LBiophyEvo/DrugSynergy](https://github.com/LBiophyEvo/DrugSynergy).
