"""Build TD_synergies.ipynb (the lab) and TD_synergies_corrige.ipynb (answers).

Both notebooks come from this one source, so that they cannot diverge. Each
cell with a gap also holds its answer.

    python3 tools/build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text):
    return {"kind": "md", "src": text}


def code(text, solution=None):
    return {"kind": "code", "src": text, "solution": solution}


CELLS = [

md(r'''# Discovery of optimal drug combinations

**Session 10 — Introduction to AI, 2A.** Programming lab, 1 hour 30 minutes.

## The problem

A cancer cell that receives one single drug usually becomes resistant to it.
The cell uses a different pathway to replace the pathway that the drug blocks.
Doctors therefore combine two drugs that are already approved.

The useful pairs are the **synergistic** pairs. The effect of the two drugs
together is larger than the sum of the two separate effects. These pairs are
rare. In the data of this lab, 3.5% of the pairs are synergistic.

The number of possible pairs is very large. With 100 drugs and one cell line,
there are 4950 pairs. One laboratory needs years to test them all. You cannot
measure everything. The question of this lab is therefore: **what must you
measure?**

## The plan

| Part | Subject | Time |
|---|---|---|
| 1 | The data, and how to calculate a synergy score | 15 min |
| 2 | Build a model, and train it | 35 min |
| 3 | How well does the model generalize? | 20 min |
| 4 | Let the model choose the experiments | 20 min |
| 5 | Bonus: which representation is important? | if you have time |

You write five cells, marked `# TODO`: the synergy calculation, the network,
its forward pass, one epoch of training, and the way to choose the next
experiments. That is about thirty lines in total. The notebook gives you
everything else, and a test cell tells you whether your network is correct
before you train it.

The questions in *italic text* are for discussion. You do not have to write an
answer to them.

The lab uses the data and the results of this article:
Wang, Allauzen, Nghe and Opuu, *A guide for active learning in synergistic
drug discovery*, Scientific Reports 15:3484 (2025).
'''),

code(r'''# --- Start ---------------------------------------------------------------
# This cell makes the data and the helper module available, then imports
# everything. It covers three situations:
#   * the files are already next to this notebook  -> nothing happens
#   * the repository can be cloned                 -> it is cloned
#   * the clone fails and you are on Colab         -> you are asked to upload
#     lab_files.zip, which you can download from the repository
REPO_URL = "https://github.com/philippenghe/X2A_DrugSynergies"

import os, sys, subprocess, time, zipfile

# Windows only. PyTorch and numpy can each carry their own copy of the Intel
# OpenMP library. Two copies in one process stop the kernel. This line lets
# the process continue. It is a workaround, not a repair: see the README.
if sys.platform == "win32" and "KMP_DUPLICATE_LIB_OK" not in os.environ:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    print("Windows: OpenMP workaround is active. See the README.")


def get_lab_files():
    if os.path.exists("td_utils.py"):
        return "the files are already here"
    if REPO_URL:
        done = subprocess.run(["git", "clone", "--depth", "1",
                               REPO_URL + ".git", "lab"],
                              capture_output=True, text=True)
        if done.returncode == 0:
            os.chdir("lab")
            return "cloned from " + REPO_URL
        print("the clone failed:", done.stderr.strip().splitlines()[-1:])
    if "google.colab" in sys.modules:
        from google.colab import files
        print("Choose lab_files.zip, the archive that comes with this notebook.")
        for name in files.upload():
            if name.endswith(".zip"):
                zipfile.ZipFile(name).extractall(".")
                return "unpacked " + name
    raise SystemExit("td_utils.py is missing. Put this notebook in the lab "
                     "folder, or fill in REPO_URL above.")


print(get_lab_files())

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import td_utils as U
from td_utils import PALETTE

# --- Settings that control the calculation time --------------------------
# Everything runs on the CPU. These values are a compromise between the time
# and the quality of the result. Make them smaller if your machine is slow.
EPOCHS      = 30   # training in part 2
EPOCHS_FAST = 15   # the many short trainings in parts 3, 4 and 5
N_FOLDS     = 3    # folds for each scenario in part 3
AL_INIT     = 100  # first measurements of the campaign in part 4
AL_K        = 100  # measurements in each round
AL_ROUNDS   = 5    # number of rounds
AL_MODELS   = 3    # number of models in the ensemble

torch.set_num_threads(os.cpu_count() or 2)
U.set_seed(0)
print("PyTorch", torch.__version__, "· calculation on", U.DEVICE)
'''),

# =====================================================================
md(r'''# Part 1 — The data, and how to calculate a synergy score

## What is one measurement?

One row of the data set is one experiment. The experiment has two drugs and
one cell line. But the laboratory does not use one single dose. It uses a
grid of doses. It mixes several concentrations of drug A with several
concentrations of drug B. Then it counts the cells that are still alive after
some days.

The result of one experiment is therefore not one number. It is a matrix. Each
cell of the matrix gives the **inhibition** at one pair of doses. An inhibition
of 0 means that all the cells are alive. An inhibition of 1 means that all the
cells are dead.

The first row and the first column of the matrix are special. In the first
row, the dose of drug A is zero. This row therefore gives the effect of drug B
alone. In the same way, the first column gives the effect of drug A alone.

## How do you find synergy in this matrix?

You cannot see synergy in the measured matrix alone. You must compare the
measured inhibition with the inhibition that you **expect** if the two drugs
do not interact.

There is more than one way to calculate this expected value. Two ways are
common, and they start from two different ideas.

**Bliss independence.** The two drugs act on the cells independently, like two
independent probabilities. If drug A alone kills the fraction `a` of the
cells, and drug B alone kills the fraction `b`, the expected result is:

$$E_{\text{Bliss}} = a + b - a\,b$$

The term `a·b` removes the cells that both drugs kill, so that they are not
counted twice.

**Loewe additivity.** A drug combined with itself must show no synergy. This
single requirement fixes the whole reference model. Write $D_A(E)$ for the
dose of drug A alone that gives the effect $E$, and $D_B(E)$ for the same with
drug B. Then the pair of doses $(d_A, d_B)$ is additive when:

$$\frac{d_A}{D_A(E)} + \frac{d_B}{D_B(E)} = 1$$

Read the left side as a count of doses: each drug contributes the share of a
full dose that it provides. If the sum is **below 1**, the pair reaches the
effect $E$ with less drug than additivity requires, so the pair is
synergistic. Above 1, the two drugs work against each other.

The data of this lab uses Loewe. For each pair of doses, DrugComb solves the
equation above to obtain the expected inhibition, then takes the excess over
that expectation, in percentage points, and averages it over the dose grid.
A pair is called synergistic above 10, which is about 10 percentage points of
unexpected inhibition.

The next cells use the Bliss formula, because it is one line and needs no
equation solver. The principle is identical: compare the measurement with the
expectation. The figure after that shows the Loewe view of the same data.
'''),

code(r'''# An example of a dose-response experiment.
# The numbers in this cell are an illustration of the definition. They do not
# come from the campaign. The data set gives you only the final score.

doses = np.array([0.0, 0.1, 1.0, 10.0])        # in units of the IC50

def hill(dose, ic50, slope=1.0):
    # The usual shape of a dose-response curve.
    return dose**slope / (dose**slope + ic50**slope)

effect_a = hill(doses, ic50=1.0)               # drug A alone
effect_b = hill(doses, ic50=2.0)               # drug B alone

# The interaction between the two drugs. It is strongest where each drug is
# near its own IC50, and it is zero when either dose is zero.
def interaction(effect):
    return 4 * effect * (1 - effect)

def combine(ea, eb, strength=0.22):
    # Bliss expectation, plus the interaction term.
    base = ea[:, None] + eb[None, :] - ea[:, None] * eb[None, :]
    extra = strength * np.outer(interaction(ea), interaction(eb))
    return np.clip(base + extra, 0, 1)

# The measured matrix. The first row and the first column stay equal to the
# single-drug effects, because one of the two doses is zero there.
measured = combine(effect_a, effect_b)

print("inhibition of drug A alone :", np.round(effect_a, 3))
print("inhibition of drug B alone :", np.round(effect_b, 3))
print("\nmeasured matrix (rows = dose of A, columns = dose of B) :")
print(pd.DataFrame(np.round(measured, 3), index=doses, columns=doses).to_string())
'''),

code(r'''def bliss_expected(effect_a, effect_b):
    # Give the expected inhibition for each pair of doses, with no interaction.
    #
    # effect_a : inhibition of drug A alone, one value for each dose  (4,)
    # effect_b : inhibition of drug B alone, one value for each dose  (4,)
    # result   : a matrix (4, 4)
    #
    # TODO 1 — Write the Bliss formula: a + b - a*b.
    # Use effect_a[:, None] and effect_b[None, :] to combine the two vectors
    # into a matrix. This is the same as two nested loops, but faster.
    raise NotImplementedError("TODO 1")


expected = bliss_expected(effect_a, effect_b)
excess = measured - expected
print("excess inhibition (measured - expected) :")
print(pd.DataFrame(np.round(excess, 3), index=doses, columns=doses).to_string())
''', r'''def bliss_expected(effect_a, effect_b):
    # Give the expected inhibition for each pair of doses, with no interaction.
    a = effect_a[:, None]
    b = effect_b[None, :]
    return a + b - a * b


expected = bliss_expected(effect_a, effect_b)
excess = measured - expected
print("excess inhibition (measured - expected) :")
print(pd.DataFrame(np.round(excess, 3), index=doses, columns=doses).to_string())
'''),

code(r'''fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))

ax[0].plot(doses[1:], effect_a[1:], "o-", lw=2, color=PALETTE[0], label="drug A")
ax[0].plot(doses[1:], effect_b[1:], "s-", lw=2, color=PALETTE[1], label="drug B")
ax[0].set_xscale("log")
ax[0].set_xlabel("dose (x IC50)")
ax[0].set_ylabel("inhibition")
ax[0].set_title("each drug alone")
ax[0].legend(frameon=False)
ax[0].spines[["top", "right"]].set_visible(False)

for a, m, title, cmap, lim in [
        (ax[1], measured, "measured", "viridis", (0, 1)),
        (ax[2], expected, "expected (Bliss)", "viridis", (0, 1)),
        (ax[3], excess, "excess = synergy", "RdBu_r", (-0.25, 0.25))]:
    im = a.imshow(m, cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower")
    a.set_xticks(range(4)); a.set_xticklabels(doses)
    a.set_yticks(range(4)); a.set_yticklabels(doses)
    a.set_xlabel("dose of B"); a.set_ylabel("dose of A")
    a.set_title(title)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                   color="white" if cmap == "viridis" and m[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=a, fraction=0.046)

plt.tight_layout(); plt.show()
'''),

md(r'''Look at the third and the fourth figure. They contain the same experiment.
The third figure shows what you expect with no interaction. The fourth figure
shows the difference. The excess is zero on the first row and on the first
column, because one of the two doses is zero there. The excess is large in the
middle of the grid. This pair of drugs is synergistic.

The data set gives you one number for each experiment, not a matrix. That
number is the Loewe score. It summarises the excess over the whole grid, and
it is multiplied by 100. A score of 10 therefore means an excess of about 0.1,
or 10 percentage points of inhibition. The article calls a pair synergistic if
the score is more than 10.

*Question: the excess in the figure is positive. What does a negative excess
mean for a patient?*

The same experiment looks different through the Loewe equation. Instead of one
pair of doses, follow **all** the pairs of doses that reach the same effect.
Additivity says that these pairs lie on a straight line between "a full dose
of A alone" and "a full dose of B alone". The next figure draws that line, and
the curve that the experiment actually follows.
'''),

code(r'''# The same experiment over the whole dose plane, not only on four doses.
dose_a = np.linspace(0, 3, 200)
dose_b = np.linspace(0, 4, 200)
surface = combine(hill(dose_a, ic50=1.0), hill(dose_b, ic50=2.0))

LEVEL = 0.5                      # the effect level that we follow
full_a, full_b = 1.0, 2.0        # dose of each drug alone that reaches LEVEL

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))

im = ax[0].contourf(dose_b, dose_a, surface, levels=14, cmap="viridis")
ax[0].contour(dose_b, dose_a, surface, levels=[LEVEL], colors="white", linewidths=2)
ax[0].set_title("inhibition over the dose plane")
fig.colorbar(im, ax=ax[0], fraction=0.046, label="inhibition")

ax[1].contour(dose_b, dose_a, surface, levels=[LEVEL],
              colors=[PALETTE[0]], linewidths=2.5)
ax[1].plot([full_b, 0], [0, full_a], "--", color=PALETTE[3], lw=2)
ax[1].fill_between([0, full_b], [full_a, 0], color=PALETTE[2], alpha=0.12)
ax[1].text(0.25, 0.22, "synergy\n(less drug than\nadditivity needs)",
           color=PALETTE[2], fontsize=9)
ax[1].text(1.15, 0.72, "Loewe additivity", color=PALETTE[3], fontsize=9,
           rotation=-30)
ax[1].text(0.95, 0.30, "50% inhibition", color=PALETTE[0], fontsize=9)
ax[1].set_xlim(0, full_b * 1.3); ax[1].set_ylim(0, full_a * 1.3)
ax[1].set_title("isobologram at 50% inhibition")

for a in ax:
    a.set_xlabel("dose of B"); a.set_ylabel("dose of A")
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
'''),

md(r'''The dashed line is additivity: every point on it reaches 50% inhibition with
a combination that is worth exactly one full dose. The solid curve is what the
experiment reaches. It passes **below** the line, inside the shaded area, so
the same effect needs less of both drugs than additivity requires. That is
synergy, in the form that the Loewe equation describes.

A curve above the line would mean the opposite: the two drugs would get in the
way of each other.

Now open the real data.
'''),

code(r'''data = U.load_data("data")
print(data.summary())
data.table.head()
'''),

code(r'''fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))

ax[0].hist(data.score, bins=80, color="#4c72b0")
ax[0].axvline(10, color="crimson", lw=1.5)
ax[0].text(12, ax[0].get_ylim()[1] * 0.75, "synergy\nthreshold",
           color="crimson", fontsize=9)
ax[0].set_xlabel("Loewe synergy score")
ax[0].set_ylabel("number of pairs")
ax[0].set_title("most pairs do nothing")

by_tissue = data.table.assign(tissue=data.tissue_of_row).groupby("tissue").is_synergy.mean()
ax[1].barh(by_tissue.index, by_tissue.values, color="#4c72b0")
ax[1].axvline(data.y.mean(), ls="--", c="crimson", lw=1)
ax[1].set_xlabel("fraction of synergistic pairs")
ax[1].set_title("the tissue has an effect")

by_cell = data.table.groupby("cell_line").is_synergy.mean().sort_values()
ax[2].plot(range(len(by_cell)), by_cell.values, "o", ms=4, color="#4c72b0")
ax[2].axhline(data.y.mean(), ls="--", c="crimson", lw=1)
ax[2].set_xlabel("cell line, in order")
ax[2].set_ylabel("fraction of synergistic pairs")
ax[2].set_title("the cell line has a large effect")

for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

print(f"synergistic pairs : {int(data.y.sum())} of {len(data)} "
      f"({data.y.mean():.2%})")
print(f"from {by_cell.min():.1%} to {by_cell.max():.1%} depending on the cell line")
'''),

code(r'''# Every measured pair on one cell line, as a matrix of synergy scores.
chosen_cell = data.table.cell_line.value_counts().index[0]
sub = data.table[data.table.cell_line == chosen_cell]
names = sorted(set(sub.drug_a) | set(sub.drug_b))
pos = {d: i for i, d in enumerate(names)}

grid = np.full((len(names), len(names)), np.nan)
for a, b, v in zip(sub.drug_a, sub.drug_b, sub.synergy_score):
    grid[pos[a], pos[b]] = grid[pos[b], pos[a]] = v

fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(grid, cmap="RdBu_r", vmin=-30, vmax=30)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=5)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=5)
ax.set_title(f"synergy score of every pair on cell line {chosen_cell}")
fig.colorbar(im, ax=ax, fraction=0.046, label="Loewe synergy score")
plt.tight_layout(); plt.show()

print("white = no interaction · red = synergy · blue = the drugs hinder each other")
'''),

md(r'''Most of the matrix is pale: most pairs do nothing. The red cells are not
spread at random either. Some drugs give a red row or a red column, which
means that they combine well with many partners on this cell line. Change
`chosen_cell` and look again: the pattern moves.
'''),

md(r'''The third figure is already an important result. The same drug pairs give
very different results on different cell lines. Synergy is therefore not a
property of two drugs. It is a property of two drugs **in a cell**.

## How do you measure the quality of a model?

The synergistic pairs are rare. This changes the way you must score a model.

Imagine a model that answers "no synergy" for every pair. This model is
correct for 96.5% of the pairs. Its accuracy is therefore excellent. But the
model is useless: it finds nothing. **Do not use accuracy here.**

Use the **precision-recall** pair instead. Both look only at the pairs that
the model selects:

- **precision** = of the pairs that the model selects, how many are really
  synergistic;
- **recall** = of all the synergistic pairs, how many the model selects.

The two numbers move in opposite directions. If the model selects only one
pair, and that pair is correct, the precision is 1 but the recall is very
small. If the model selects all the pairs, the recall is 1 but the precision
is only 3.5%.

The **PR-AUC** combines the two. It is the area below the precision-recall
curve. It has two reference points:

- **PR-AUC = 1.0** is a perfect model. It puts all the synergistic pairs at
  the top of the list.
- **PR-AUC = 0.036** is a model with no knowledge. It puts the pairs in a
  random order. This value is equal to the fraction of synergistic pairs in
  the data.

The second value is the one to remember. The next cell shows what it means in
the laboratory.
'''),

code(r'''no_skill = data.y.mean()
print(f"PR-AUC of a model that sorts at random : {no_skill:.3f}")
print(f"PR-AUC of a perfect model              : 1.000")
print()
print("What this means for one week of experiments, if you can test 100 pairs:")
print(f"  with no model, you test 100 pairs at random "
      f"-> about {100 * no_skill:.0f} of them are synergistic")
print("  a model with a better PR-AUC puts more synergistic pairs at the top")
print("  of its list, so the same 100 experiments find more of them.")
'''),

# =====================================================================
md(r"""# Part 2 — A model that predicts synergy

You now write the model yourself, then the loop that trains it.

## What the model receives, and what it gives

The model receives three things: a description of drug A, a description of
drug B, and a description of the cell line. It gives one number: the
probability that the pair is synergistic in that cell line.

The descriptions are already in the data:

- each drug has a **Morgan fingerprint**, a vector of 707 bits. Each bit says
  if one chemical pattern is present in the molecule. It describes the
  molecule, not its effect;
- each cell line has a **gene expression profile**, the activity of 908 marker
  genes. It describes the state of the cell.

## The shape of the network

```
fingerprint A (707) --> drug encoder --> hA (64) --+
                       (same weights)              +--> hA + hB (64) --+
fingerprint B (707) --> drug encoder --> hB (64) --+                   |
                                                                       +--> head --> 1 number
expression (908) -----> cell encoder -------------------> hC (32) -----+
```

Three blocks and one head. Each block is a small stack: a linear layer, a
ReLU, a dropout, a second linear layer, a ReLU.

| block | input | hidden | output |
|---|---|---|---|
| drug encoder | 707 | 256 | 64 |
| cell encoder | 908 | 128 | 32 |
| head | 64 + 32 = 96 | 64 | 1 |

Two points of design are worth more than the dimensions.

**The two drugs go through the same encoder.** There is no first drug and no
second drug. There are two drugs described in the same language. One encoder
with one set of weights therefore learns from both, with twice the examples.

**The two drug vectors are added.** Mixing A with B is the same experiment as
mixing B with A, so the model must answer the same in both cases. Addition
gives the same result either way. A concatenation does not.

The head takes the drug part and the cell part side by side, and returns one
number. That number is a **logit**: it runs from minus infinity to plus
infinity, and `sigmoid` turns it into a probability. The loss function below
applies the sigmoid itself, so the model must not.
"""),

code(r"""class SynergyMLP(nn.Module):
    # Predict the probability of synergy for one triplet (drug A, drug B, cell).

    def __init__(self, n_drug_feat, n_cell_feat, d_drug=64, d_cell=32,
                 use_drug=True, use_cell=True):
        super().__init__()
        self.use_drug, self.use_cell = use_drug, use_cell

        # TODO 2a - build the three blocks. Each one is an nn.Sequential.
        #
        # self.drug_encoder: nn.Linear(n_drug_feat, 256), nn.ReLU(),
        #                    nn.Dropout(0.1),
        #                    nn.Linear(256, d_drug), nn.ReLU()
        #
        # self.cell_encoder: the same shape, from n_cell_feat to d_cell,
        #                    with 128 in the middle.
        #
        # self.head:         nn.Linear(size, 64), nn.ReLU(), nn.Linear(64, 1)
        #                    `size` is already computed below. The head ends on
        #                    a Linear and NOT on a ReLU or a sigmoid, because it
        #                    must return a logit of any sign.
        self.drug_encoder = None   # TODO 2a
        self.cell_encoder = None   # TODO 2a

        size = (d_drug if use_drug else 0) + (d_cell if use_cell else 0)
        self.head = None           # TODO 2a

    def forward(self, drug_a, drug_b, cell):
        # TODO 2b - the forward pass.
        #   1. send drug_a through self.drug_encoder, call the result ha
        #   2. send drug_b through THE SAME encoder, call the result hb
        #   3. append ha + hb to parts
        # Keep the two `if` blocks: part 5 switches one description off.
        parts = []
        if self.use_drug:
            raise NotImplementedError("TODO 2b")
        if self.use_cell:
            parts.append(self.cell_encoder(cell))
        return self.head(torch.cat(parts, dim=-1))


def make_model(use_drug=True, use_cell=True):
    return SynergyMLP(data.n_drug_feat, data.n_cell_feat,
                      use_drug=use_drug, use_cell=use_cell)
""", r"""class SynergyMLP(nn.Module):
    # Predict the probability of synergy for one triplet (drug A, drug B, cell).

    def __init__(self, n_drug_feat, n_cell_feat, d_drug=64, d_cell=32,
                 use_drug=True, use_cell=True):
        super().__init__()
        self.use_drug, self.use_cell = use_drug, use_cell

        self.drug_encoder = nn.Sequential(
            nn.Linear(n_drug_feat, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, d_drug), nn.ReLU())

        self.cell_encoder = nn.Sequential(
            nn.Linear(n_cell_feat, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, d_cell), nn.ReLU())

        size = (d_drug if use_drug else 0) + (d_cell if use_cell else 0)
        self.head = nn.Sequential(
            nn.Linear(size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, drug_a, drug_b, cell):
        parts = []
        if self.use_drug:
            ha = self.drug_encoder(drug_a)
            hb = self.drug_encoder(drug_b)     # the same encoder, not a copy
            parts.append(ha + hb)
        if self.use_cell:
            parts.append(self.cell_encoder(cell))
        return self.head(torch.cat(parts, dim=-1))


def make_model(use_drug=True, use_cell=True):
    return SynergyMLP(data.n_drug_feat, data.n_cell_feat,
                      use_drug=use_drug, use_cell=use_cell)
"""),

md(r"""### Check the model before you train it

A model with a mistake in it still trains, still prints a loss that goes down,
and still gives a score. The mistake appears much later, or never. The cell
below takes one minute of machine time and removes that risk. It tests four
things:

1. the model runs on a batch and returns one number for each measurement;
2. after a sigmoid, those numbers are probabilities;
3. the drug encoder is **shared**: there is one set of weights, not two;
4. the model is **invariant**: swapping drug A and drug B changes nothing.

Point 4 is the one that catches the interesting mistake. Build the model with
`torch.cat([ha, hb])` instead of `ha + hb` and everything else still works.
"""),

code(r"""U.set_seed(0)
test_model = make_model()
batch = U.batch_tensors(data, np.arange(256))
drug_a, drug_b, cell, y = batch

logits = test_model(drug_a, drug_b, cell)
probabilities = torch.sigmoid(logits.squeeze(-1))
swapped = test_model(drug_b, drug_a, cell)        # the two drugs exchanged

n_params = sum(p.numel() for p in test_model.parameters())
shared = sum(p.numel() for p in test_model.drug_encoder.parameters())

print(f"1. output shape          {tuple(logits.shape)}"
      f"      expected (256, 1)")
print(f"2. probabilities between {probabilities.min():.3f} and "
      f"{probabilities.max():.3f}")
print(f"3. parameters            {n_params:,} in total, {shared:,} in the "
      f"drug encoder".replace(",", " "))
print(f"4. largest change after exchanging A and B: "
      f"{(logits - swapped).abs().max().item():.2e}")

assert logits.shape == (256, 1), "the model must return one number per row"
assert (probabilities >= 0).all() and (probabilities <= 1).all()
assert torch.allclose(logits, swapped, atol=1e-6), \
    "the model is not invariant: are you using the same encoder, and a sum?"
print("\nthe model is correct")
"""),

md(r"""## Training it

Now the loop. Training a network is five instructions, repeated on small
batches of examples:

1. **`optimizer.zero_grad()`** — erase the gradients of the previous batch.
   PyTorch adds gradients up, so without this they accumulate.
2. **forward** — run the model on the batch and get the logits.
3. **loss** — compare the logits with the labels.
4. **`loss.backward()`** — compute how each weight should move.
5. **`optimizer.step()`** — move the weights.

One pass over all the training measurements is one **epoch**. Write the inside
of the epoch in the next cell; the cell after it repeats your function over
many epochs and keeps the history.

Two details are already handled. `U.make_loss` builds the loss with a larger
weight on the positive examples, because they are rare. `U.batch_tensors`
turns a list of row numbers into the three input tensors and the labels, so
you do not have to deal with the indexing.
"""),

code(r"""def train_one_epoch(model, data, idx, optimizer, loss_fn, batch_size=256,
                    rng=None):
    # Run one pass over the measurements `idx`, and return the average loss.
    #
    # TODO 2c - fill in the five steps inside the loop.
    #   The batch tensors come from U.batch_tensors(data, batch_rows).
    #   The model returns logits of shape (n, 1); the loss wants shape (n),
    #   so use logits.squeeze(-1).
    #   Add float(loss.item()) to `total` so that the average works.
    rng = rng or np.random.default_rng(0)
    order = rng.permutation(idx)
    model.train()
    total, n_batches = 0.0, 0

    for start in range(0, len(order), batch_size):
        batch_rows = order[start:start + batch_size]
        drug_a, drug_b, cell, y = U.batch_tensors(data, batch_rows)

        raise NotImplementedError("TODO 2c")

        total += float(loss.item())
        n_batches += 1

    return total / max(n_batches, 1)
""", r"""def train_one_epoch(model, data, idx, optimizer, loss_fn, batch_size=256,
                    rng=None):
    # Run one pass over the measurements `idx`, and return the average loss.
    rng = rng or np.random.default_rng(0)
    order = rng.permutation(idx)
    model.train()
    total, n_batches = 0.0, 0

    for start in range(0, len(order), batch_size):
        batch_rows = order[start:start + batch_size]
        drug_a, drug_b, cell, y = U.batch_tensors(data, batch_rows)

        optimizer.zero_grad()                       # 1. clear the gradients
        logits = model(drug_a, drug_b, cell)        # 2. forward
        loss = loss_fn(logits.squeeze(-1), y)       # 3. compare
        loss.backward()                             # 4. gradients
        optimizer.step()                            # 5. move the weights

        total += float(loss.item())
        n_batches += 1

    return total / max(n_batches, 1)
"""),

md(r"""The data has three parts, not two. The **training** set moves the weights.
The **validation** set measures the quality after each epoch, and decides when
to stop. The **test** set gives the final number, once, at the end. A test set
that takes part in any decision stops being a test set.

The next cell runs your loop. It takes about a minute.
"""),

code(r"""train_idx, test_idx = U.split_random(data, frac_test=0.2, seed=0)
val_idx = train_idx[:1500]          # to follow the quality after each epoch
fit_idx = train_idx[1500:]
print(f"training {len(fit_idx)} · validation {len(val_idx)} · "
      f"test {len(test_idx)}\n")

U.set_seed(0)
model = make_model()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = U.make_loss(data, fit_idx)
rng = np.random.default_rng(0)

history = {"epoch": [], "train_loss": [], "val_loss": [],
           "train_pr_auc": [], "val_pr_auc": []}
best, best_state, waited = -np.inf, None, 0
t0 = time.time()

for epoch in range(EPOCHS):
    train_loss = train_one_epoch(model, data, fit_idx, optimizer, loss_fn,
                                 rng=rng)

    model.eval()                     # dropout off while we measure
    val_pred = U.predict(model, data, val_idx)
    val_pr = U.pr_auc(data.y[val_idx], val_pred)
    with torch.no_grad():
        a, b, c, y = U.batch_tensors(data, val_idx)
        val_loss = float(loss_fn(model(a, b, c).squeeze(-1), y).item())

    history["epoch"].append(epoch + 1)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_pr_auc"].append(
        U.pr_auc(data.y[fit_idx[:3000]], U.predict(model, data, fit_idx[:3000])))
    history["val_pr_auc"].append(val_pr)
    print(f"  epoch {epoch + 1:3d} · train loss {train_loss:.4f} "
          f"· validation loss {val_loss:.4f} · validation PR-AUC {val_pr:.3f}")

    if val_pr > best + 1e-4:                      # early stopping
        best, waited = val_pr, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        waited += 1
        if waited >= 6:
            print(f"  no progress for 6 epochs, stop")
            break

model.load_state_dict(best_state)
model.history = history
print(f"\ntrained in {time.time() - t0:.0f} s · best validation PR-AUC {best:.3f}")
"""),

code(r"""U.plot_training(model)
plt.tight_layout(); plt.show()
"""),

md(r"""Read the left panel first. It is the usual picture of a training run.

**The training loss goes down, and the validation loss follows — then stops.**
While the two curves fall together, the model learns something that is true
in general. When the validation loss flattens and starts to rise while the
training loss keeps falling, the model is learning details that exist only in
the training set. This is **overfitting**. The vertical dotted line marks the
epoch that the loop kept.

The right panel tells the same story with the PR-AUC, which is the measure
that this lab uses to decide. The loss counts every example, and 96.5% of the
examples are negative, so the loss is dominated by the easy ones. The PR-AUC
looks only at the rare class. The two panels usually agree on when to stop,
but not always, and that is why the early stopping uses the PR-AUC.

*Question: the loop keeps the weights of the best epoch, not the last ones.
What would you measure if you kept the last ones instead?*

Now measure the model on the test set. The model has never seen it.
"""),

code(r"""p_test = U.predict(model, data, test_idx)
y_test = data.y[test_idx]
score = U.pr_auc(y_test, p_test)

print(f"PR-AUC on the test set : {score:.3f}")
print(f"PR-AUC of a random order : {no_skill:.3f}")
print(f"the model is {score / no_skill:.0f} times better than no model")

U.plot_pr_curve(y_test, p_test)
plt.tight_layout(); plt.show()
"""),

md(r"""The curve shows the compromise directly. On the left, the model selects very
few pairs and is often right. On the right, it selects everything and its
precision falls back to the rate of the data set, the dashed line. The PR-AUC
is the area below this curve.
"""),

md(r'''## What does this number mean in the laboratory?

A PR-AUC is an average over all the possible list lengths. A biologist does not
work like that. The biologist has a fixed budget: one week of work, so maybe
100 experiments. The useful question is therefore:

> Of the k pairs at the top of the list of the model, how many are really
> synergistic?

This is the **precision at rank k**. Write it in the next cell.
'''),

code(r'''def top_k_precision(y_true, y_pred, k):
    # Give the fraction of real synergistic pairs in the k best predictions.
    #
    # TODO 3 — Write two lines.
    #   1. find the indices of the k largest values of y_pred.
    #      np.argsort sorts in increasing order, so sort -y_pred.
    #   2. return the mean of y_true at these indices.
    raise NotImplementedError("TODO 3")
''', r'''def top_k_precision(y_true, y_pred, k):
    # Give the fraction of real synergistic pairs in the k best predictions.
    top = np.argsort(-y_pred)[:k]
    return float(np.mean(y_true[top]))
'''),

code(r'''print(f"fraction of synergistic pairs in the test set : {y_test.mean():.1%}\n")
for k in (20, 50, 100, 200):
    prec = top_k_precision(y_test, p_test, k)
    print(f"  k = {k:4d} · precision = {prec:5.1%} · "
          f"{prec / y_test.mean():.1f} times better than random")

print("\nThe ten pairs that the model recommends first:")
top = np.argsort(-p_test)[:10]
display(pd.DataFrame({
    "drug A": data.table.drug_a.to_numpy()[test_idx][top],
    "drug B": data.table.drug_b.to_numpy()[test_idx][top],
    "cell line": data.table.cell_line.to_numpy()[test_idx][top],
    "p(synergy)": p_test[top].round(3),
    "synergistic?": np.where(y_test[top] > 0, "yes", "no"),
}))
'''),

md(r'''*Question: the precision goes down when k goes up. Why is this always true?
What does it mean for a platform that measures 900 pairs at the same time
instead of 100?*

Keep this question. Part 4 comes back to it.
'''),

# =====================================================================
md(r'''# Part 3 — How well does the model generalize?

Part 2 used a random split. A random split puts measurements of the **same**
drugs and the **same** cell lines in the training set and in the test set.
Only the combination changes.

This is not the real situation. A laboratory usually wants to know if a **new**
drug is synergistic, or how a known pair behaves on a **new** cell line. The
model must then work outside what it has seen.

Four scenarios, from the easiest to the most difficult:

| Scenario | What leaves the training set | Real situation |
|---|---|---|
| new pair | the combination, on all the cell lines | test a new combination of known drugs |
| new cell line | all the measurements of one cell line | move to a new cell model |
| new tissue | all the cell lines of one tissue | move to another type of cancer |
| new drug | all the measurements with that drug | evaluate a drug that is new to you |

The article measures the same four scenarios, on the same data, with the same
kind of network. Its results are the reference for your run:

| scenario | PR-AUC in the article |
|---|---|
| new pair | 0.59 ± 0.20 |
| new cell line | 0.51 ± 0.17 |
| new tissue | 0.38 ± 0.07 |
| new drug | 0.37 ± 0.23 |

Look at the standard deviations. They are as large as the differences between
the scenarios. The authors used between 20 and 50 folds to show these
differences. You will use three folds, because of the time. Your error bars
will be large.

*Question before you start: in what order do you expect the four results? And
what do you need to be sure that two scenarios are really different?*

The next cell trains several models. It takes some minutes.
'''),

code(r'''# One helper, then one cell for each scenario, so that nothing runs for
# minutes without telling you where it is.
#
# Each fold removes one single drug, cell line or tissue, as in the article.
# For the pairs, each fold removes 20% of the combinations.
results = {}


def run_scenario(name, make_folds, n_folds=N_FOLDS):
    rng = np.random.default_rng(0)
    t0, scores = time.time(), []
    for i, (train_idx_s, test_idx_s) in enumerate(
            make_folds(data, n_folds=n_folds, seed=0)):
        train_idx_s = rng.permutation(train_idx_s)   # validation must be random
        U.set_seed(i)
        m = U.train_model(make_model(), data, train_idx_s[1000:],
                          val_idx=train_idx_s[:1000], epochs=EPOCHS_FAST)
        scores.append(U.pr_auc(data.y[test_idx_s],
                               U.predict(m, data, test_idx_s)))
        print(f"   fold {i + 1} · PR-AUC = {scores[-1]:.3f} "
              f"· {len(test_idx_s)} test measurements")
    results[name] = scores
    print(f"{name} · PR-AUC = {np.mean(scores):.3f} "
          f"(+/- {np.std(scores):.3f}) · {time.time() - t0:.0f} s\n")
    return scores
'''),

md(r'''Run the four cells below one after the other. Each one trains `N_FOLDS`
models and takes under a minute on a normal laptop. You can stop after any of
them and still draw the figure, with the scenarios that are done.
'''),

code(r'''run_scenario("new pair", U.folds_leave_pair_out)
'''),

code(r'''run_scenario("new cell line", U.folds_leave_cell_out)
'''),

code(r'''run_scenario("new tissue", U.folds_leave_tissue_out,
             n_folds=min(N_FOLDS, 6))     # there are only 6 tissues
'''),

code(r'''run_scenario("new drug", U.folds_leave_drug_out)
'''),

code(r'''article = {"new pair": 0.59, "new cell line": 0.51,
           "new tissue": 0.38, "new drug": 0.37}

U.plot_scores(results, baseline=no_skill, reference=article)
plt.tight_layout(); plt.show()

print(f"for comparison, the random split of part 2 gave {score:.3f}")
'''),

md(r'''## What to keep from this part

**All the scenarios stay far above a random order.** Even on a drug that it has
never seen, the model finds real information.

**All the scenarios stay far below the random split of part 2.** The score of
a model on a random split is therefore too optimistic. It does not tell you
what the model does in the real situation, where you ask about something that
the model has not seen. This is true far outside this lab: the way that you
split the data decides what the score means.

**A new drug is more difficult than a new cell line.** This is the main result
of the article, and the most useful one in practice.

The reason is in the descriptions, not in the number of drugs. The authors
checked this: they repeated the test with the same number of drugs and cell
lines, and found the same difference.

Two cell lines of the same tissue have almost the same dependencies, and the
gene expression profile shows them. The model can therefore interpolate
between cell contexts. But a very small change in a molecule can change its
target completely. Thalidomide and lenalidomide differ by one amino group in
the place of one oxygen atom, and they act on different mechanisms. The
fingerprint sees a small difference where the biology has a large one.

*Question: you have a model that is trained on a public database. You want to
screen the chemical library of your laboratory. No molecule of your library is
in the public database. What do you expect?*

This limit is the reason for part 4. No model generalizes outside what it has
seen. But nothing forces you to train the model one single time, before you
start the experiments.
'''),

# =====================================================================
md(r'''# Part 4 — Let the model choose the experiments

Active learning changes the order of the work. You do not train one model on
all the available data and then use it. You alternate:

```
   measure some pairs at random
             |
             v
   +--> train on everything that is measured
   |         |
   |         v
   |    sort the pairs that are not yet measured
   |         |
   |         v
   +--- measure k of them, and add the results
```

To sort the pairs, a prediction is not enough. You also need to know **how
sure the model is**. For this, you train several copies of the same network.
Each copy starts from different random weights. This is an **ensemble**.
Where the copies agree, the prediction is reliable. Where they disagree, the
model does not know.

For each pair that is not yet measured, you therefore get two numbers: the
mean prediction `S`, and the standard deviation `sigma(S)`.

This gives three ways to choose the next batch:

- **exploitation** — take the largest `S`. You look for the synergistic pairs
  that the model already sees.
- **exploration** — take the largest `sigma(S)`. You look for the measurements
  that give the most new information.
- **hybrid** — mix the two. You explore first, when the model is still bad.
  You exploit after, when the model has become reliable.

*Question: which one do you expect to be the best? The answer depends on the
moment in the campaign.*
'''),

code(r'''def acquisition_exploitation(mean, std, k, rng):
    # Take the k pairs with the largest predicted probability.
    # TODO 4a
    raise NotImplementedError("TODO 4a")


def acquisition_exploration(mean, std, k, rng):
    # Take the k pairs where the ensemble disagrees the most.
    # TODO 4b
    raise NotImplementedError("TODO 4b")


def acquisition_hybrid(mean, std, k, rng, alpha=0.5):
    # Mix the two criteria.
    # The two criteria do not have the same scale. You must put them on a
    # comparable scale before you add them.
    #
    # TODO 4c — divide mean by its maximum, divide std by its maximum, then
    # sort on alpha * mean + (1 - alpha) * std.
    raise NotImplementedError("TODO 4c")
''', r'''def acquisition_exploitation(mean, std, k, rng):
    # Take the k pairs with the largest predicted probability.
    return np.argsort(-mean)[:k]


def acquisition_exploration(mean, std, k, rng):
    # Take the k pairs where the ensemble disagrees the most.
    return np.argsort(-std)[:k]


def acquisition_hybrid(mean, std, k, rng, alpha=0.5):
    # Mix the two criteria, after a change of scale.
    m = mean / (mean.max() + 1e-12)
    s = std / (std.max() + 1e-12)
    return np.argsort(-(alpha * m + (1 - alpha) * s))[:k]
'''),

md(r'''The simulation uses five cell lines only. A real platform works in the same
way, because an incubator holds a small number of cell lines at the same time.

The simulation is possible because somebody already measured all these pairs.
You can therefore hide the results, and show each one only at the moment when
the strategy selects it. In some minutes, you repeat a campaign that needed
months of robot time.
'''),

code(r'''pool = U.cells_subset(data, n_cells=5, seed=0)
n_syn = int(data.y[pool].sum())
budget = AL_INIT + AL_ROUNDS * AL_K
print(f"pool : {len(pool)} pairs, {n_syn} of them synergistic "
      f"({n_syn / len(pool):.1%})")
print(f"budget : {AL_INIT} + {AL_ROUNDS} x {AL_K} = {budget} measurements "
      f"({budget / len(pool):.0%} of the pool)\n")

strategies = {"random":       U.acquisition_random,
              "exploitation": acquisition_exploitation,
              "exploration":  acquisition_exploration,
              "hybrid":       acquisition_hybrid}

campaigns = {}
for name, acq in strategies.items():
    print(f"strategy: {name}")
    t0 = time.time()
    campaigns[name] = U.run_campaign(
        data, acq, model_factory=make_model, pool_idx=pool,
        n_init=AL_INIT, k=AL_K, n_rounds=AL_ROUNDS, n_models=AL_MODELS,
        seed=1, epochs=EPOCHS_FAST, verbose=True)
    print(f"  [{time.time() - t0:.0f} s]\n")
'''),

code(r'''U.plot_campaigns(campaigns)
plt.tight_layout(); plt.show()

print("synergistic pairs found at the end of the budget:")
for name, h in campaigns.items():
    print(f"  {name:13s} {h['n_found'][-1]:3d} / {h['total_synergies']} "
          f"({h['n_found'][-1] / h['total_synergies']:.0%})")
'''),

md(r'''The difference with the random strategy is the main result of the article. A
small part of the complete experiment plan is enough to find most of the
synergistic pairs.

You probably see that **exploration and exploitation give almost the same
result**. This is not an accident. The authors explain it: when the positive
examples are very rare, the pairs with a high predicted synergy are also the
pairs where the models disagree the most. The two criteria therefore select
almost the same pairs. The difference appears only at the start of the
campaign, when the model is too bad for exploitation to work. This is the
reason for the hybrid strategy.

## The size of the batch

Now come back to the question of part 2. The total budget is fixed. Is it
better to measure many pairs at the same time, or few pairs more often?

The platform answer is: as many as possible each time, because throughput is
what counts. The active learning answer is the opposite. Each result that you
reveal makes the model better, and therefore makes the next selection better.
A large batch is selected by a model that has not yet learned from the first
results of that same batch.

*Which answer is correct? The next cell keeps the budget constant and changes
the size of the batch.*
'''),

code(r'''batches = {}
for k in (50, 100, 200):
    n_rounds = (budget - AL_INIT) // k
    print(f"batch of {k} · {n_rounds} rounds")
    batches[f"k = {k}"] = U.run_campaign(
        data, acquisition_hybrid, model_factory=make_model, pool_idx=pool,
        n_init=AL_INIT, k=k, n_rounds=n_rounds, n_models=AL_MODELS,
        seed=1, epochs=EPOCHS_FAST, verbose=False)
    h = batches[f"k = {k}"]
    print(f"  {h['n_measured'][-1]} measurements -> {h['n_found'][-1]} "
          f"synergistic pairs ({h['n_found'][-1] / h['total_synergies']:.0%})\n")

U.plot_campaigns(batches)
plt.tight_layout(); plt.show()
'''),

# =====================================================================
md(r'''# Part 5 — Bonus: which representation is important?

Do this part if you have time, or at home.

The model uses two descriptions: a fingerprint for the drug, and a gene
expression profile for the cell line. Part 1 showed that the cell line has a
large effect on synergy. Now measure the effect of each description on the
quality of the model.

The data contains six different drug representations and two cell
representations. All of them come from the repository of the article.

| drug representation | size | what it is |
|---|---|---|
| `onehot` | 38 | only the identity of the drug, no chemistry |
| `maccs` | 142 | 142 standard chemical questions, yes or no |
| `morgan` | 707 | the chemical patterns around each atom |
| `rdkit` | 1021 | the paths in the molecular graph |
| `map4` | 1024 | patterns and distances between atoms |
| `chembert` | 383 | a vector from a neural network that was trained on many molecules |

| cell representation | size | what it is |
|---|---|---|
| `onehot` | 29 | only the identity of the cell line |
| `expression` | 908 | the activity of 908 marker genes |

The `onehot` representations are the interesting control. They contain no
information about the chemistry or the biology. They only say which drug and
which cell line it is. A model that uses them can only learn by memory.

*Question before you start: which representation do you expect to win?*
'''),

code(r'''# Ablation 1: remove one description, or the other.
ablations = {}
for name, kw in [("drugs + cells", dict()),
                 ("cells only", dict(use_drug=False)),
                 ("drugs only", dict(use_cell=False))]:
    U.set_seed(0)
    m = U.train_model(make_model(**kw), data, fit_idx, val_idx=val_idx,
                      epochs=EPOCHS_FAST)
    ablations[name] = [U.pr_auc(data.y[test_idx], U.predict(m, data, test_idx))]
    print(f"  {name:15s} PR-AUC = {ablations[name][0]:.3f}")

U.plot_scores(ablations, baseline=no_skill)
plt.tight_layout(); plt.show()
'''),

code(r'''# Ablation 2: change the drug representation. This takes some minutes.
by_drug_rep = {}
for rep in U.DRUG_FEATURES:
    d = U.load_data("data", drug_features=rep)
    U.set_seed(0)
    m = U.train_model(
        SynergyMLP(d.n_drug_feat, d.n_cell_feat), d, fit_idx,
        val_idx=val_idx, epochs=EPOCHS_FAST)
    by_drug_rep[rep] = [U.pr_auc(d.y[test_idx], U.predict(m, d, test_idx))]
    print(f"  {rep:9s} ({d.n_drug_feat:4d} values) PR-AUC = {by_drug_rep[rep][0]:.3f}")

U.plot_scores(by_drug_rep, baseline=no_skill)
plt.tight_layout(); plt.show()
'''),

code(r'''# Ablation 3: change the cell representation.
by_cell_rep = {}
for rep in U.CELL_FEATURES:
    d = U.load_data("data", cell_features=rep)
    U.set_seed(0)
    m = U.train_model(
        SynergyMLP(d.n_drug_feat, d.n_cell_feat), d, fit_idx,
        val_idx=val_idx, epochs=EPOCHS_FAST)
    by_cell_rep[rep] = [U.pr_auc(d.y[test_idx], U.predict(m, d, test_idx))]
    print(f"  {rep:11s} ({d.n_cell_feat:4d} values) PR-AUC = {by_cell_rep[rep][0]:.3f}")

U.plot_scores(by_cell_rep, baseline=no_skill)
plt.tight_layout(); plt.show()
'''),

md(r'''The article does the same test, with more repetitions. Its conclusion has two
parts.

**The drug representation has a small effect.** The authors compared five
representations, from simple fingerprints to vectors that come from a network
trained on large chemical databases. No representation was clearly better than
the others. More chemistry in the description did not give a better model.

**The cell representation has a large effect.** The gene expression profile
improved the result for every size of training set.

The explanation is biological. A molecule has no effect by itself. It has an
effect on a cell. The pathways that it perturbs, and the question whether the
cell depends on those pathways, change from one cell type to another.

*Question: the authors conclude that a better molecular description is not the
way to improve the model. What is the way, in your opinion?*
'''),

# =====================================================================
md(r'''# What to remember

**About the problem.** Synergy is not a property of a pair of drugs. It is a
property of a pair of drugs in a cell context. The gene expression profile is
therefore necessary. A better chemical description adds almost nothing.

**About the measurement.** When one class is rare, accuracy has no meaning.
Use the PR-AUC, and always compare it with the value of a random order. Then
translate the number into the quantity that the laboratory understands: the
precision at rank k.

**About generalization.** The way that you split the data decides what the
score means. A random split gives a score that is too optimistic. The model
moves to a new cell line without large difficulty. It does not move to a new
drug.

**About the method.** The model does not generalize outside what it has seen.
The answer is therefore not to improve the model again and again before the
experiments. The answer is to put the model inside the experimental loop. The
model is then not a predictor. It is a planner of experiments.

# Sources

Data and results: S. Wang, A. Allauzen, P. Nghe, V. Opuu, *A guide for active
learning in synergistic drug discovery*, Scientific Reports 15:3484 (2025).
doi:10.1038/s41598-025-85600-3

Code of the article: github.com/LBiophyEvo/DrugSynergy

The screening campaign: J. O'Neil et al., *An unbiased oncology compound
screen to identify novel combination strategies*, Molecular Cancer
Therapeutics 15:1155 (2016). The scores come from DrugComb, and the gene
expression profiles from GDSC. See `data/README.md`.
'''),
]


def make_bundle():
    """Pack td_utils.py and the data folder into lab_files.zip.

    This is what a student uploads to Colab when there is no repository to
    clone. The notebook stays small; the data travels beside it.
    """
    import os
    import zipfile

    path = ROOT / "lab_files.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(ROOT / "td_utils.py", "td_utils.py")
        for name in sorted(os.listdir(ROOT / "data")):
            if name.endswith((".csv", ".npz", ".md")):
                z.write(ROOT / "data" / name, f"data/{name}")
    return path


def to_nb(cells, solution=False):
    out = []
    for c in cells:
        src = c["src"]
        if c["kind"] == "code" and solution and c.get("solution"):
            src = c["solution"]
        cell = {"cell_type": "markdown" if c["kind"] == "md" else "code",
                "metadata": {},
                "source": src.rstrip("\n").split("\n")}
        cell["source"] = [l + "\n" for l in cell["source"][:-1]] + [cell["source"][-1]]
        if c["kind"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        out.append(cell)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    for name, sol in [("TD_synergies.ipynb", False),
                      ("TD_synergies_corrige.ipynb", True)]:
        nb = to_nb(CELLS, solution=sol)
        (ROOT / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
        print(f"{name}: {len(nb['cells'])} cells ({n_code} code)")

    path = make_bundle()
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB "
          f"(td_utils.py and the data, for Colab without a repository)")


if __name__ == "__main__":
    main()
