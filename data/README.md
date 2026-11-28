# The data of the lab

This is the **real experimental data** of the article, as the authors publish
it in their repository
[LBiophyEvo/DrugSynergy](https://github.com/LBiophyEvo/DrugSynergy)
(folder `data/oneil`), converted here to a format with no dependency.

The source is the screening campaign of O'Neil et al. (*Mol. Cancer Ther.*
15:1155, 2016), as aggregated by [DrugComb](https://drugcomb.org), crossed
with the expression profiles of [GDSC](https://www.cancerrxgene.org).

| | |
|---|---|
| measurements | 15 117 |
| drugs | 38, of which 22 are FDA-approved |
| different pairs | 583, each tested on every cell line |
| cell lines | 29, from 6 tissues |
| synergistic combinations | 537, that is 3.55% |
| gene expression | 908 landmark genes (LINCS project) |

The synergy score is the Loewe score that DrugComb calculates. A combination
is synergistic above 10, the threshold that the article uses. Each measurement
summarises a grid of concentrations in replicate: a robotic platform produced
the original campaign, in 1536-well plates, with a 4 x 4 matrix of
concentrations for each pair and four replicates.

## Drug representations

The data holds the six representations that the authors provide. The lab uses
`morgan` by default, and part 5 compares them.

| name | size | what it is |
|---|---|---|
| `onehot` | 38 | only the identity of the drug, no chemistry |
| `maccs` | 142 | 142 standard structural questions, yes or no |
| `morgan` | 707 | circular fingerprint, the patterns around each atom |
| `rdkit` | 1021 | paths in the molecular graph |
| `map4` | 1024 | atom pairs and the distance between them |
| `chembert` | 383 | embedding from ChemBERTa-2, trained on large chemical databases |

The Morgan fingerprints hold 707 bits and not 1024: the bits that are constant
over the 38 drugs were removed, because they carry nothing.

Two cell line representations are available: `expression` (908 genes) and
`onehot` (29 values, the identity only).

## File format

This is the format that `td_utils.load_data` expects.

**`measurements.csv`** — one row for each measured combination.

| column | type | content |
|---|---|---|
| `drug_a`, `drug_b` | text | names of the two drugs |
| `cell_line` | text | name of the cell line |
| `synergy_score` | float | Loewe score |
| `is_synergy` | 0/1 | `synergy_score > 10` |

The order of the two drugs is normalised (`drug_a < drug_b`), so that one pair
does not count as two different pairs in the splits.

**`drug_features.npz`** — `drug` (38,) text, then one array (38, n) for each
representation in the table above.

**`cell_features.npz`** — `cell_line` (29,) text, `tissue` (29,) text,
`expression` (29, 908) float, `onehot` (29, 29) float.

**`drugs.csv`**, **`cell_lines.csv`** — names, SMILES and tissues, to read
with your own eyes.

## Regenerate the data

```bash
git clone https://github.com/LBiophyEvo/DrugSynergy.git
python3 tools/prepare_data.py DrugSynergy
python3 tools/check_dataset.py     # checks the order of magnitude of the scenarios
```

The source files use the Feather v2 format and pickled PyTorch tensors.
`tools/prepare_data.py` reads them with the pure Python readers in `tools/`
(`ipc.py` for Arrow, `torch_pickle.py` for the tensors), so that neither
`pyarrow` nor `torch` is necessary. With `pyarrow` installed,
`pandas.read_feather` does the same in one line.

The authors' repository also holds material that this lab does not use, and
that can extend it: the Bliss scores instead of the Loewe scores, the ALMANAC
data set (263 857 measurements), and the official splits of the article in
`data/splits/oneil`.

## Reuse

The data comes from DrugComb and from GDSC, and is redistributed here as it is
in the authors' public repository. Check the reuse conditions of these two
databases before any distribution wider than teaching.
