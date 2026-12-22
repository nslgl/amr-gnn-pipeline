# Leakage-controlled evaluation of genome-based antimicrobial resistance prediction

Code, frozen fold assignments and result tables for the manuscript
*"Do learned models really outperform resistance catalogues? A leakage-controlled
evaluation of genome-based antimicrobial resistance prediction"* (title may change).

The study compares learned models (L2 logistic regression, histogram gradient boosting)
with catalogue-based rules (AMRFinderPlus, TB-Profiler) on 11 antibiotic-species pairs
(*E. coli*, *K. pneumoniae*) plus *M. tuberculosis* ethambutol as a control, under random,
sequence-type, project, country, method and temporal splits, with metadata-only baselines,
a mechanism ablation and a stratified analysis of label provenance.

## Contents

| Path | What it is |
|---|---|
| `scripts/` | The pipeline (see order below) |
| `data/metadata.csv`, `data/manifest.csv` | Harmonised BV-BRC phenotype and genome metadata, and the list of genome identifiers (genomes themselves are **not** included; download them from BV-BRC with these IDs) |
| `data/screen_rule.csv` | Catalogue screen (pi_p, failure type, lineage AUROC) behind Table 5 and Supplementary Table S2 |
| `pairs/<pair>/protocol.json`, `folds.csv`, `versions.json` | Frozen fold assignments, protocol record and tool versions for each pair |
| `results/` | Per-fold results and summary tables behind all tables and figures |
| `figures/` | Figure code (`make_figs.py`) and the figures |

## Pipeline order

```
01_fetch_bvbrc_amr.py   phenotypes from BV-BRC (laboratory evidence only)
02_inventory.py         species x antibiotic counts
02b_screen_rule.py      catalogue screen (target pair selection, failure types)
02c_standards.py        testing-standard analysis
03_fetch_genomes.py     genome download
04_build_features.py    AMRFinderPlus / TB-Profiler, protein families, 10-mers, QC
06_split.py             frozen folds (random, ST, project, country, method, time)
07_baselines.py         rules, learned models, metadata baselines
09_attribution.py       mechanism ablation
10_stratified_eval.py   label-provenance strata
collect_results.py      collect result tables
```

Feature extraction with AMRFinderPlus 4.2.7 (database 2026-10-29.1) and TB-Profiler 6.7.0 was run on
Kaggle; all other steps ran on a workstation (Python 3.9.21, scikit-learn 1.6.1; see `requirements.txt`).

## Reproducing

```
pip install -r requirements.txt
python scripts/07_baselines.py --pair <pair>      # needs genomes + features
python figures/make_figs.py <output dir>          # needs results/*.csv
```

The pipeline refuses to redraw folds without an explicit override, so the released
folds are the ones used for all reported numbers.

## Data sources and licence

Phenotypes and genomes come from the Bacterial and Viral Bioinformatics Resource
Center (BV-BRC, https://www.bv-brc.org). Code is released under the MIT licence;
please follow the BV-BRC terms for the data.

## Citation

See `CITATION.cff`. Archived release: [Zenodo DOI after release].
