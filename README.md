# Foreign residents and fiscal indicators across Swiss communes

Advanced Data Analytics, HEC Lausanne, autumn 2026. Author: Marc Boustany.

**The question.** Across the 2,115 Swiss communes (2022), is a higher share of foreign residents associated with higher or lower federal income tax per resident and social assistance (SA) rate, once size, age, density, jobs, commune type, language and canton are controlled for? And does it matter *which* foreigners (permit type, nationality group)? I start with OLS, then check whether flexible machine-learning models find shapes OLS misses, group communes into types with PCA and clustering, and finally test the results on later years and on a 2011-2022 panel. Everything is an association between communes, not a causal effect, and the outcomes are fiscal indicators, not a fiscal balance.

## Presentation
Video recording (about 13 minutes): https://youtu.be/byq2B6exMQ4

## Install
Python 3.12 (tested in the course's Nuvolos workspace).
```bash
pip install -r requirements.txt
```
`run_all.py` also does this by itself if a package is missing or has another version.

## Run
One command from the repository folder runs everything, from the raw data to every table and figure (about 75 minutes on a laptop, about 30 without the tuning and gaussian_process notebooks, which can be switched off at the top of `run_all.py`):
```bash
python run_all.py
```
The steps run in this order, because each one reads what the one before saved. Each notebook runs top to bottom in a fresh kernel and is saved with its outputs. Every step can also be run on its own:

| Step | File | What it does / produces | Time |
|---|---|---|---|
| 1 | `python code/geo_features.py` | position of each commune and distance to the border (`data/processed/commune_geo.csv`), simplified shapes for the maps (`data/processed/commune_shapes.gpkg`) | ~2 min |
| 2 | `python code/clean_merge.py` | the 2022 dataset: harmonises commune numbers, merges all sources, builds the variables (`data/processed/communes_2022.csv`, 2,115 communes × 63 columns) | < 1 min |
| 2b | `python code/other_years.py` | tax 2023 and SA 2023-2024 for the out-of-time test (`outcomes_later_years.csv`), and the panel 2011-2022 (`panel_2011_2022.csv`, 2,115 communes × 12 years) | ~15 s |
| 3 | `notebooks/descriptive_stats.ipynb` | first look: distributions, correlations, dot maps and real-shape maps, permit and nationality mix → `Results/descriptive/` | < 1 min |
| 4 | `notebooks/regression_ols.ipynb` | OLS M1-M4 with canton fixed effects and clustered SEs, curves and urban/rural slopes, permits and nationality groups, diagnostics and residual map with Moran's I, Lasso/Ridge, robustness (wild bootstrap, Oster bounds, tax at source) → `Results/regressions/` | ~1 min |
| 4b | `notebooks/specification_curve.ipynb` | the two key results under every reasonable combination of controls, sample, weights and outcome → `Results/specification_curve/` | < 1 min |
| 4c | `notebooks/missing_sa.ipynb` | which communes hide their SA rate (logit, forest, boosting, plus k-NN and naive Bayes as baselines, confusion matrix), and the SA result reweighted with inverse probability weights → `Results/missing_sa/` | < 1 min |
| 5 | `notebooks/machine_learning.ipynb` | tree, forest, boosting, Gaussian process and neural network vs OLS on random and canton folds, permutation importance, partial dependence, location, double ML → `Results/ml/` | ~12 min |
| 5b | `notebooks/tuning.ipynb` | every tuning option tried (number of trees, full grids, narrow vs wide search, canton-fold tuning) → `Results/tuning/` | ~25 min |
| 5c | `notebooks/gaussian_process.ipynb` | four kernels, learned length-scales, coverage of the prediction intervals, GP curve with its band → `Results/gaussian_process/` | ~25 min |
| 6 | `notebooks/clustering.ipynb` | PCA, four commune types, slope within each type, nationality mix of each type, checks on the types (purity, Dunn/BetaCV, soft assignment) → `Results/clustering/` | < 1 min |
| 7 | `notebooks/over_time.ipynb` | Part A: the 2022 results with 2023-2024 outcomes → `Results/out_of_time/`; Part B: panel 2011-2022 with commune and canton × year fixed effects (pyfixest) → `Results/panel/` | ~3 min |

`Results/` is created by the code and holds every table (CSV and LaTeX) and figure, including those in the paper. Shared functions (loading the samples, labels, colours, clustered regressions) are in `code/helpers.py`. No GPU needed.

## Data
The main data refer to 2022, at commune level, on the commune list of 6 April 2025. Files for 2023–2025 are used only for an out-of-time test of the 2022 results; files for 2011–2021 only for the panel (Part B of notebook over_time).

| File in `data/raw/` | Source | Licence / use |
|---|---|---|
| `population_2022.csv`, `social_assistance_2022.csv`, `jobs_2022.csv`, `nationality_2022.csv` (German and French nationals, % of foreign residents), `housing_residents_2022.csv` (residents of single-family houses, %) | Swiss Federal Statistical Office (FSO), Map Explorer / Statistical Atlas | OPEN-BY-ASK: non-commercial use, source must be cited |
| `social_assistance_2023.csv`, `_2024.csv`, `_2025.csv`, `population_2023.csv`, `foreigners_2023.csv`, `foreigners_2024.csv` (out-of-time test and changes within communes); `social_assistance_2022_check.csv` (2022 re-downloaded in 2026, to check for revisions) | FSO, Map Explorer | OPEN-BY-ASK: non-commercial use, source must be cited |
| `statistik-dbst-np-mit-belastung-2023.xlsx`, `statistik-dbst-np-mit-und-ohne-belastung-2023.xlsx` (out-of-time test) | ESTV, federal direct tax, key figures for individuals, tax period 2023 (published 5 November 2026) | reproduction allowed with source ("© ESTV") |
| `statistik-dbst-np-kennzahlen-mit-2022.xlsx`, `statistik-dbst-np-kennzahlen-ohne-2022.xlsx` | Federal Tax Administration (ESTV), federal direct tax, key figures for individuals, tax period 2022 (payers only / all filers): main source for tax and taxpayers | reproduction allowed with source ("© ESTV") |
| `tax_burden_2022_single_100k.xlsx`, `tax_burden_2022_single_200k.xlsx` | ESTV tax calculator, tax burden statistics 2022 (income tax, single, no children, no church tax, gross income CHF 100,000 / 200,000, all communes); exported from swisstaxcalculator.estv.admin.ch | reproduction allowed with source ("© ESTV") |
| `dbst_2022_normal.xlsx`, `dbst_2022_special.xlsx` | ESTV, federal direct tax by income class, tax period 2022: share of tax paid by incomes above CHF 200k | reproduction allowed with source ("© ESTV") |
| `commune_typology_2025.xlsx` | FSO, spatial classifications (Raumgliederungen) | FSO terms of use, source must be cited |
| `commune_mutations_2022_2025.xlsx` | FSO, register of commune mutations | FSO terms of use, source must be cited |
| `population_2011.csv` … `population_2025.csv`, `sa_2011.csv` … `sa_2025.csv`, `jobs_2011.csv` … `jobs_2024.csv` (panel; population and social assistance already on the 2025 commune list, jobs on the 2024 list) | FSO, Map Explorer | OPEN-BY-ASK: non-commercial use, source must be cited |
| `estv_2011_2021/statistik-dbst-np-kennzahlen-{mit,ohne}-{year}-de.xlsx` (panel; from www.estv.admin.ch, "Statistiken zur direkten Bundessteuer"; tax in CHF millions up to 2019) | ESTV, federal direct tax, key figures for individuals, tax periods 2011–2021 | reproduction allowed with source ("© ESTV") |
| `commune_mutations_2011_2025.xlsx` (panel: old commune numbers of the 2011–2021 tax files) | FSO, register of commune mutations, 1 January 2011 – 6 April 2025 | FSO terms of use, source must be cited |
| `px-x-0102010000_104_*.xlsx` (5 files; years 2011–2023, permanent residents by commune and nationality, 2025 commune list, no hidden cells; grouped into five nationality groups in `code/helpers.py`) | FSO, STAT-TAB table px-x-0102010000_104 (STATPOP), exported by hand from www.pxweb.bfs.admin.ch | free use, source must be cited |
| `swissBOUNDARIES3D_1_5_LV95_LN02.gdb` | Federal Office of Topography swisstopo, swissBOUNDARIES3D | open government data, source must be cited ("© swisstopo") |
| `STATPOP_2022_Gemeinden_Anwesenheitsbewilligung_detailliert_alleBevtypen.xlsx` | FSO, STATPOP 2022, permanent residents by residence permit and commune; not online, sent on request by the FSO information centre, Demography and Migration section (info.dem@bfs.admin.ch), 2026 | published here with the FSO's agreement; source must be cited |

## Use of AI

I used Claude (Anthropic) throughout the project for help with the code, the paper, suggestions, explanations and planning. It only worked when I asked it to, and I decided every next step myself.

**How I worked with it.** I built the notebooks chunk by chunk: I ran each chunk, read the output, and asked about anything I did not understand or expect before moving on. I chose the methods based on the course notes, the literature and my own experience. Two examples are leaving income out of the regression controls, and adding canton-held-out folds to the random cross-validation.

**What it produced.** Claude Code helped write the data scripts, `helpers.py`, `run_all.py` and the notebook code. It ran the notebooks, compared their outputs and expanded my interpretation comments. For the paper, it helped with the outline, first drafts of paragraphs, rewriting unclear passages and LaTeX formatting.

**Course material.** No course code was copied line by line. Parts of `missing_sa`, `gaussian_process` and `clustering` follow demos or slides from Lectures 6, 10 and 12, and each one is marked by a comment in the notebook.

**For more detail, see Appendix B of the paper.**

I reviewed all code and text and am responsible for everything submitted.
