"""
code/helpers.py
---------------
Shared code for every stage of the project (Requirement 4.9: code used more
than once is imported from here, never copied).

Contents
  1. Paths and settings   ROOT, RAW, PROCESSED, results_dir(), SEED
  2. Reading raw files    check_header(), read_map_explorer(), to_numbers(), read_key_figures()
  3. Commune mergers      communes_2025(), merger_map(), to_2025(), harmonise()
  4. Plot style           COLORS, LABELS, SEQUENTIAL, DIVERGING, save_figure()
  5. Model data           MODEL_VARIABLES, load_model_samples(), stars(), M4_CONTROLS,
                          M4_OTHER_CONTROLS, fit_clustered(), coef_with_stars(), ml_features()

How to import it
  - from a script in code/:          import helpers
  - from a notebook in notebooks/:   import sys; sys.path.append("../code"); import helpers
All paths below are built from this file's location, so they work from anywhere.

Written with the help of Claude (Anthropic); see the paper's appendix.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


# ---------------------------------------------------------------------------
# 1. Paths and settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]      # the ada-project folder
RAW = ROOT / "data" / "raw"                     # original downloads, never edited
PROCESSED = ROOT / "data" / "processed"         # outputs of the data stages
SEED = 42                                       # random_state everywhere

MUTATIONS_FILE = "commune_mutations_2022_2025.xlsx"   # SFSO mutation register


def results_dir(stage):
    """Return Results/<stage>/ and create it if needed (works on a fresh clone)."""
    path = ROOT / "Results" / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# 2. Reading raw files
# ---------------------------------------------------------------------------
SECRET = "N/A - secret statistique"             # how the SFSO writes hidden values


def check_header(header_row, column, expected):
    """Stop if a column read by its position is not the one we think it is
    (protects against a new download with a different layout)."""
    found = str(header_row[column])
    assert expected in found, f"column {column}: expected '{expected}', found '{found}'"


def read_map_explorer(filename):
    """Read an SFSO Map Explorer CSV: 2 title lines, separator ';', all as text
    (so that hidden values like "N/A - secret statistique" can still be seen)."""
    df = pd.read_csv(RAW / filename, sep=";", skiprows=2, encoding="utf-8-sig", dtype=str)
    df = df.rename(columns={"Code": "code", "Libellé": "name"})
    df["code"] = df["code"].astype(int)
    return df


def to_numbers(df, columns):
    """Turn text columns into numbers; "secret" and blanks become NaN."""
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_key_figures(filename):
    """Read an ESTV key-figures file for individuals (federal direct tax), sheet
    'Gemeinden - Communes': one row per commune for all households ("T").
    Used for 2022 (clean_merge.py) and 2023 (later_years.py)."""
    df = pd.read_excel(RAW / filename, sheet_name="Gemeinden - Communes", header=None)
    for col, text in [(2, "Gemeindenummer"), (4, "Einheit ID"), (6, "stpf"), (7, "snpstbetr"),
                      (12, "median_steink"), (13, "gini_steink")]:
        check_header(df.iloc[0], col, text)
    df = df.iloc[1:]
    df = df[df[4] == "T"]                          # T = all households (not married / single)
    return pd.DataFrame({"code": df[2].astype(int),
                         "n": pd.to_numeric(df[6]),             # stpf: number of taxpayers
                         "tax": pd.to_numeric(df[7]),           # snpstbetr: federal tax, CHF
                         "median": pd.to_numeric(df[12]),       # median taxable income, CHF
                         "gini": pd.to_numeric(df[13])})        # Gini of taxable income


# ---------------------------------------------------------------------------
# 3. Commune mergers: put every file on the commune list of 6 April 2025
# ---------------------------------------------------------------------------
def communes_2025():
    """The reference list: the 2,115 communes of the population file."""
    return set(pd.read_csv(RAW / "population_2022.csv", sep=";", skiprows=2,
                           encoding="utf-8-sig")["Code"])


def merger_map(communes, filename=MUTATIONS_FILE):
    """Dictionary old commune number -> new number, from the SFSO mutation register
    (01.01.2022 - 06.04.2025). Only communes that NO LONGER EXIST in 2025 are
    translated; land swaps between two surviving communes (e.g. Kloten and
    Nürensdorf, 2024) are not mergers and are ignored."""
    mut = pd.read_excel(RAW / filename, sheet_name="Données", header=None)
    check_header(mut.iloc[1], 3, "Numéro de la commune")   # predecessor
    check_header(mut.iloc[1], 7, "Numéro de la commune")   # successor
    mut = mut.iloc[2:][[3, 7]].dropna().astype(int)
    mut.columns = ["old", "new"]
    mut = mut[(mut["old"] != mut["new"]) & ~mut["old"].isin(communes)]
    assert mut["old"].is_unique, "an old commune is mapped to two new communes"
    return dict(zip(mut["old"], mut["new"]))


def to_2025(code, to_new):
    """Follow the chain of mergers until the number no longer changes
    (a commune can merge twice, e.g. in 2022 and again in 2024)."""
    for _ in range(10):                         # safety limit: never loop forever
        if code not in to_new:
            break
        code = to_new[code]
    return code


def harmonise(df, count_columns, name, to_new, communes, strict_columns=()):
    """Put a table on the 2025 commune list.
    Merged communes become one row; their COUNTS (people, CHF, jobs) are added.
    Rates must never be added: recompute them from the counts afterwards.
    strict_columns: counts that must be missing if ANY part is missing
    (otherwise a merged commune would get an undercounted total)."""
    df = df.copy()
    df["code"] = df["code"].astype(int).map(lambda c: to_2025(c, to_new))
    # every commune must land on the list, and every listed commune must be there
    extra = set(df["code"]) - communes
    absent = communes - set(df["code"])
    assert not extra, f"{name}: codes not on the 2025 list: {sorted(extra)[:10]}"
    assert not absent, f"{name}: 2025 communes missing: {sorted(absent)[:10]}"
    # min_count=1: if every part of a merged commune is missing, stay missing
    out = df.groupby("code", as_index=False)[count_columns].sum(min_count=1)
    for col in strict_columns:
        any_missing = df[col].isna().groupby(df["code"]).any()
        out.loc[out["code"].map(any_missing), col] = np.nan
    return out


# Foreign residents by nationality group (FSO STAT-TAB px-x-0102010000_104). Groups fixed
# BEFORE looking at any result, from what is known about the typical education and income
# of each group in Switzerland. The fifth group, nat_rest_world, is every other nationality
# (incl. stateless and unknown). Used by clean_merge.py (2022) and other_years.py (panel).
NATIONALITY_GROUPS = {
    "nat_nw_europe": [          # North/West Europe and North America (mostly high-skilled)
        "Allemagne", "France", "Autriche", "Royaume-Uni", "Pays-Bas", "Belgique", "Luxembourg",
        "Irlande", "Danemark", "Suède", "Norvège", "Finlande", "Islande", "Liechtenstein",
        "Monaco", "États-Unis", "Canada", "Australie", "Nouvelle-Zélande"],
    "nat_south_europe": [       # Southern Europe (older labour migration)
        "Italie", "Portugal", "Espagne", "Grèce", "Malte", "Chypre", "Andorre", "Saint-Marin",
        "Cité du Vatican"],
    "nat_balkans_turkey": [     # former Yugoslavia, Albania and Turkey
        "Kosovo", "Serbie", "Macédoine du Nord", "Bosnie et Herzégovine", "Croatie", "Slovénie",
        "Monténégro", "Albanie", "Türkiye"],
    "nat_east_eu": [            # EU members since 2004/2007
        "Pologne", "Roumanie", "Hongrie", "Bulgarie", "Slovaquie", "Tchéquie", "Estonie",
        "Lettonie", "Lituanie"],
}
NAT_GROUPS = list(NATIONALITY_GROUPS) + ["nat_rest_world"]


def read_nationality_groups(years):
    """Permanent foreign residents in the five nationality groups (counts), one row per
    commune and year. Reads every STAT-TAB export data/raw/px-x-0102010000_104_*.xlsx
    (exported by hand: a few years per file, all communes, all nationalities, place of
    birth = total). STAT-TAB puts every year on the 2025 commune list: no merger mapping.
    Returns code, year, statpop_nat_total (all residents), foreigners_nat and the 5 groups."""
    frames = []
    for path in sorted(RAW.glob("px-x-0102010000_104_*.xlsx")):
        x = pd.read_excel(path, header=None)
        names = x.iloc[2]                                     # nationality names (row 3)
        check_header(names, 6, "Nationalité - total")
        check_header(names, 7, "Suisse")
        x[1] = x[1].ffill()                                   # year: only on its first row
        x[3] = x[3].ffill()                                   # commune: only on its first row
        x = x[x[1].isin(years) & (x[5] == "Population résidante permanente")
              & x[3].astype(str).str.startswith("......")]    # communes, not cantons/districts
        if x.empty:
            continue
        foreign_cols = {name: col for col, name in names.iloc[8:].items()}   # after "Suisse"
        listed = [n for group in NATIONALITY_GROUPS.values() for n in group]
        assert len(listed) == len(set(listed)), "a nationality is in two groups"
        assert set(listed) <= set(foreign_cols), f"{path.name}: a nationality name is missing"

        numbers = x[list(range(6, x.shape[1]))].apply(pd.to_numeric)    # stops on hidden cells
        out = pd.DataFrame({"code": x[3].str.extract(r"\.{6}(\d+)")[0].astype(int).values,
                            "year": x[1].astype(int).values,
                            "statpop_nat_total": numbers[6].values,
                            "foreigners_nat": (numbers[6] - numbers[7]).values})
        for group, members in NATIONALITY_GROUPS.items():
            out[group] = numbers[[foreign_cols[n] for n in members]].sum(axis=1).values
        out["nat_rest_world"] = out["foreigners_nat"] - out[list(NATIONALITY_GROUPS)].sum(axis=1)
        # the nationality columns add up to the foreigners: nobody lost or counted twice
        all_foreign = numbers[list(foreign_cols.values())].sum(axis=1).values
        assert (all_foreign == out["foreigners_nat"]).all(), f"{path.name}: nationalities do not add up"
        assert (out["nat_rest_world"] >= 0).all()
        frames.append(out)

    nat = pd.concat(frames, ignore_index=True).drop_duplicates()   # a year exported twice: same rows
    assert not nat.duplicated(["code", "year"]).any(), "a year differs between two STAT-TAB exports"
    missing_years = set(years) - set(nat["year"])
    assert not missing_years, f"STAT-TAB nationality: years not downloaded: {sorted(missing_years)}"
    communes = communes_2025()
    for year, rows in nat.groupby("year"):
        assert set(rows["code"]) == communes, f"STAT-TAB nationality {year}: not the 2025 list"
    return nat.sort_values(["code", "year"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Plot style: the same colours and labels in every figure
#    Colours come from a colour-blind-safe reference palette and were checked
#    with a palette validator:
#      - urban_rural (3 colours): distinguishable in ANY chart, scatter plots included
#      - language (4 colours): fine in bar charts and boxplots; in a scatter plot,
#        draw one panel per language instead (4 colours on one cloud are too close)
#    The aqua colour is light: always add a legend or labels next to it.
# ---------------------------------------------------------------------------
COLORS = {
    "urban_rural": {"urban": "#2a78d6", "intermediate": "#eb6834", "rural": "#1baf7a"},
    "language": {"German": "#2a78d6", "French": "#eb6834",
                 "Italian": "#1baf7a", "Romansh": "#eda100"},
}
ORDER = {                                       # fixed order in legends and axes
    "urban_rural": ["urban", "intermediate", "rural"],
    "language": ["German", "French", "Italian", "Romansh"],
}

# Magnitude on a map (e.g. foreign share): one hue, light = low, dark = high
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"])
# Signed values (e.g. model errors): blue = below, grey = zero, red = above
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#e34948"])
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "grid": "#e1e0d9"}


def set_style():
    """Figure style of the whole project: a serif font like the LaTeX text of the paper,
    no top/right frame, bold titles on the left, grey axes. Grid lines are added figure by
    figure (ax.grid), so that heatmaps and maps stay without them."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],             # shipped with matplotlib: works everywhere
        "mathtext.fontset": "dejavuserif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK["secondary"],
        "axes.labelcolor": INK["primary"],
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK["secondary"],
        "ytick.color": INK["secondary"],
        "grid.color": INK["grid"],
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


# Applied as soon as helpers is imported, so every script and notebook uses the same style
set_style()

# Readable axis titles: never show raw column names in a figure
LABELS = {
    "population": "Population",
    "foreign_share": "Foreign residents (% of population)",
    "share_B": "B permit holders (% of population)",
    "share_C": "C permit holders (% of population)",
    "share_L": "L permit holders (% of population)",
    "share_asylum": "Asylum-related permits F, N, S (% of population)",
    "share_intl": "International officials (% of population)",
    "share_under20": "Residents under 20 (%)",
    "share_65plus": "Residents aged 65+ (%)",
    "density": "Population density (residents per km²)",
    "jobs_per_capita": "Jobs per resident",
    "tax_per_capita": "Federal income tax per resident (CHF)",
    "taxpayers_per_capita": "Taxpayers per resident",
    "tax_per_taxpayer": "Federal income tax per taxpayer (CHF)",
    "tax_share_top": "Share of tax paid by incomes > CHF 200k (%)",
    "sa_rate": "Social assistance rate (%)",
    "border_km": "Distance to the national border (km)",
    "urban_rural": "Urban/rural type",
    "language": "Language region",
    "german_share_foreign": "German nationals (% of foreign residents)",
    "french_share_foreign": "French nationals (% of foreign residents)",
    "neighbour_share_foreign": "German + French nationals (% of foreign residents)",
    "neighbour_share_pop": "German + French nationals (% of population)",
    "nat_nw_europe": "North/West Europe and N. America (% of residents)",
    "nat_south_europe": "Southern Europe (% of residents)",
    "nat_balkans_turkey": "Balkans and Turkey (% of residents)",
    "nat_east_eu": "Eastern EU (% of residents)",
    "nat_rest_world": "Rest of the world (% of residents)",
    "share_single_family": "Residents of single-family houses (%)",
    "tax_burden_100k": "Income tax burden at CHF 100k, single (%)",
    "tax_burden_200k": "Income tax burden at CHF 200k, single (%)",
}


def save_figure(fig, path):
    """Save a figure as PNG at 300 dpi, trimmed, and create the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")


def draw_commune_map(ax, values, population, norm, cmap=None, title=""):
    """Map of Switzerland with every commune coloured by `values` (a Series indexed by
    commune code); grey = missing. Real commune shapes from data/processed/commune_shapes.gpkg
    (made by code/geo_features.py), with lakes and canton borders. A few communes merged in
    2025-2026 share one shape: the largest one is drawn last, so its value shows.
    Returns the colour mapping, for plt.colorbar. Notebooks descriptive_stats, clustering."""
    import geopandas as gpd
    from matplotlib.cm import ScalarMappable
    shapes_file = PROCESSED / "commune_shapes.gpkg"
    communes = gpd.read_file(shapes_file, layer="communes")
    communes["value"] = communes["code"].map(values)
    communes["population"] = communes["code"].map(population)
    communes = communes.sort_values("population")            # largest drawn last
    cmap = cmap or SEQUENTIAL
    missing = communes["value"].isna()
    communes[missing].plot(ax=ax, color=INK["grid"], linewidth=0)
    communes[~missing].plot(ax=ax, color=cmap(norm(communes.loc[~missing, "value"])), linewidth=0)
    gpd.read_file(shapes_file, layer="lakes").plot(ax=ax, color="#d7e6f5", linewidth=0)
    gpd.read_file(shapes_file, layer="canton_borders").plot(ax=ax, color="white", linewidth=0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    return ScalarMappable(norm=norm, cmap=cmap)


# ---------------------------------------------------------------------------
# 5. Model data (notebooks regression_ols and machine_learning)
# ---------------------------------------------------------------------------
# Explanatory variables of the main model (M4 in notebook regression_ols). A commune
# missing any of them is left out, so every model uses the same communes.
MODEL_VARIABLES = ["foreign_share", "log_population", "log_density", "share_under20",
                   "share_65plus", "jobs_per_capita", "urban_rural", "language", "canton"]


def load_model_samples():
    """Load the commune data, add the log variables, and return the two samples.

    Returns (df, tax_sample, sa_sample):
      df          all 2,115 communes, with log_tax, log_population, log_density added
      tax_sample  communes with log tax and every model variable
      sa_sample   the same, but only where the social assistance rate is reported
    """
    df = pd.read_csv(PROCESSED / "communes_2022.csv", encoding="utf-8-sig")
    # Logs: tax is very skewed; population and density range from villages to Zurich
    df["log_tax"] = np.log(df["tax_per_capita"])
    df["log_population"] = np.log(df["population"])
    df["log_density"] = np.log(df["density"])
    tax_sample = df.dropna(subset=["log_tax"] + MODEL_VARIABLES).copy()
    sa_sample = df.dropna(subset=["sa_rate"] + MODEL_VARIABLES).copy()
    return df, tax_sample, sa_sample


def stars(p):
    """Significance stars: *** p<0.01, ** p<0.05, * p<0.1."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


# Right-hand side of the main model M4 (notebook regression_ols): foreign share, size, density, age,
# jobs, commune type, language region and canton fixed effects (notebooks regression_ols, clustering, over_time)
M4_CONTROLS = ("foreign_share + log_population + log_density + share_under20 + share_65plus"
               " + jobs_per_capita + C(urban_rural) + C(language) + C(canton)")
M4_OTHER_CONTROLS = M4_CONTROLS.replace("foreign_share + ", "")   # without foreign share


def fit_clustered(formula, data, weighted=False):
    """OLS (or population-weighted least squares) with standard errors clustered by
    canton and t-based p-values (26 clusters). Notebooks regression_ols, clustering, over_time."""
    import statsmodels.formula.api as smf
    groups = pd.factorize(data["canton"])[0]
    if weighted:
        model = smf.wls(formula, data=data, weights=data["population"])
    else:
        model = smf.ols(formula, data=data)
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)


def coef_with_stars(model, name):
    """A coefficient with its significance stars, e.g. '0.0515***'."""
    return f"{model.params[name]:.4f}{stars(model.pvalues[name])}"


ML_NUMERIC = ["foreign_share", "log_population", "log_density", "share_under20",
              "share_65plus", "jobs_per_capita"]


def ml_features(data):
    """Features of the machine-learning models (notebooks machine_learning and over_time): the numeric
    model variables plus 0/1 dummies for commune type and language region. No canton
    dummies: a model cannot use a canton dummy to predict a canton it has never seen."""
    dummies = pd.get_dummies(data[["urban_rural", "language"]], drop_first=True, dtype=float)
    return pd.concat([data[ML_NUMERIC], dummies], axis=1)
