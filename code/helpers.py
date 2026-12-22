"""
code/helpers.py

Functions and settings used by several scripts and notebooks, so they are
written once here instead of being copied around.

  1. Paths and settings
  2. Reading raw files
  3. Commune mergers (everything on the 2025 commune list)
  4. Plot style (colours, labels, maps)
  5. Model data (samples, controls, clustered OLS, ML features)

Import from code/:      import helpers
Import from notebooks/: import sys; sys.path.append("../code"); import helpers
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


# 1. Paths and settings
ROOT = Path(__file__).resolve().parents[1]      # the ada-project folder
RAW = ROOT / "data" / "raw"                     # original downloads, never edited
PROCESSED = ROOT / "data" / "processed"         # outputs of the data stages
SEED = 42                                       # random_state everywhere

MUTATIONS_FILE = "commune_mutations_2022_2025.xlsx"   # SFSO mutation register


def results_dir(stage):
    """Results/<stage>/, created if it doesn't exist yet (e.g. on a fresh clone)."""
    path = ROOT / "Results" / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


# 2. Reading raw files
SECRET = "N/A - secret statistique"             # how the SFSO writes hidden values


def check_header(header_row, column, expected):
    """Stop if a column read by position isn't the one I expect
    (e.g. a new download with a different layout)."""
    found = str(header_row[column])
    assert expected in found, f"column {column}: expected '{expected}', found '{found}'"


def read_map_explorer(filename):
    """Read a Map Explorer CSV (2 title lines, sep ';'). Everything is read as text
    first so the hidden values ("N/A - secret statistique") can still be seen."""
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
    """ESTV key figures (federal direct tax), sheet 'Gemeinden - Communes', one row
    per commune for all households ("T"). Used for 2022 and 2023."""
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


# 3. Commune mergers: put every file on the commune list of 6 April 2025
def communes_2025():
    """The 2,115 communes of the population file = my reference list."""
    return set(pd.read_csv(RAW / "population_2022.csv", sep=";", skiprows=2,
                           encoding="utf-8-sig")["Code"])


def merger_map(communes, filename=MUTATIONS_FILE):
    """old commune number -> new number, from the FSO mutation register.
    Only communes that no longer exist in 2025 are mapped. Land swaps between two
    communes that both still exist (e.g. Kloten/Nürensdorf) are ignored, otherwise
    they create infinite loops."""
    mut = pd.read_excel(RAW / filename, sheet_name="Données", header=None)
    check_header(mut.iloc[1], 3, "Numéro de la commune")   # predecessor
    check_header(mut.iloc[1], 7, "Numéro de la commune")   # successor
    mut = mut.iloc[2:][[3, 7]].dropna().astype(int)
    mut.columns = ["old", "new"]
    mut = mut[(mut["old"] != mut["new"]) & ~mut["old"].isin(communes)]
    assert mut["old"].is_unique, "an old commune is mapped to two new communes"
    return dict(zip(mut["old"], mut["new"]))


def to_2025(code, to_new):
    """Follow the chain of mergers (a commune can merge twice, e.g. 2022 and 2024)."""
    for _ in range(10):                         # limit, just in case
        if code not in to_new:
            break
        code = to_new[code]
    return code


def harmonise(df, count_columns, name, to_new, communes, strict_columns=()):
    """Put a table on the 2025 commune list. Merged communes become one row and
    their counts are added (never add rates: recompute them from the counts).
    strict_columns: counts that stay missing if any part is missing, otherwise
    the merged commune would get a total that is too low."""
    df = df.copy()
    df["code"] = df["code"].astype(int).map(lambda c: to_2025(c, to_new))
    extra = set(df["code"]) - communes
    absent = communes - set(df["code"])
    assert not extra, f"{name}: codes not on the 2025 list: {sorted(extra)[:10]}"
    assert not absent, f"{name}: 2025 communes missing: {sorted(absent)[:10]}"
    # min_count=1: if all parts are missing, the sum stays missing (not 0)
    out = df.groupby("code", as_index=False)[count_columns].sum(min_count=1)
    for col in strict_columns:
        any_missing = df[col].isna().groupby(df["code"]).any()
        out.loc[out["code"].map(any_missing), col] = np.nan
    return out


# Nationality groups (FSO STAT-TAB). I fixed the groups before looking at any result,
# based on what is known about each group's typical education and income.
# The fifth group, nat_rest_world, is everyone else (incl. stateless and unknown).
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
    """Foreign residents in the five nationality groups (counts), one row per commune
    and year, from the STAT-TAB exports data/raw/px-x-0102010000_104_*.xlsx (a few
    years per file). STAT-TAB already uses the 2025 commune list, so no merger mapping."""
    frames = []
    for path in sorted(RAW.glob("px-x-0102010000_104_*.xlsx")):
        x = pd.read_excel(path, header=None)
        names = x.iloc[2]                                     # row 3 = nationality names
        check_header(names, 6, "Nationalité - total")
        check_header(names, 7, "Suisse")
        x[1] = x[1].ffill()                                   # year and commune are only
        x[3] = x[3].ffill()                                   # written on their first row
        x = x[x[1].isin(years) & (x[5] == "Population résidante permanente")
              & x[3].astype(str).str.startswith("......")]    # communes, not cantons/districts
        if x.empty:
            continue
        foreign_cols = {name: col for col, name in names.iloc[8:].items()}   # after "Suisse"
        listed = [n for group in NATIONALITY_GROUPS.values() for n in group]
        assert len(listed) == len(set(listed)), "a nationality is in two groups"
        assert set(listed) <= set(foreign_cols), f"{path.name}: a nationality name is missing"

        numbers = x[list(range(6, x.shape[1]))].apply(pd.to_numeric)    # errors if a cell is hidden
        out = pd.DataFrame({"code": x[3].str.extract(r"\.{6}(\d+)")[0].astype(int).values,
                            "year": x[1].astype(int).values,
                            "statpop_nat_total": numbers[6].values,
                            "foreigners_nat": (numbers[6] - numbers[7]).values})
        for group, members in NATIONALITY_GROUPS.items():
            out[group] = numbers[[foreign_cols[n] for n in members]].sum(axis=1).values
        out["nat_rest_world"] = out["foreigners_nat"] - out[list(NATIONALITY_GROUPS)].sum(axis=1)
        # check: nobody lost or counted twice
        all_foreign = numbers[list(foreign_cols.values())].sum(axis=1).values
        assert (all_foreign == out["foreigners_nat"]).all(), f"{path.name}: nationalities do not add up"
        assert (out["nat_rest_world"] >= 0).all()
        frames.append(out)

    nat = pd.concat(frames, ignore_index=True).drop_duplicates()   # some years are in two files
    assert not nat.duplicated(["code", "year"]).any(), "a year differs between two STAT-TAB exports"
    missing_years = set(years) - set(nat["year"])
    assert not missing_years, f"STAT-TAB nationality: years not downloaded: {sorted(missing_years)}"
    communes = communes_2025()
    for year, rows in nat.groupby("year"):
        assert set(rows["code"]) == communes, f"STAT-TAB nationality {year}: not the 2025 list"
    return nat.sort_values(["code", "year"]).reset_index(drop=True)


# 4. Plot style: same colours and labels in every figure
# Colour-blind safe. The 4 language colours are too close on one scatter plot,
# so for scatters I use one panel per language instead.
COLORS = {
    "urban_rural": {"urban": "#2a78d6", "intermediate": "#eb6834", "rural": "#1baf7a"},
    "language": {"German": "#2a78d6", "French": "#eb6834",
                 "Italian": "#1baf7a", "Romansh": "#eda100"},
}
ORDER = {                                       # same order in every legend
    "urban_rural": ["urban", "intermediate", "rural"],
    "language": ["German", "French", "Italian", "Romansh"],
}

# maps: light = low, dark = high
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"])
# signed values (e.g. residuals): blue = below, grey = zero, red = above
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#e34948"])
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "grid": "#e1e0d9"}


def set_style():
    """Serif font like the paper, no top/right frame, bold titles on the left.
    Grids are added per figure, so maps and heatmaps don't get one."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],             # comes with matplotlib, works on Nuvolos too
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


set_style()   # applied as soon as helpers is imported

# axis titles, so no raw column names end up in a figure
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
    """PNG at 300 dpi; creates the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")


def draw_commune_map(ax, values, population, norm, cmap=None, title=""):
    """Map of Switzerland, each commune coloured by `values` (Series indexed by commune
    code), grey = missing. Shapes come from geo_features.py. A few communes share one
    shape (merged 2025-26): the biggest is drawn last so its value shows.
    Returns the colour mapping for plt.colorbar."""
    import geopandas as gpd
    from matplotlib.cm import ScalarMappable
    shapes_file = PROCESSED / "commune_shapes.gpkg"
    communes = gpd.read_file(shapes_file, layer="communes")
    communes["value"] = communes["code"].map(values)
    communes["population"] = communes["code"].map(population)
    communes = communes.sort_values("population")            # largest drawn last
    cmap = cmap or SEQUENTIAL
    missing = communes["value"].isna()
    if missing.any():
        communes[missing].plot(ax=ax, color=INK["grid"], linewidth=0)
    communes[~missing].plot(ax=ax, color=cmap(norm(communes.loc[~missing, "value"])), linewidth=0)
    gpd.read_file(shapes_file, layer="lakes").plot(ax=ax, color="#d7e6f5", linewidth=0)
    gpd.read_file(shapes_file, layer="canton_borders").plot(ax=ax, color="white", linewidth=0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    return ScalarMappable(norm=norm, cmap=cmap)


# 5. Model data
# Variables of the main model M4. A commune missing any of them is dropped, so
# every model uses the same communes.
MODEL_VARIABLES = ["foreign_share", "log_population", "log_density", "share_under20",
                   "share_65plus", "jobs_per_capita", "urban_rural", "language", "canton"]


def load_model_samples():
    """Returns (df, tax_sample, sa_sample):
      df          all 2,115 communes, with the log variables added
      tax_sample  communes with tax and every model variable
      sa_sample   same, but only where the SA rate is reported
    """
    df = pd.read_csv(PROCESSED / "communes_2022.csv", encoding="utf-8-sig")
    # logs: tax is very skewed, and size/density go from tiny villages to Zurich
    df["log_tax"] = np.log(df["tax_per_capita"])
    df["log_population"] = np.log(df["population"])
    df["log_density"] = np.log(df["density"])
    tax_sample = df.dropna(subset=["log_tax"] + MODEL_VARIABLES).copy()
    sa_sample = df.dropna(subset=["sa_rate"] + MODEL_VARIABLES).copy()
    return df, tax_sample, sa_sample


def stars(p):
    """Significance stars: *** p<0.01, ** p<0.05, * p<0.1."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


# right-hand side of M4: foreign share, size, density, age, jobs, type, language, canton FE
M4_CONTROLS = ("foreign_share + log_population + log_density + share_under20 + share_65plus"
               " + jobs_per_capita + C(urban_rural) + C(language) + C(canton)")
M4_OTHER_CONTROLS = M4_CONTROLS.replace("foreign_share + ", "")   # without foreign share


def fit_clustered(formula, data, weighted=False):
    """OLS (or population-weighted) with SE clustered by canton. use_t because there
    are only 26 cantons."""
    import statsmodels.formula.api as smf
    groups = pd.factorize(data["canton"])[0]
    if weighted:
        model = smf.wls(formula, data=data, weights=data["population"])
    else:
        model = smf.ols(formula, data=data)
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)


def coef_with_stars(model, name):
    """e.g. '0.0515***'"""
    return f"{model.params[name]:.4f}{stars(model.pvalues[name])}"


ML_NUMERIC = ["foreign_share", "log_population", "log_density", "share_under20",
              "share_65plus", "jobs_per_capita"]


def ml_features(data):
    """ML features: the numeric model variables + dummies for type and language.
    No canton dummies: a model can't use the dummy of a canton it has never seen."""
    dummies = pd.get_dummies(data[["urban_rural", "language"]], drop_first=True, dtype=float)
    return pd.concat([data[ML_NUMERIC], dummies], axis=1)
