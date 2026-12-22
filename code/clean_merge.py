"""
code/clean_merge.py

Step 2 of the pipeline: read all raw files, clean them and merge them into one
table, one row per commune (2022 data, commune list of 6 April 2025).

Input : data/raw/ and data/processed/commune_geo.csv (run geo_features.py first)
Output: data/processed/communes_2022.csv (2,115 communes x 63 columns)

Main decisions:
  - every file is moved to the 2025 commune list; counts of merged communes are
    added, rates are recomputed (never added)
  - hidden ("secret") values stay missing; sa_status says why an SA value is missing
  - tax and taxpayers come from the ESTV key figures. Tax at source is NOT in there.
  - tax per resident = filers/resident x payers/filer x tax/payer. These parts,
    the top-income share, median income and Gini are outcomes, never controls.
  - permits from a table the FSO sent me; nationality groups from STAT-TAB
  - tax burden at CHF 100k/200k only for the tax competition check
  - a few checks at the end (and every file must cover the 2,115 communes)

Run from the project folder: python code/clean_merge.py (under a minute)
"""

import numpy as np
import pandas as pd

import helpers
from helpers import (PROCESSED, RAW, SECRET, check_header, read_key_figures,
                     read_map_explorer, to_numbers)

PROCESSED.mkdir(parents=True, exist_ok=True)

# reference list (2,115 communes) and old -> 2025 commune numbers
communes_2025 = helpers.communes_2025()
to_new = helpers.merger_map(communes_2025)


def to_2025(code):
    """Commune number on the 2025 list (follows chains of mergers)."""
    return helpers.to_2025(code, to_new)


def harmonise(df, count_columns, name, strict_columns=()):
    """Move a table to the 2025 list (see helpers.harmonise)."""
    return helpers.harmonise(df, count_columns, name, to_new, communes_2025, strict_columns)


# 1. Population, foreign share, age, density (2025 list = the list I keep)
pop = read_map_explorer("population_2022.csv")
pop = pop.rename(columns={
    "Population résidante permanente 2022": "population",
    "Population résidante permanente étrangère 2022": "foreigners",
    "Part de la population résidante permanente étrangère 2022": "foreign_share",
    "Part de personnes de moins de 20 ans 2022": "share_under20",
    "Part de personnes des 65 ans ou plus 2022": "share_65plus",
    "Densité de la population (surface totale) 2022": "density",
})
pop_numbers = ["population", "foreigners", "foreign_share",
               "share_under20", "share_65plus", "density"]
pop = to_numbers(pop[["code", "name"] + pop_numbers], pop_numbers)


# 2. Social assistance (2024 list)
# Two kinds of missing: "secret" (hidden for privacy, small communes) and blank
# (no value, not explained in the file). I keep track of which is which.
sa = read_map_explorer("social_assistance_2022.csv")
sa = sa.rename(columns={
    "Nombre de bénéficiaires de l'aide sociale 2022": "sa_recipients",
    "Taux d'aide sociale 2022": "sa_rate",
})
sa["n_secret"] = (sa["sa_recipients"] == SECRET).astype(int)
sa = to_numbers(sa, ["sa_recipients", "sa_rate"])
sa["parts"] = 1                                        # counts how many communes got merged
sa["parts_reported"] = sa["sa_recipients"].notna().astype(int)
sa = sa[["code", "sa_recipients", "sa_rate", "parts", "parts_reported", "n_secret"]]
# official rate kept where nothing merged; for merged communes it's recomputed in section 7
sa = harmonise(sa, ["sa_recipients", "sa_rate", "parts", "parts_reported", "n_secret"],
               "social assistance")


# 3. Jobs by sector (2024 list)
# A hidden sector is tiny, so it counts as 0 in the total; if all three are hidden -> NaN.
jobs = read_map_explorer("jobs_2022.csv")
jobs = jobs.rename(columns={
    "Emplois du secteur primaire 2022": "jobs_primary",
    "Emplois du secteur secondaire 2022": "jobs_secondary",
    "Emplois du secteur tertiaire 2022": "jobs_tertiary",
})
sectors = ["jobs_primary", "jobs_secondary", "jobs_tertiary"]
jobs = to_numbers(jobs, sectors)
jobs["jobs_hidden_sectors"] = jobs[sectors].isna().sum(axis=1)
jobs["jobs_total"] = jobs[sectors].sum(axis=1, min_count=1)
jobs = jobs[["code"] + sectors + ["jobs_total", "jobs_hidden_sectors"]]
jobs = harmonise(jobs, sectors + ["jobs_total", "jobs_hidden_sectors"], "jobs")


# 4. Federal income tax by income class (ESTV, 2022 list)
# Only used for the share of tax paid by incomes above CHF 200k. The main tax
# numbers come from the key figures (4c), because these sheets hide small cells.
# Normal + special cases = all individuals. Sheets 111/211 = taxpayers,
# 113/213 = tax in CHF; col 2 = commune, cols 4-12 = income classes, col 13 = Total.
# A married couple counts as one taxpayer.
LOW_CLASSES = list(range(4, 10))           # income classes up to CHF 200,000


def read_tax(filename, sheet, name):
    """commune code, Total, and the sum of the classes up to CHF 200k"""
    df = pd.read_excel(RAW / filename, sheet_name=sheet, header=None)
    check_header(df.iloc[2], 2, "Gemeinde ID")
    check_header(df.iloc[2], 4, "1 - 30'000")
    check_header(df.iloc[2], 9, "100'001 - 200'000")
    check_header(df.iloc[2], 13, "Total")
    df = df.iloc[3:]
    df = df[df[2].notna() & (df[2] != 10000)]   # 10000 = total rows
    out = pd.DataFrame({"code": df[2].astype(int),
                        name: pd.to_numeric(df[13], errors="coerce")})
    # missing if any class is hidden (the sum would be too low); Total is never hidden
    low = df[LOW_CLASSES].apply(pd.to_numeric, errors="coerce")
    out[name + "_upto200k"] = low.sum(axis=1, min_count=len(LOW_CLASSES))
    return out


def add_normal_special(normal, special, name):
    """normal + special cases"""
    both = normal.merge(special, on="code", how="outer", suffixes=("_normal", "_special"))
    both[name] = both[[name + "_normal", name + "_special"]].sum(axis=1, min_count=1)
    # up to 200k must be known in both files
    both[name + "_upto200k"] = (both[name + "_upto200k_normal"]
                                + both[name + "_upto200k_special"])
    return both


tax = add_normal_special(read_tax("dbst_2022_normal.xlsx", "113", "tax"),
                         read_tax("dbst_2022_special.xlsx", "213", "tax"), "tax")
tax = tax.rename(columns={"tax": "tax_classes"})
tax = tax[["code", "tax_classes", "tax_upto200k"]]

# taxpayers in these sheets, only to compare with the key figures
payers = add_normal_special(read_tax("dbst_2022_normal.xlsx", "111", "taxpayers"),
                            read_tax("dbst_2022_special.xlsx", "211", "taxpayers"),
                            "taxpayers")
tax = tax.merge(payers[["code", "taxpayers"]].rename(columns={"taxpayers": "taxpayers_classes"}),
                on="code", how="outer")

tax = harmonise(tax, ["tax_classes", "tax_upto200k", "taxpayers_classes"],
                "tax", strict_columns=["tax_upto200k"])


# 4b. Residents by permit (STATPOP 2022, sent by the FSO on request, 2022 list)
# Only the permanent residents, same definition as population above.
PERMIT_FILE = "STATPOP_2022_Gemeinden_Anwesenheitsbewilligung_detailliert_alleBevtypen.xlsx"
perm = pd.read_excel(RAW / PERMIT_FILE, sheet_name="STATPOP_2022", header=None)
check_header(perm.iloc[0], 2, "Ständige Wohnbevölkerung")       # permanent
check_header(perm.iloc[0], 17, "Nichtständige")                  # non-permanent starts here
permit_columns = {2: "Total", 3: "Schweizer", 4: "(B)", 5: "(C)", 6: "(Ci)", 7: "(F)",
                  8: "(G)", 9: "(L)", 10: "(N)", 11: "(S)", 12: "Meldepflichtige",
                  13: "Diplomat", 14: "Internationaler Funktionär ohne",
                  15: "Nicht zugeteilt", 16: "Ohne Angabe"}
for col, text in permit_columns.items():
    check_header(perm.iloc[4], col, text)

perm = perm[perm[0].astype(str).str.strip().str.isdigit()]       # commune rows only
perm = pd.DataFrame({
    "code": perm[0].astype(int),
    "statpop_total": perm[2],
    "swiss": perm[3],
    "permit_B": perm[4],
    "permit_C": perm[5],
    "permit_L": perm[9],
    # F = provisionally admitted, N = asylum seekers, S = protection status (Ukraine)
    "permit_asylum": perm[7] + perm[10] + perm[11],
    # diplomats and international officials (no Swiss income tax)
    "permit_intl": perm[13] + perm[14],
    # Ci, G (always 0, cross-border workers don't live here), to register, not assigned
    "permit_other": perm[6] + perm[8] + perm[12] + perm[15] + perm[16],
}).astype(int)
permit_groups = ["permit_B", "permit_C", "permit_L", "permit_asylum", "permit_intl", "permit_other"]
perm = harmonise(perm, ["statpop_total", "swiss"] + permit_groups, "permits")


# 4c. ESTV key figures 2022 (2022 list) -> my main tax variables
# "ohne" = all filers, "mit" = only those who actually pay federal tax.
# Tax at source is not in there, except people above CHF 120k who get an
# ordinary assessment anyway (ESTV, NFA instructions, annex 2).
kf_all = read_key_figures("statistik-dbst-np-kennzahlen-ohne-2022.xlsx")   # all filers
kf_pay = read_key_figures("statistik-dbst-np-kennzahlen-mit-2022.xlsx")    # payers only

# counts can be added for merged communes...
key = (kf_all[["code", "n"]].rename(columns={"n": "filers"})
       .merge(kf_pay[["code", "n", "tax"]].rename(columns={"n": "taxpayers", "tax": "tax_total"}),
              on="code"))
key = harmonise(key, ["filers", "taxpayers", "tax_total"], "key figures")
# ...but medians and Ginis can't, so I keep them only where nothing merged
kf_all["code_2025"] = kf_all["code"].map(to_2025)
single = kf_all.groupby("code_2025")["code"].transform("size") == 1
income = (kf_all.loc[single, ["code_2025", "median", "gini"]]
          .rename(columns={"code_2025": "code", "median": "median_taxable_income",
                           "gini": "gini_taxable_income"}))
key = key.merge(income, on="code", how="left")


# 4d. Tax burden 2022 (ESTV tax calculator, 2022 list)
# Income tax of a single person, no kids, no church tax, at CHF 100k and 200k gross,
# in %. Federal tax is the same everywhere, so differences = cantonal + communal rates.
# Merged communes: average weighted by number of taxpayers.
def read_burden(filename, income):
    df = pd.read_excel(RAW / filename, header=None)
    check_header(df.iloc[6], 2, "SFO Commune ID")
    check_header(df.iloc[6], 4, "Total tax burden in %")
    df = df.iloc[7:]
    return pd.DataFrame({"code": df[2].astype(int), "burden": pd.to_numeric(df[4])})


burden = (read_burden("tax_burden_2022_single_100k.xlsx", 100_000).rename(columns={"burden": "tax_burden_100k"})
          .merge(read_burden("tax_burden_2022_single_200k.xlsx", 200_000)
                 .rename(columns={"burden": "tax_burden_200k"}), on="code"))
burden = burden.merge(kf_pay[["code", "n"]], on="code", how="left")
burden["code"] = burden["code"].map(to_2025)
burden_cols = ["tax_burden_100k", "tax_burden_200k"]
for col in burden_cols:
    burden[col] = burden[col] * burden["n"]
burden = burden.groupby("code")[burden_cols + ["n"]].sum()
burden[burden_cols] = burden[burden_cols].div(burden["n"], axis=0)
burden = burden[burden_cols].reset_index()
assert set(burden["code"]) == communes_2025, "tax burden: not the 2025 list"


# 5. Typology: canton, major region, urban/rural, language (2025 list), codes -> labels
typ = pd.read_excel(RAW / "commune_typology_2025.xlsx", sheet_name="Daten", header=None)
for col, text in [(0, "BFS Gde-nummer"), (3, "Kanton"), (6, "Grossregionen"),
                  (7, "Stadt/Land"), (10, "Sprachgebiete")]:
    check_header(typ.iloc[1], col, text)
typ = typ.iloc[3:][[0, 3, 6, 7, 10]]
typ.columns = ["code", "canton", "major_region", "urban_rural", "language"]
typ = typ.dropna(subset=["code"])
# codes are stored as text ("4") because of the header rows
for col in ["code", "major_region", "urban_rural", "language"]:
    typ[col] = pd.to_numeric(typ[col]).astype(int)
typ["code"] = typ["code"].map(to_2025)
# labels can't be added: for the few mergers between Jan and Apr 2025 keep the first
# part's label (same canton, almost always same type)
n_dup = typ["code"].duplicated().sum()
typ = typ.drop_duplicates(subset="code", keep="first")
assert set(typ["code"]) == communes_2025, "typology: not the 2025 list"

typ["urban_rural"] = typ["urban_rural"].map({1: "urban", 2: "intermediate", 3: "rural"})
typ["language"] = typ["language"].map({1: "German", 2: "French", 3: "Italian", 4: "Romansh"})
typ["major_region"] = typ["major_region"].map({
    1: "Lake Geneva", 2: "Espace Mittelland", 3: "Northwestern CH", 4: "Zurich",
    5: "Eastern CH", 6: "Central CH", 7: "Ticino"})


# 5b. Geography (from geo_features.py, already on the 2025 list)
geo = pd.read_csv(PROCESSED / "commune_geo.csv", encoding="utf-8-sig")
assert set(geo["code"]) == communes_2025, "geo: not the 2025 list"


# 5c. German/French nationals and housing (Map Explorer, 2025 list)
# Careful: both are already percentages. German/French = % of foreign residents,
# single-family houses = % of all residents.
nat = read_map_explorer("nationality_2022.csv")
nat = nat.rename(columns={
    "Population de nationalité allemande 2022": "german_share_foreign",
    "Population de nationalité française 2022": "french_share_foreign",
})
nat_numbers = ["german_share_foreign", "french_share_foreign"]
nat = to_numbers(nat[["code"] + nat_numbers], nat_numbers)
assert set(nat["code"]) == communes_2025, "nationality: not the 2025 list"

house = read_map_explorer("housing_residents_2022.csv")
house = house.rename(columns={"Habitants dans des maisons individuelles 2022": "share_single_family"})
house = to_numbers(house[["code", "share_single_family"]], ["share_single_family"])
assert set(house["code"]) == communes_2025, "housing: not the 2025 list"


# 5d. Nationality groups (STAT-TAB, 2025 list, no hidden cells); groups are in helpers.py
natg = helpers.read_nationality_groups([2022]).drop(columns="year")
nat_groups = helpers.NAT_GROUPS


# 6. Merge everything onto the population list
df = (pop.merge(typ, on="code", how="left")
         .merge(sa, on="code", how="left")
         .merge(jobs, on="code", how="left")
         .merge(tax, on="code", how="left")
         .merge(perm, on="code", how="left")
         .merge(geo, on="code", how="left")
         .merge(key, on="code", how="left")
         .merge(nat, on="code", how="left")
         .merge(house, on="code", how="left")
         .merge(natg, on="code", how="left")
         .merge(burden, on="code", how="left"))


# 7. SA rate of merged communes + why an SA value is missing
merged = df["parts"] > 1
complete = df["parts_reported"] == df["parts"]
partly_hidden = merged & (df["parts_reported"] > 0) & ~complete

# merged and fully visible: recompute the rate
recompute = merged & complete
df.loc[recompute, "sa_rate"] = 100 * df.loc[recompute, "sa_recipients"] / df.loc[recompute, "population"]
# merged but partly hidden: the sum would be too low -> missing
df.loc[partly_hidden, ["sa_recipients", "sa_rate"]] = float("nan")

df["sa_status"] = "reported"
df.loc[df["sa_rate"].isna() & (df["n_secret"] > 0), "sa_status"] = "secret"
df.loc[df["sa_rate"].isna() & (df["n_secret"] == 0), "sa_status"] = "blank"
df.loc[partly_hidden, "sa_status"] = "partly hidden (merger)"
df = df.drop(columns=["parts", "parts_reported", "n_secret"])


# 8. New variables
df["tax_per_capita"] = df["tax_total"] / df["population"]     # CHF per resident
df["jobs_per_capita"] = df["jobs_total"] / df["population"]   # high = job centre

# tax split: tax/resident = taxpayers/resident x tax/taxpayer (in logs the parts add up)
df["taxpayers_per_capita"] = df["taxpayers"] / df["population"]
df["tax_per_taxpayer"] = df["tax_total"] / df["taxpayers"]

# % of tax paid by incomes above CHF 200k (both parts from the class sheets)
df["tax_share_top"] = 100 * (df["tax_classes"] - df["tax_upto200k"]) / df["tax_classes"]
df = df.drop(columns="tax_upto200k")

# permit shares in % of residents (FSO total, so they add up to exactly 100)
for group in ["permit_B", "permit_C", "permit_L", "permit_asylum", "permit_intl", "permit_other"]:
    df["share_" + group.removeprefix("permit_")] = 100 * df[group] / df["statpop_total"]

# three-part split (in logs they add up to log tax per resident):
#   filers/resident: who files at all (people taxed at source don't)
#   payers/filer:    who earns enough to pay federal tax
#   tax/payer:       how much each one pays (= tax_per_taxpayer)
df["filers_per_capita"] = df["filers"] / df["population"]
df["payers_per_filer"] = df["taxpayers"] / df["filers"]

# German + French nationals, a first proxy for high-skilled EU immigrants
# (before I had the nationality groups). Missing if either one is hidden.
df["neighbour_share_foreign"] = df["german_share_foreign"] + df["french_share_foreign"]
df["neighbour_share_pop"] = df["neighbour_share_foreign"] * df["foreign_share"] / 100

# nationality groups in % of residents (the five add up to the foreign share)
for group in nat_groups:
    df[group] = 100 * df[group] / df["statpop_nat_total"]


# 9. What is missing (for the data section of the paper)
print(f"Communes in final table : {len(df)}")
print(f"Typology rows merged in 2025 (label of first part kept): {n_dup}")
print("\nMissing values (communes, share of Swiss population):")
for col in df.columns[df.isna().any()]:
    n_miss = df[col].isna().sum()
    pop_share = df.loc[df[col].isna(), "population"].sum() / df["population"].sum()
    print(f"  {col:<20}: {n_miss:4d}  ({pop_share:.1%})")
print("\nSocial assistance status:")
print(df["sa_status"].value_counts().to_string())

# permit file vs population file: both STATPOP 2022, a few small differences (land swaps)
diff_pop = df["statpop_total"] != df["population"]
diff_for = (df["statpop_total"] - df["swiss"]) != df["foreigners"]
print(f"\nPermit file vs population file: total differs in {diff_pop.sum()} communes "
      f"(max {(df['statpop_total'] - df['population']).abs().max()} persons); "
      f"foreigners differ in {diff_for.sum()} communes "
      f"({df['foreigners'].isna().sum()} of them hidden in the population file)")

# key figures vs class sheets: the sheets hide small cells, so they can only be lower
gap_payers = df["taxpayers"] - df["taxpayers_classes"]
gap_tax = df["tax_total"] - df["tax_classes"]
print(f"\nKey figures vs income-class sheets: taxpayers higher in {(gap_payers > 0).sum()} communes "
      f"(national gap {gap_payers.sum():+,.0f}, {gap_payers.sum() / df['taxpayers'].sum():+.3%}); "
      f"tax higher in {(gap_tax > 1).sum()} communes "
      f"(national gap {gap_tax.sum() / df['tax_total'].sum():+.3%})")

# 10. Checks
assert df["code"].is_unique, "a commune appears twice"
assert len(df) == len(communes_2025), "not 2,115 communes"
assert 8.7e6 < df["population"].sum() < 9.0e6, "population should be about 8.8 million"
for col in ["foreign_share", "share_under20", "share_65plus", "sa_rate",
            "german_share_foreign", "french_share_foreign", "share_single_family",
            "tax_burden_100k", "tax_burden_200k", "tax_share_top"]:
    assert df[col].dropna().between(0, 100).all(), f"{col} outside 0-100"
assert (df["tax_total"] > 0).all(), "tax missing or not positive"
# the three checks named in the paper (section 4.2)
assert df["taxpayers"].sum() == 4_060_583, "taxpayers differ from ESTV's national total"
assert np.isclose(df["filers_per_capita"] * df["payers_per_filer"] * df["tax_per_taxpayer"],
                  df["tax_per_capita"]).all(), "tax split does not multiply back"
nat_gap = (df[nat_groups].sum(axis=1) - df["foreign_share"]).abs()
assert nat_gap.dropna().max() < 0.06, "nationality groups do not add up to the foreign share"
print("\nAll checks passed.")

# columns only needed for the checks above
df = df.drop(columns=["tax_classes", "taxpayers_classes", "statpop_nat_total", "foreigners_nat"])
df.to_csv(PROCESSED / "communes_2022.csv", index=False, encoding="utf-8-sig")
print(f"Saved -> {PROCESSED / 'communes_2022.csv'}")
