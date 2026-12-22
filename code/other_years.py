"""
code/other_years.py

Step 3 of the pipeline: data for years other than 2022, only used to test the
2022 results over time (notebook over_time). Both on the 2025 commune list.

A. Later years: 2023 tax and 2023-2024 SA and foreign residents, to check the
   2022 models on data I never used to make a choice.
   Output: data/processed/outcomes_later_years.csv
B. Panel 2011-2022: same variables every year, for the within-commune analysis.
   Output: data/processed/panel_2011_2022.csv (2,115 communes x 12 years)

Notes:
  - population and SA: the FSO gives every year on the 2025 list already
  - tax: each ESTV year uses that year's commune list (2,551 communes in 2011),
    so it is moved to 2025 with the 2011-2025 mutation register. ESTV gives tax
    in CHF millions up to 2019 and in CHF from 2020.
  - SA 2024 has FSO estimates for about half the communes (flagged). I don't use
    2025 (Geneva and Zug missing), and the panel stops in 2022, my main year.

Run after clean_merge.py: python code/other_years.py (about 15 seconds)
"""

import numpy as np
import pandas as pd

import helpers
from helpers import PROCESSED, RAW, SECRET, read_key_figures, read_map_explorer, to_numbers

communes_2025 = helpers.communes_2025()


# A. Later years (2023 and 2024)
def read_sa_later(year):
    """SA 2023 or 2024, with flags for hidden values and FSO estimates"""
    sa = read_map_explorer(f"social_assistance_{year}.csv")
    estimate = f"Taux d'aide sociale {year} - estimation (*=oui)"
    sa = sa.rename(columns={f"Nombre de bénéficiaires de l'aide sociale {year}": f"sa_recipients_{year}",
                            f"Taux d'aide sociale {year}": f"sa_rate_{year}"})
    sa[f"sa_secret_{year}"] = (sa[f"sa_rate_{year}"] == SECRET).astype(int)
    sa[f"sa_estimate_{year}"] = (sa[estimate].fillna("").str.strip() == "*").astype(int)
    sa = to_numbers(sa, [f"sa_recipients_{year}", f"sa_rate_{year}"])
    return sa[["code", f"sa_recipients_{year}", f"sa_rate_{year}", f"sa_secret_{year}", f"sa_estimate_{year}"]]


def read_foreigners(year):
    """foreign residents 2023 or 2024 (from 2023 this includes Ukrainians with
    status S who have been here 12 months)"""
    fr = read_map_explorer(f"foreigners_{year}.csv")
    fr = fr.rename(columns={f"Population résidante permanente étrangère {year}": f"foreigners_{year}",
                            f"Part de la population résidante permanente étrangère {year}": f"foreign_share_{year}"})
    return to_numbers(fr[["code", f"foreigners_{year}", f"foreign_share_{year}"]],
                      [f"foreigners_{year}", f"foreign_share_{year}"])


def build_later_years():
    to_new = helpers.merger_map(communes_2025)

    # tax 2023 (2023 list -> 2025 list)
    payers = read_key_figures("statistik-dbst-np-mit-belastung-2023.xlsx")
    filers = read_key_figures("statistik-dbst-np-mit-und-ohne-belastung-2023.xlsx")
    tax = (filers[["code", "n"]].rename(columns={"n": "filers_2023"})
           .merge(payers[["code", "n", "tax"]].rename(columns={"n": "taxpayers_2023", "tax": "tax_total_2023"}),
                  on="code"))
    tax = helpers.harmonise(tax, ["filers_2023", "taxpayers_2023", "tax_total_2023"], "tax 2023",
                            to_new, communes_2025)

    # population 2023
    pop = read_map_explorer("population_2023.csv")
    pop = pop.rename(columns={"Population résidante permanente 2023": "population_2023"})
    pop = to_numbers(pop[["code", "population_2023"]], ["population_2023"])

    # SA and foreign residents 2023-2024
    sa = read_sa_later(2023).merge(read_sa_later(2024), on="code")
    foreign = read_foreigners(2023).merge(read_foreigners(2024), on="code")

    # merge and check
    for name, table in [("tax", tax), ("population", pop), ("social assistance", sa), ("foreigners", foreign)]:
        assert set(table["code"]) == communes_2025, f"{name} file does not match the 2025 list"

    out = (pd.DataFrame({"code": sorted(communes_2025)})
           .merge(pop, on="code").merge(tax, on="code").merge(sa, on="code").merge(foreign, on="code"))
    out["tax_per_capita_2023"] = out["tax_total_2023"] / out["population_2023"]

    print(f"Communes: {len(out)} | population 2023: {out['population_2023'].sum():,.0f} | "
          f"tax 2023: CHF {out['tax_total_2023'].sum() / 1e6:,.0f} m")
    for year in [2023, 2024]:
        print(f"SA {year}: reported {out[f'sa_rate_{year}'].notna().sum()}, "
              f"secret {out[f'sa_secret_{year}'].sum()}, FSO estimates {out[f'sa_estimate_{year}'].sum()}")

    assert out["code"].is_unique and len(out) == len(communes_2025)
    assert out["population_2023"].notna().all() and 8.8e6 < out["population_2023"].sum() < 9.1e6
    assert out["tax_total_2023"].notna().all() and (out["tax_total_2023"] > 0).all()
    assert (out["filers_2023"] >= out["taxpayers_2023"]).all(), "more payers than filers"
    for year in [2023, 2024]:
        assert out[f"sa_rate_{year}"].dropna().between(0, 100).all(), f"SA rate {year} outside 0-100 %"
        assert out[f"foreign_share_{year}"].dropna().between(0, 100).all(), f"foreign share {year} outside 0-100 %"
    # foreign share = foreigners / population (up to rounding)
    gap = (100 * out["foreigners_2023"] / out["population_2023"] - out["foreign_share_2023"]).abs()
    assert gap.dropna().max() < 0.06, "foreign_share_2023 inconsistent with foreigners / population"
    print(f"Foreign residents: 2023 {out['foreigners_2023'].sum():,.0f}, 2024 {out['foreigners_2024'].sum():,.0f}")

    out.to_csv(PROCESSED / "outcomes_later_years.csv", index=False, encoding="utf-8-sig")
    print(f"Saved -> {PROCESSED / 'outcomes_later_years.csv'}")


# B. Panel 2011-2022
YEARS = range(2011, 2023)


def read_old_key_figures(year, kind):
    """ESTV key figures 2011-2021 (older layout than 2022).
    "mit" = people who pay federal tax, "ohne" = all filers."""
    path = RAW / "estv_2011_2021" / f"statistik-dbst-np-kennzahlen-{kind}-{year}-de.xlsx"
    book = pd.ExcelFile(path)
    sheet = [s for s in book.sheet_names if s.startswith("Gemeinden")][0]
    df = book.parse(sheet)
    df = df[df["Einheit"] == "Total"]             # all households (drops the footnotes too)
    tax = pd.to_numeric(df["snpstbetr"])
    if year <= 2019:
        tax = tax * 1e6                           # CHF millions -> CHF
    return pd.DataFrame({"code": df["gdenr"].astype(int),
                         "n": pd.to_numeric(df["stpf"]),
                         "tax": tax})


def read_tax_panel(year, to_new):
    """filers, taxpayers and tax of one year, on the 2025 list"""
    if year == 2022:
        payers = read_key_figures("statistik-dbst-np-kennzahlen-mit-2022.xlsx")
        filers = read_key_figures("statistik-dbst-np-kennzahlen-ohne-2022.xlsx")
    else:
        payers = read_old_key_figures(year, "mit")
        filers = read_old_key_figures(year, "ohne")
    tax = (filers[["code", "n"]].rename(columns={"n": "filers"})
           .merge(payers[["code", "n", "tax"]].rename(columns={"n": "taxpayers", "tax": "tax_total"}),
                  on="code", validate="1:1"))
    tax = helpers.harmonise(tax, ["filers", "taxpayers", "tax_total"], f"tax {year}", to_new, communes_2025)
    tax["year"] = year
    return tax


def read_population_panel(year):
    """population, foreign share, age, density"""
    pop = read_map_explorer(f"population_{year}.csv")
    pop = pop.rename(columns={
        f"Population résidante permanente {year}": "population",
        f"Population résidante permanente étrangère {year}": "foreigners",
        f"Part de la population résidante permanente étrangère {year}": "foreign_share",
        f"Part de personnes de moins de 20 ans {year}": "share_under20",
        f"Part de personnes des 65 ans ou plus {year}": "share_65plus",
        f"Densité de la population (surface totale) {year}": "density",
    })
    numbers = ["population", "foreigners", "foreign_share", "share_under20", "share_65plus", "density"]
    pop = to_numbers(pop[["code"] + numbers], numbers)
    assert set(pop["code"]) == communes_2025, f"population {year}: not the 2025 list"
    pop["year"] = year
    return pop


def read_sa_panel(year):
    """SA (hidden -> NaN)"""
    sa = read_map_explorer(f"sa_{year}.csv")
    sa = sa.rename(columns={f"Nombre de bénéficiaires de l'aide sociale {year}": "sa_recipients",
                            f"Taux d'aide sociale {year}": "sa_rate"})
    sa = to_numbers(sa[["code", "sa_recipients", "sa_rate"]], ["sa_recipients", "sa_rate"])
    assert set(sa["code"]) == communes_2025, f"social assistance {year}: not the 2025 list"
    sa["year"] = year
    return sa


def read_jobs_panel(year, to_new):
    """jobs (2024 list -> 2025 list), same rule as in clean_merge"""
    jobs = read_map_explorer(f"jobs_{year}.csv")
    sectors = [f"Emplois du secteur {s} {year}" for s in ("primaire", "secondaire", "tertiaire")]
    jobs = to_numbers(jobs, sectors)
    jobs["jobs_total"] = jobs[sectors].sum(axis=1, min_count=1)
    jobs = helpers.harmonise(jobs[["code", "jobs_total"]], ["jobs_total"], f"jobs {year}", to_new, communes_2025)
    jobs["year"] = year
    return jobs


def build_panel():
    # needs the register from 2011, the old tax files use old commune numbers
    to_new = helpers.merger_map(communes_2025, "commune_mutations_2011_2025.xlsx")

    tax = pd.concat([read_tax_panel(year, to_new) for year in YEARS], ignore_index=True)
    print("Federal income tax, CHF billion:",
          (tax.groupby("year")["tax_total"].sum() / 1e9).round(2).to_dict())
    pop = pd.concat([read_population_panel(year) for year in YEARS], ignore_index=True)
    sa = pd.concat([read_sa_panel(year) for year in YEARS], ignore_index=True)
    jobs = pd.concat([read_jobs_panel(year, to_new) for year in YEARS], ignore_index=True)
    nat = helpers.read_nationality_groups(YEARS)

    # one row per commune and year
    static = pd.read_csv(PROCESSED / "communes_2022.csv", encoding="utf-8-sig",
                         usecols=["code", "name", "canton", "major_region", "urban_rural", "language"])
    panel = (pop.merge(sa, on=["code", "year"], how="left", validate="1:1")
                .merge(jobs, on=["code", "year"], how="left", validate="1:1")
                .merge(tax, on=["code", "year"], how="left", validate="1:1")
                .merge(nat, on=["code", "year"], how="left", validate="1:1")
                .merge(static, on="code", how="left", validate="m:1"))

    panel["tax_per_capita"] = panel["tax_total"] / panel["population"]
    panel["log_tax"] = np.log(panel["tax_per_capita"])
    panel["jobs_per_capita"] = panel["jobs_total"] / panel["population"]
    panel["filers_per_capita"] = panel["filers"] / panel["population"]
    # nationality groups in % of residents (STAT-TAB has the same population every year)
    assert (panel["statpop_nat_total"] == panel["population"]).all(), "STAT-TAB population differs"
    for group in helpers.NAT_GROUPS:
        panel[group] = 100 * panel[group] / panel["population"]
    nat_gap = (panel[helpers.NAT_GROUPS].sum(axis=1) - panel["foreign_share"]).abs()
    assert nat_gap.dropna().max() < 0.06, "nationality groups do not add up to the foreign share"
    panel = panel.drop(columns=["statpop_nat_total", "foreigners_nat"])   # only for checks

    first = ["code", "name", "year", "canton", "major_region", "urban_rural", "language"]
    panel = panel[first + [c for c in panel.columns if c not in first]]
    panel = panel.sort_values(["code", "year"]).reset_index(drop=True)

    # checks
    n_years = len(YEARS)
    assert len(panel) == len(communes_2025) * n_years, "not one row per commune and year"
    assert not panel.duplicated(["code", "year"]).any(), "duplicate commune-year"
    assert panel["canton"].notna().all(), "commune without canton"
    totals = panel.groupby("year")["population"].sum()
    assert totals.between(7.8e6, 9.1e6).all(), f"implausible population totals: {totals.to_dict()}"
    for col in ["foreign_share", "share_under20", "share_65plus", "sa_rate"]:
        assert panel[col].dropna().between(0, 100).all(), f"{col} outside 0-100"
    assert (panel["tax_total"] > 0).all(), "a commune-year without tax"
    assert (panel["taxpayers"] <= panel["filers"]).all(), "more taxpayers than filers"

    # the 2022 rows must give the same numbers as communes_2022.csv (built separately)
    cross = pd.read_csv(PROCESSED / "communes_2022.csv", encoding="utf-8-sig").set_index("code")
    p22 = panel[panel["year"] == 2022].set_index("code").loc[cross.index]
    for col in ["population", "foreign_share", "tax_total", "filers", "taxpayers"] + helpers.NAT_GROUPS:
        assert np.allclose(p22[col], cross[col], equal_nan=True), f"2022 {col} differs from communes_2022.csv"
    same_sa = np.isclose(p22["sa_rate"], cross["sa_rate"]) | (p22["sa_rate"].isna() & cross["sa_rate"].isna())
    print(f"2022 rows reproduce communes_2022.csv (SA rate identical in {same_sa.sum()} of {len(cross)} communes)")

    missing = panel.groupby("year")[["foreign_share", "sa_rate", "jobs_total", "tax_total"]].agg(
        lambda s: s.isna().sum())
    print("\nMissing values per year:\n", missing.to_string())

    panel.to_csv(PROCESSED / "panel_2011_2022.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved: {len(panel):,} rows ({len(communes_2025):,} communes x {n_years} years), "
          f"{panel.shape[1]} columns")


if __name__ == "__main__":
    print("=== A. Later years (2023-2024 outcomes)")
    build_later_years()
    print("\n=== B. Panel 2011-2022")
    build_panel()
