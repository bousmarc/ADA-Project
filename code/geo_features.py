"""
code/geo_features.py

Step 1 of the pipeline: where each commune is (centre point, distance to the
national border) and simplified shapes for the maps. This is the only script
that needs geopandas; reading the swisstopo file takes 1-2 minutes.

Input : data/raw/swissBOUNDARIES3D_1_5_LV95_LN02.gdb (swisstopo, open data)
        data/raw/population_2022.csv (for the 2025 commune list)
Output: data/processed/commune_geo.csv
        (code, x_lv95, y_lv95, border_km, border_commune, geo_approx)
        data/processed/commune_shapes.gpkg (communes, lakes, canton borders)

Coordinates are Swiss LV95 in metres (x = east, y = north).

Run from the project folder: python code/geo_features.py
"""

import geopandas as gpd
import pandas as pd
import shapely

import helpers
from helpers import PROCESSED, RAW

PROCESSED.mkdir(parents=True, exist_ok=True)
GDB = RAW / "swissBOUNDARIES3D_1_5_LV95_LN02.gdb"
communes_2025 = helpers.communes_2025()


# 1. Commune polygons
# The swisstopo file already uses the commune list of 1 Jan 2026, but my data use
# the list of 6 Apr 2025. A few communes merged in between, so they only exist as
# one merged polygon: they get the position of the whole (geo_approx = 1).
# Moutier only changed canton (BE -> JU), same territory.
LATER_CHANGES = {           # 2025 commune number -> 2026 polygon number
    2016: 2056, 2027: 2056,     # Fétigny, Ménières -> Fétigny-Ménières
    2278: 2275,                 # Ulmiz -> Murten
    2520: 2525, 2529: 2525,     # Halten, Oekingen -> Kriegstetten
    4122: 4095,                 # Villnachern -> Brugg
    700: 6831,                  # Moutier BE -> JU
}

com = gpd.read_file(GDB, layer="TLM_HOHEITSGEBIET")
com = com[com["ICC"] == "CH"]                   # drop Liechtenstein, Büsingen, Campione
com = com.set_crs(2056, allow_override=True)
lakes = com[com["BFS_NUMMER"] >= 9000]          # lakes with no commune, kept for the maps

# lakes and jointly owned land (e.g. "Staatswald Galm") have no residents, so drop them
wanted = {LATER_CHANGES.get(c, c) for c in communes_2025}
not_used = com.loc[~com["BFS_NUMMER"].isin(wanted), ["BFS_NUMMER", "NAME", "EINWOHNERZAHL"]]
assert (not_used["EINWOHNERZAHL"] == 0).all(), "a populated area is not matched to a commune"
com = com[com["BFS_NUMMER"].isin(wanted)]
assert com["BFS_NUMMER"].is_unique, "a commune has several polygons"


# 2. National border = outline of Switzerland (incl. borders in lakes and with Liechtenstein)
land = gpd.read_file(GDB, layer="TLM_LANDESGEBIET").set_crs(2056, allow_override=True)
switzerland = shapely.force_2d(land.loc[land["ICC"] == "CH", "geometry"].union_all())
# simplifying to 5 m barely changes distances but makes them much faster to compute
border = switzerland.boundary.simplify(5)
shapely.prepare(border)


# 3. Position and border distance of each polygon
shapes = shapely.force_2d(com.geometry.to_numpy())
centroid = shapely.centroid(shapes)
outline = shapely.simplify(shapely.boundary(shapes), 5)
geo = pd.DataFrame({
    "polygon": com["BFS_NUMMER"].astype(int).to_numpy(),
    "x_lv95": shapely.get_x(centroid).round(0),
    "y_lv95": shapely.get_y(centroid).round(0),
    "border_km": (shapely.distance(centroid, border) / 1000).round(2),   # centre -> border
    "border_commune": shapely.dwithin(outline, border, 20).astype(int),  # touches the border
})


# 4. Back to the 2025 commune list
out = pd.DataFrame({"code": sorted(communes_2025)})
out["polygon"] = out["code"].map(lambda c: LATER_CHANGES.get(c, c))
out = out.merge(geo, on="polygon", how="left")
out["geo_approx"] = out.duplicated("polygon", keep=False).astype(int)   # shares a polygon
out = out.drop(columns="polygon")

assert len(out) == len(communes_2025) and out["code"].is_unique
assert out.notna().all().all(), "a commune without geographic data"
assert out["x_lv95"].between(2_480_000, 2_840_000).all(), "x outside Switzerland"
assert out["y_lv95"].between(1_070_000, 1_300_000).all(), "y outside Switzerland"
assert (out["border_km"] >= 0).all()

print(f"Communes: {len(out)} | approximate position: {out['geo_approx'].sum()} | "
      f"border communes: {out['border_commune'].sum()}")
out.to_csv(PROCESSED / "commune_geo.csv", index=False, encoding="utf-8-sig")
print(f"Saved -> {PROCESSED / 'commune_geo.csv'}")


# 5. Shapes for the maps (communes, lakes, canton borders), simplified to 100 m
# so the file stays small; you can't see the difference at figure size
SHAPES = PROCESSED / "commune_shapes.gpkg"
SHAPES.unlink(missing_ok=True)
polygon_of = dict(zip(com["BFS_NUMMER"].astype(int), shapes))
shapes_2025 = gpd.GeoDataFrame(
    {"code": sorted(communes_2025)},
    geometry=[polygon_of[LATER_CHANGES.get(c, c)] for c in sorted(communes_2025)], crs=2056)
shapes_2025.geometry = shapes_2025.geometry.simplify(100)
shapes_2025.to_file(SHAPES, layer="communes")

lakes_2d = gpd.GeoDataFrame(geometry=shapely.force_2d(lakes.geometry.to_numpy()), crs=2056)
lakes_2d.geometry = lakes_2d.geometry.simplify(100)
lakes_2d.to_file(SHAPES, layer="lakes")

cantons = gpd.read_file(GDB, layer="TLM_KANTONSGEBIET").set_crs(2056, allow_override=True)
cantons = cantons[cantons["ICC"] == "CH"]
canton_lines = gpd.GeoDataFrame(geometry=shapely.force_2d(cantons.geometry.boundary.to_numpy()), crs=2056)
canton_lines.geometry = canton_lines.geometry.simplify(100)
canton_lines.to_file(SHAPES, layer="canton_borders")
assert len(shapes_2025) == len(communes_2025)
print(f"Saved -> {SHAPES} ({SHAPES.stat().st_size / 1e6:.1f} MB)")
