#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import unicodedata
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr
from shapely.geometry import box
from sklearn.metrics import mean_squared_error

BASE_DIR = Path(__file__).resolve().parent  # same folder as this script

BOUND_DIR  = BASE_DIR / "boundaries"
CLIP_DIR   = BASE_DIR / "clipped"
GRID_DIR   = BASE_DIR / "grid"
KDE_DIR    = BASE_DIR / "kde_tables"
FIG_DIR    = BASE_DIR / "kde_figs"

for d in (BOUND_DIR, CLIP_DIR, GRID_DIR, KDE_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def step1_extract_boundaries():
    # ---- EDIT: paths to your source boundary shapefiles ----
    GISCO_LAU = Path("data/source_boundaries/LAU_RG_01M_2024_3035.shp")
    ONS_LAD   = Path("data/source_boundaries/London_GLA_Boundary.shp")
    # ---------------------------------------------------------

    EU_CITIES = [
        ("Amsterdam", "NL"),
        ("Copenhagen", "DK"),
        ("Madrid",    "ES"),
        ("Brno",      "CZ"),
    ]

    LONDON_BOROUGHS = {
        "City of London", "Camden", "Greenwich", "Hackney", "Hammersmith and Fulham",
        "Islington", "Kensington and Chelsea", "Lambeth", "Lewisham", "Southwark",
        "Tower Hamlets", "Wandsworth", "Westminster", "Barking and Dagenham", "Barnet",
        "Bexley", "Brent", "Bromley", "Croydon", "Ealing", "Enfield", "Haringey",
        "Harrow", "Havering", "Hillingdon", "Hounslow", "Kingston upon Thames",
        "Merton", "Newham", "Redbridge", "Richmond upon Thames", "Sutton", "Waltham Forest",
    }

    ALIASES = {
        ("Copenhagen", "DK"): ["københavn", "copenhagen"],
        ("Amsterdam",  "NL"): ["amsterdam"],
        ("Madrid",     "ES"): ["madrid"],
        ("Brno",       "CZ"): ["brno"],
    }

    def _norm(s):
        if pd.isna(s):
            return ""
        return "".join(
            c for c in unicodedata.normalize("NFKD", str(s))
            if unicodedata.category(c) != "Mn"
        ).lower()

    def _find_city(df, city, cc):
        for alias in ALIASES[(city, cc)]:
            q = df[(df["_cntr"] == cc) & (df["_name_norm"] == _norm(alias))]
            if not q.empty:
                return q
        for alias in ALIASES[(city, cc)]:
            q = df[(df["_cntr"] == cc) & (df["_name_norm"].str.contains(_norm(alias), na=False))]
            if not q.empty:
                return q
        return gpd.GeoDataFrame(columns=df.columns, geometry="geometry", crs=df.crs)

    # 1A – EU cities via GISCO LAU
    lau = gpd.read_file(GISCO_LAU)
    NAME_COL = (
        "NAME_LATN" if "NAME_LATN" in lau.columns
        else ("LAU_NAME" if "LAU_NAME" in lau.columns else None)
    )
    if not NAME_COL:
        raise ValueError(f"No name column found in LAU. Columns: {lau.columns.tolist()}")
    if "CNTR_CODE" not in lau.columns:
        raise ValueError("Expected CNTR_CODE in LAU file.")

    lau["_name_norm"] = lau[NAME_COL].fillna("").apply(_norm)
    lau["_cntr"]      = lau["CNTR_CODE"]

    for city, cc in EU_CITIES:
        hit = _find_city(lau, city, cc)
        if hit.empty:
            print(f"⚠️  No LAU match for {city} ({cc}).")
            continue
        out_path = BOUND_DIR / f"{city.lower()}_boundary.gpkg"
        hit[[NAME_COL, "GISCO_ID", "CNTR_CODE", "geometry"]].copy().to_file(
            out_path, layer="boundary", driver="GPKG"
        )
        print(f"✅ Saved {city}: {out_path.relative_to(BASE_DIR)}")

    # 1B – London via ONS LAD
    lad = gpd.read_file(ONS_LAD)
    name_fields = [c for c in lad.columns if c.endswith("NM")]
    NAME_F = name_fields[0] if name_fields else None
    if not NAME_F:
        raise ValueError(f"No LAD name field found. Columns: {lad.columns.tolist()}")

    lad["_name_norm"] = lad[NAME_F].fillna("").apply(_norm)
    boros = lad[lad[NAME_F].isin(LONDON_BOROUGHS)].copy()
    if boros.empty:
        boros = lad[lad["_name_norm"].isin({_norm(x) for x in LONDON_BOROUGHS})].copy()
    if boros.empty:
        raise ValueError("Could not find London boroughs in LAD file.")

    boros[[NAME_F, "geometry"]].to_file(
        BOUND_DIR / "london_boroughs.gpkg", layer="boroughs", driver="GPKG"
    )
    gl = boros.dissolve(by=lambda _: 1, as_index=False)
    gl[NAME_F] = "Greater London"
    gl[[NAME_F, "geometry"]].to_file(
        BOUND_DIR / "london_greater_boundary.gpkg", layer="boundary", driver="GPKG"
    )
    print(f"✅ Saved London boundaries → boundaries/")


def step2_clip_pois():
    # ---- EDIT: paths to raw GM and Registry parquets ----
    POI = {
        "amsterdam": {
            "gm":  Path("data/gm/netherlands/gm_nl_broad_cat.parquet"),
            "reg": Path("data/registry/netherlands/nl_reg_broad_cat.parquet"),
        },
        "copenhagen": {
            "gm":  Path("data/gm/denmark/gm_dk_broad_cat.parquet"),
            "reg": Path("data/registry/denmark/denmark_reg_broad_cat.parquet"),
        },
        "madrid": {
            "gm":  Path("data/gm/spain/gm_spn_broad_cat.geoparquet"),
            "reg": Path("data/registry/madrid/madrid_reg_broad_cat.geoparquet"),
        },
        "brno": {
            "gm":  Path("data/gm/czech_republic/gm_brno_broad_cat.geoparquet"),
            "reg": Path("data/registry/brno/brno_registry_broad_cat.parquet"),
        },
        "london": {
            "gm":  Path("data/gm/england/gm_uk_broad_cat.geoparquet"),
            "reg": Path("data/registry/uk/fhrs_filtered_broad_cat.geoparquet"),
        },
    }
    # -----------------------------------------------------

    for city, cfg in POI.items():
        print(f"\n📍 {city}")
        bdy_path = BOUND_DIR / (
            "london_greater_boundary.gpkg" if city == "london"
            else f"{city}_boundary.gpkg"
        )
        bdy      = gpd.read_file(bdy_path)
        gm       = gpd.read_parquet(cfg["gm"]).to_crs(bdy.crs)
        reg      = gpd.read_parquet(cfg["reg"]).to_crs(bdy.crs)
        gm_clip  = gpd.clip(gm, bdy)
        reg_clip = gpd.clip(reg, bdy)
        gm_out   = CLIP_DIR / f"{city}_gm_clipped.parquet"
        reg_out  = CLIP_DIR / f"{city}_reg_clipped.parquet"
        gm_clip.to_parquet(gm_out, index=False)
        reg_clip.to_parquet(reg_out, index=False)
        print(f"✅ {gm_out.name}  ({len(gm_clip)} pts)")
        print(f"✅ {reg_out.name} ({len(reg_clip)} pts)")

    print("\nDone.")

def step3_make_grid():
    CITIES = ["amsterdam", "copenhagen", "madrid", "brno", "london"]
    CELL   = 100  # metres

    def _make_grid(bdy_gdf, cell):
        minx, miny, maxx, maxy = bdy_gdf.total_bounds
        xs    = np.arange(minx, maxx, cell)
        ys    = np.arange(miny, maxy, cell)
        cells = [box(x, y, x + cell, y + cell) for y in ys for x in xs]
        grid  = gpd.GeoDataFrame({"rowcol": range(len(cells))}, geometry=cells, crs=bdy_gdf.crs)
        grid  = gpd.overlay(grid, bdy_gdf[["geometry"]], how="intersection", keep_geom_type=True)
        minx, miny, _, _ = bdy_gdf.total_bounds
        grid["col"] = ((grid.bounds.minx - minx) // cell).astype(int)
        grid["row"] = ((grid.bounds.miny - miny) // cell).astype(int)
        return grid

    for city in CITIES:
        bdy_path = BOUND_DIR / (
            "london_greater_boundary.gpkg" if city == "london"
            else f"{city}_boundary.gpkg"
        )
        bdy = gpd.read_file(bdy_path)
        if bdy.crs is None:
            raise ValueError(f"{city}: boundary CRS missing.")
        grid = _make_grid(bdy, CELL)
        out  = GRID_DIR / f"{city}_grid_100m.parquet"
        grid.to_parquet(out, index=False)
        print(f"✅ {city}: {out.name} ({len(grid)} cells)")


def step4_kde_on_grid():
    CITIES    = ["amsterdam", "copenhagen", "madrid", "brno", "london"]
    CELL      = 100   # metres
    BANDWIDTH = 800   # metres (≈ neighbourhood scale)
    SIGMA     = max(BANDWIDTH / CELL, 0.001)

    def _counts_to_kde(counts, inside_mask, sigma):
        smooth_counts = gaussian_filter(counts.astype(float), sigma=sigma, mode="constant", cval=0.0)
        smooth_mask   = gaussian_filter(inside_mask.astype(float), sigma=sigma, mode="constant", cval=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            kde = np.where(smooth_mask > 1e-9, smooth_counts / smooth_mask, 0.0)
        return kde

    def _summarize(series, name):
        q = np.nanquantile(series, [0.05, 0.25, 0.5, 0.75, 0.95]) if len(series) > 0 else [np.nan] * 5
        return pd.Series({
            f"{name}_mean": np.nanmean(series), f"{name}_std": np.nanstd(series),
            f"{name}_p05": q[0], f"{name}_p25": q[1], f"{name}_p50": q[2],
            f"{name}_p75": q[3], f"{name}_p95": q[4], f"{name}_sum": np.nansum(series),
        })

    for city in CITIES:
        print(f"\n📍 {city}")

        grid = gpd.read_parquet(GRID_DIR / f"{city}_grid_100m.parquet")
        gm   = gpd.read_parquet(CLIP_DIR / f"{city}_gm_clipped.parquet").to_crs(grid.crs)
        reg  = gpd.read_parquet(CLIP_DIR / f"{city}_reg_clipped.parquet").to_crs(grid.crs)

        gm_join  = gpd.sjoin(gm,  grid[["row", "col", "geometry"]], how="left", predicate="within")
        reg_join = gpd.sjoin(reg, grid[["row", "col", "geometry"]], how="left", predicate="within")

        gm_counts  = gm_join.groupby(["row", "col"]).size().rename("gm_cnt").reset_index()
        reg_counts = reg_join.groupby(["row", "col"]).size().rename("reg_cnt").reset_index()

        nrows = grid["row"].max() + 1
        ncols = grid["col"].max() + 1
        idx   = pd.MultiIndex.from_product([range(nrows), range(ncols)], names=["row", "col"])

        df = pd.DataFrame(index=idx).reset_index()
        df = df.merge(gm_counts,  on=["row", "col"], how="left")
        df = df.merge(reg_counts, on=["row", "col"], how="left")
        df["gm_cnt"]  = df["gm_cnt"].fillna(0).astype(int)
        df["reg_cnt"] = df["reg_cnt"].fillna(0).astype(int)

        cell_exists = (
            grid.groupby(["row", "col"]).size()
            .reindex(idx, fill_value=0)
            .to_numpy().reshape(nrows, ncols)
        )
        inside  = cell_exists > 0
        gm_mat  = df.pivot(index="row", columns="col", values="gm_cnt").to_numpy().reshape(nrows, ncols)
        reg_mat = df.pivot(index="row", columns="col", values="reg_cnt").to_numpy().reshape(nrows, ncols)

        kde_gm   = _counts_to_kde(gm_mat  * inside, inside, SIGMA)
        kde_reg  = _counts_to_kde(reg_mat * inside, inside, SIGMA)
        kde_diff = kde_gm - kde_reg

        df["kde_gm"]   = kde_gm.flatten()
        df["kde_reg"]  = kde_reg.flatten()
        df["kde_diff"] = kde_diff.flatten()
        df["inside"]   = cell_exists.flatten().astype(int)

        df_in    = df[df["inside"] == 1].copy()
        grid_min = grid[["row", "col", "geometry"]].drop_duplicates()
        grid_kde = grid_min.merge(
            df_in[["row", "col", "kde_gm", "kde_reg", "kde_diff", "gm_cnt", "reg_cnt"]],
            on=["row", "col"], how="left",
        )
        grid_kde = gpd.GeoDataFrame(grid_kde, geometry="geometry", crs=grid.crs)

        mask = (df_in["kde_gm"] + df_in["kde_reg"]) > 0
        if mask.sum() >= 2:
            r, _  = pearsonr(df_in.loc[mask, "kde_gm"], df_in.loc[mask, "kde_reg"])
            rmse  = np.sqrt(mean_squared_error(df_in.loc[mask, "kde_gm"], df_in.loc[mask, "kde_reg"]))
        else:
            r, rmse = np.nan, np.nan

        summary = pd.concat([
            _summarize(df_in["kde_gm"],   "kde_gm"),
            _summarize(df_in["kde_reg"],  "kde_reg"),
            _summarize(df_in["kde_diff"], "kde_diff"),
            pd.Series({"pearson_r": r, "rmse": rmse,
                       "n_cells": len(df_in), "cell_size_m": CELL, "bandwidth_m": BANDWIDTH}),
        ])

        grid_kde.to_parquet(KDE_DIR / f"{city}_grid_kde_100m.parquet", index=False)
        df_in.to_csv(KDE_DIR / f"{city}_kde_cells_100m.csv", index=False)
        summary.to_frame(name=city).T.to_csv(KDE_DIR / f"{city}_kde_summary.csv", index=False)

        r_str    = "NA" if pd.isna(r)    else f"{r:.3f}"
        rmse_str = "NA" if pd.isna(rmse) else f"{rmse:.2f}"
        print(f"✅ {city}: r={r_str}, RMSE={rmse_str}, n_cells={len(df_in)}")

def step5_plot_kde_maps():
    CITIES = ["amsterdam", "copenhagen", "madrid", "brno", "london"]

    # Visual settings
    DPI            = 300
    KDE_CMAP       = "viridis"
    DIFF_CMAP      = "RdBu_r"
    SIMILAR_PCT    = 40       # ±40 % treated as "similar"
    MASK_MODE      = "quantile"   # "quantile" | "value" | None
    MASK_Q         = 0.40
    MASK_VAL       = 1e-6
    SHOW_AGREEMENT = True
    BOUNDARY_LW    = 1.2
    AGREE_COLORS   = {
        "GM higher":       "#1f77b4",
        "Registry higher": "#ff7f0e",
        "Similar":         "#9e9e9e",
    }

    def _read_boundary(city, target_crs):
        fname = "london_greater_boundary.gpkg" if city == "london" else f"{city}_boundary.gpkg"
        path  = BOUND_DIR / fname
        if not path.exists():
            return None
        b = gpd.read_file(path)
        b = b[b.geometry.notnull()].copy()
        if len(b) == 0:
            return None
        b = b.dissolve()
        if b.crs is None:
            b = b.set_crs("EPSG:3035")
        return b.to_crs(target_crs)

    def _overlay_boundary(ax, bdy):
        if bdy is None:
            return
        bdy.boundary.plot(ax=ax, color="black", linewidth=BOUNDARY_LW, alpha=1.0, zorder=10)

    def _apply_mask(gdf):
        mask = np.zeros(len(gdf), dtype=bool)
        if MASK_MODE == "quantile":
            combined = np.concatenate([gdf["kde_gm"].to_numpy(), gdf["kde_reg"].to_numpy()])
            thr  = float(np.nanquantile(combined, MASK_Q))
            mask = (gdf["kde_gm"] <= thr) & (gdf["kde_reg"] <= thr)
        elif MASK_MODE == "value":
            mask = (gdf["kde_gm"] <= MASK_VAL) & (gdf["kde_reg"] <= MASK_VAL)
        return gdf.loc[~mask].copy()

    for city in CITIES:
        print(f"\n▶ {city}")
        parquet = KDE_DIR / f"{city}_grid_kde_100m.parquet"
        if not parquet.exists():
            print(f"   ⚠️  KDE parquet not found, skipping.")
            continue

        gdf = gpd.read_parquet(parquet)
        gdf = gdf.rename(columns={c: c.strip() for c in gdf.columns})
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:3035")

        boundary = _read_boundary(city, gdf.crs)

        gdf["kde_diff"] = gdf["kde_gm"] - gdf["kde_reg"]
        if SHOW_AGREEMENT:
            eps = 1e-12
            gdf["pct_diff"]  = 100.0 * (gdf["kde_gm"] - gdf["kde_reg"]) / (gdf["kde_reg"] + eps)
            gdf["agree_cls"] = np.select(
                [gdf["pct_diff"] > SIMILAR_PCT,
                 gdf["pct_diff"] < -SIMILAR_PCT,
                 np.abs(gdf["pct_diff"]) <= SIMILAR_PCT],
                ["GM higher", "Registry higher", "Similar"],
                default="Similar",
            )

        g = _apply_mask(gdf)

        vmin      = float(np.nanmin([g["kde_gm"].min(), g["kde_reg"].min()]))
        vmax      = float(np.nanmax([g["kde_gm"].max(), g["kde_reg"].max()]))
        dmax      = float(np.nanmax(np.abs(g["kde_diff"])))
        diff_norm = TwoSlopeNorm(vmin=-dmax, vcenter=0.0, vmax=dmax)

        if SHOW_AGREEMENT:
            order = ["GM higher", "Registry higher", "Similar"]
            g["agree_cls"]   = pd.Categorical(g["agree_cls"], categories=order, ordered=True)
            g["agree_color"] = g["agree_cls"].map(AGREE_COLORS)

        ncols = 4 if SHOW_AGREEMENT else 3
        fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 6))
        plot_kw   = dict(edgecolor="none", linewidth=0.0)

        g.plot(column="kde_gm",   ax=axes[0], cmap=KDE_CMAP,  vmin=vmin, vmax=vmax, legend=True, **plot_kw)
        _overlay_boundary(axes[0], boundary)
        axes[0].set_title("KDE (Google Maps)"); axes[0].axis("off")

        g.plot(column="kde_reg",  ax=axes[1], cmap=KDE_CMAP,  vmin=vmin, vmax=vmax, legend=True, **plot_kw)
        _overlay_boundary(axes[1], boundary)
        axes[1].set_title("KDE (Registry)"); axes[1].axis("off")

        g.plot(column="kde_diff", ax=axes[2], cmap=DIFF_CMAP, norm=diff_norm, legend=True, **plot_kw)
        _overlay_boundary(axes[2], boundary)
        axes[2].set_title("Difference (GM − REG)"); axes[2].axis("off")

        if SHOW_AGREEMENT:
            g.plot(ax=axes[3], color=g["agree_color"], **plot_kw)
            _overlay_boundary(axes[3], boundary)
            axes[3].set_title(f"Agreement (±{SIMILAR_PCT}% = similar)"); axes[3].axis("off")
            handles = [mpatches.Patch(color=AGREE_COLORS[k], label=k) for k in order]
            axes[3].legend(handles=handles, loc="upper right", frameon=True)

        summary_csv = KDE_DIR / f"{city}_kde_summary.csv"
        if summary_csv.exists():
            sm       = pd.read_csv(summary_csv)
            r_val    = sm.loc[0, "pearson_r"]
            rmse_val = sm.loc[0, "rmse"]
            r_str    = "NA" if pd.isna(r_val)    else f"{r_val:.3f}"
            rmse_str = "NA" if pd.isna(rmse_val) else f"{rmse_val:.2f}"
            plt.suptitle(f"{city.title()} — Pearson r={r_str}, RMSE={rmse_str}", fontsize=13)

        plt.tight_layout()
        out_png = FIG_DIR / f"{city}_kde_finalised.png"
        plt.savefig(out_png, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved: kde_figs/{out_png.name}")

    print("\nAll done.")


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1 – Extract city boundaries")
    print("=" * 60)
    step1_extract_boundaries()

    print("\n" + "=" * 60)
    print("STEP 2 – Clip POIs to boundaries")
    print("=" * 60)
    step2_clip_pois()

    print("\n" + "=" * 60)
    print("STEP 3 – Build 100 m grid")
    print("=" * 60)
    step3_make_grid()

    print("\n" + "=" * 60)
    print("STEP 4 – KDE on grid + export stats")
    print("=" * 60)
    step4_kde_on_grid()

    print("\n" + "=" * 60)
    print("STEP 5 – Plot KDE comparison maps")
    print("=" * 60)
    step5_plot_kde_maps()
