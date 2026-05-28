#!/usr/bin/env python3
import logging
import gc
from pathlib import Path
from multiprocess import Pool

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

OUTPUT_CRS    = "EPSG:3857"   # metric CRS for distance calculation
NUM_PROCESSES = 5

OUTPUT_DIR_TABLES = Path("outputs/tables")
LOG_FILE          = Path("outputs/logs/08_validation_nni.log")

REGIONS = {
    "Netherlands": {
        "registry": "data/raw/registry/nl_registry_broad_cat.parquet",
        "google":   "data/raw/google/nl_google_broad_cat.geoparquet",
    },
    "United Kingdom": {
        "registry": "data/raw/registry/uk_registry_broad_cat.geoparquet",
        "google":   "data/raw/google/uk_google_broad_cat.geoparquet",
    },
    "Denmark": {
        "registry": "data/raw/registry/dk_registry_broad_cat.parquet",
        "google":   "data/raw/google/dk_google_broad_cat.geoparquet",
    },
    "Madrid": {
        "registry": "data/raw/registry/madrid_registry_broad_cat.geoparquet",
        "google":   "data/raw/google/spain_google_broad_cat.geoparquet",
    },
    "Brno": {
        "registry": "data/raw/registry/brno_registry_broad_cat.parquet",
        "google":   "data/raw/google/brno_google_broad_cat.geoparquet",
    },
}

LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR_TABLES.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s:%(levelname)s:%(message)s",
    force=True,
)

def calculate_nni(gdf):
    if gdf.empty or len(gdf) < 2:
        return np.nan, np.nan, np.nan

    coords = np.array([(geom.x, geom.y) for geom in gdf.geometry])
    tree   = cKDTree(coords)
    distances, _ = tree.query(coords, k=2)
    r_a = distances[:, 1].mean()

    bounds = gdf.total_bounds
    area   = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
    lambda_density = len(gdf) / area if area > 0 else np.nan
    r_e = 0.5 / np.sqrt(lambda_density) if lambda_density and lambda_density > 0 else np.nan
    nni = r_a / r_e if r_e and r_e > 0 else np.nan

    return r_a, r_e, nni


def compute_nni_region(region_name):
    out_path = OUTPUT_DIR_TABLES / f"nni_{region_name.lower().replace(' ', '_')}.parquet"

    if out_path.exists():
        logging.info(f"Skipping {region_name} — output already exists at {out_path}")
        return pd.read_parquet(out_path)

    try:
        paths   = REGIONS[region_name]
        rows    = []

        for source_name, path in paths.items():
            gdf = gpd.read_parquet(path)
            gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(OUTPUT_CRS)
            logging.info(f"{region_name} [{source_name}]: {len(gdf):,} outlets")

            for category in gdf["main_category"].dropna().unique():
                subset       = gdf[gdf["main_category"] == category]
                r_a, r_e, nni = calculate_nni(subset)
                rows.append({
                    "region":        region_name,
                    "main_category": category,
                    "source":        source_name,
                    "r_a":           round(r_a,  2) if not np.isnan(r_a)  else np.nan,
                    "r_e":           round(r_e,  2) if not np.isnan(r_e)  else np.nan,
                    "NNI":           round(nni, 3)  if not np.isnan(nni)  else np.nan,
                })

            del gdf
            gc.collect()

        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        logging.info(f"{region_name}: {len(df)} rows saved to {out_path}")
        return df

    except Exception as e:
        logging.error(f"Error processing {region_name}: {e}")
        return None

if __name__ == "__main__":

    # 1. Compute NNI for all regions in parallel
    with Pool(processes=NUM_PROCESSES) as pool:
        results = pool.map(compute_nni_region, list(REGIONS.keys()))

    results = [r for r in results if r is not None]
    df_long = pd.concat(results, ignore_index=True)

    # 2. Pivot to wide comparison format (registry vs Google side by side)
    df_wide = df_long.pivot_table(
        index=["region", "main_category"],
        columns="source",
        values=["r_a", "r_e", "NNI"],
    )
    df_wide.columns = [f"{metric}_{src}" for metric, src in df_wide.columns]
    df_wide = df_wide.reset_index()

    ordered_cols = [
        "region", "main_category",
        "r_a_google",   "r_e_google",   "NNI_google",
        "r_a_registry", "r_e_registry", "NNI_registry",
    ]
    df_wide = df_wide.reindex(columns=ordered_cols)

    # 3. Save
    out_path = OUTPUT_DIR_TABLES / "nni_summary.csv"
    df_wide.to_csv(out_path, index=False)
    logging.info(f"NNI summary saved: {out_path}")
    print(df_wide.to_string(index=False))
