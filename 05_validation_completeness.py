#!/usr/bin/env python3

import logging
import gc
from pathlib import Path
from multiprocess import Pool
import pandas as pd
import geopandas as gpd

OUTPUT_CRS     = "EPSG:28992"
MAX_DISTANCE_M = 50
NUM_PROCESSES  = 5

OUTPUT_DIR_TABLES = Path("outputs/tables")
LOG_FILE          = Path("outputs/logs/07_validation_completeness.log")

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

def compute_completeness(region_name):
       out_path = OUTPUT_DIR_TABLES / f"completeness_{region_name.lower().replace(' ', '_')}.parquet"

    if out_path.exists():
        logging.info(f"Skipping {region_name} — output already exists at {out_path}")
        return pd.read_parquet(out_path).to_dict(orient="records")[0]

    try:
        paths    = REGIONS[region_name]
        gdf_ref  = gpd.read_parquet(paths["registry"])
        gdf_eval = gpd.read_parquet(paths["google"])

        if gdf_ref.crs is None:
            gdf_ref = gdf_ref.set_crs(OUTPUT_CRS)
        else:
            gdf_ref = gdf_ref.to_crs(OUTPUT_CRS)

        gdf_eval = gdf_eval.to_crs(OUTPUT_CRS)
        logging.info(f"{region_name}: registry={len(gdf_ref):,}, google={len(gdf_eval):,}")

        # Registry → Google
        match_ref_to_eval = gpd.sjoin_nearest(
            gdf_ref.reset_index(), gdf_eval,
            how="left", max_distance=MAX_DISTANCE_M, distance_col="dist"
        ).drop_duplicates(subset="index")
        found_in_eval = match_ref_to_eval["index_right"].notna().sum()

        # Google → Registry
        match_eval_to_ref = gpd.sjoin_nearest(
            gdf_eval.reset_index(), gdf_ref,
            how="left", max_distance=MAX_DISTANCE_M, distance_col="dist"
        ).drop_duplicates(subset="index")
        found_in_ref = match_eval_to_ref["index_right"].notna().sum()

        total_ref  = len(gdf_ref)
        total_eval = len(gdf_eval)

        row = {
            "Region":                                region_name,
            "Registry Total (D_ref)":                total_ref,
            "Google Total (D_eval)":                 total_eval,
            "D_ref found in D_eval (count)":         int(found_in_eval),
            "D_eval found in D_ref (count)":         int(found_in_ref),
            "D_ref found in D_eval (proportion)":    round(found_in_eval / total_ref,  3),
            "D_eval found in D_ref (proportion)":    round(found_in_ref  / total_eval, 3),
        }

        pd.DataFrame([row]).to_parquet(out_path, index=False)
        logging.info(
            f"{region_name}: D_ref→D_eval={row['D_ref found in D_eval (proportion)']}, "
            f"D_eval→D_ref={row['D_eval found in D_ref (proportion)']}"
        )

        del gdf_ref, gdf_eval, match_ref_to_eval, match_eval_to_ref
        gc.collect()

        return row

    except Exception as e:
        logging.error(f"Error processing {region_name}: {e}")
        return None

if __name__ == "__main__":

    # 1. Compute completeness for all regions in parallel
    with Pool(processes=NUM_PROCESSES) as pool:
        results = pool.map(compute_completeness, list(REGIONS.keys()))

    results = [r for r in results if r is not None]

    # 2. Build and save summary table
    df_summary = pd.DataFrame(results, columns=[
        "Region",
        "Registry Total (D_ref)",
        "Google Total (D_eval)",
        "D_ref found in D_eval (count)",
        "D_eval found in D_ref (count)",
        "D_ref found in D_eval (proportion)",
        "D_eval found in D_ref (proportion)",
    ])

    out_path = OUTPUT_DIR_TABLES / "completeness_summary.csv"
    df_summary.to_csv(out_path, index=False)
    logging.info(f"Completeness summary saved: {out_path}")
    print(df_summary.to_string(index=False))
