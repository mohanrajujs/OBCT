#!/usr/bin/env python3
import logging
import gc
from pathlib import Path
from multiprocess import Pool

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns


OUTPUT_CRS     = "EPSG:28992"
MAX_DISTANCE_M = 30
NUM_PROCESSES  = 5

OUTPUT_DIR_TABLES  = Path("outputs/tables")
OUTPUT_DIR_FIGURES = Path("outputs/figures")
LOG_FILE           = Path("outputs/logs/06_validation_positional_accuracy.log")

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
OUTPUT_DIR_FIGURES.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s:%(levelname)s:%(message)s",
    force=True,
)



def match_region(region_name):
    """
    Perform nearest-neighbour spatial join between registry and Google data
    for one region. Skips processing if output already exists.

    Parameters
    ----------
    region_name : str
        Key in REGIONS dict (e.g. "Netherlands").

    Returns
    -------
    pd.DataFrame or None
        Matched records with columns [region, category, distance_m],
        or None if processing failed.
    """
    out_path = OUTPUT_DIR_TABLES / f"matched_{region_name.lower().replace(' ', '_')}.parquet"

    if out_path.exists():
        logging.info(f"Skipping {region_name} — output already exists at {out_path}")
        return pd.read_parquet(out_path)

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

        matched = gpd.sjoin_nearest(
            gdf_ref, gdf_eval,
            how="inner",
            max_distance=MAX_DISTANCE_M,
            distance_col="distance_m",
        )

        result = (
            matched[["main_category_left", "distance_m"]]
            .rename(columns={"main_category_left": "category"})
            .assign(region=region_name)
        )

        result.to_parquet(out_path, index=False)
        logging.info(f"{region_name}: {len(result):,} matched pairs saved to {out_path}")

        del gdf_ref, gdf_eval, matched
        gc.collect()

        return result

    except Exception as e:
        logging.error(f"Error processing {region_name}: {e}")
        return None



def build_summary_table(df):
    summary = (
        df.groupby(["region", "category"])["distance_m"]
        .agg(
            n_matched="count",
            mean_m="mean",
            median_m="median",
            p25_m=lambda x: x.quantile(0.25),
            p75_m=lambda x: x.quantile(0.75),
            max_m="max",
        )
        .round(2)
        .reset_index()
    )
    return summary


def plot_positional_accuracy(df, summary):
    df["category"] = pd.Categorical(
        df["category"],
        categories=sorted(df["category"].unique()),
        ordered=True,
    )

    sns.set_theme(
        style="whitegrid",
        context="paper",
        rc={
            "axes.edgecolor": "0.2",
            "grid.color": "0.9",
            "grid.linewidth": 0.8,
            "axes.linewidth": 0.9,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        },
    )

    g = sns.catplot(
        data=df,
        x="distance_m",
        y="category",
        col="region",
        kind="box",
        height=4,
        aspect=0.8,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white",
                   "markeredgecolor": "0.2", "markersize": 4},
        boxprops={"edgecolor": "0.25", "linewidth": 0.9},
        whiskerprops={"color": "0.25", "linewidth": 0.9},
        capprops={"color": "0.25", "linewidth": 0.9},
        medianprops={"color": "0.1", "linewidth": 1.2},
        flierprops={"marker": ".", "markersize": 2,
                    "markerfacecolor": "0.4", "markeredgecolor": "0.4", "alpha": 0.5},
        palette=["#4C72B0"],
        sharex=True,
        dodge=False,
    )

    g.set_titles("{col_name}")
    g.set_axis_labels("", "")
    g.set(xlim=(0, MAX_DISTANCE_M))

    for ax in g.axes.flat:
        ax.grid(True, axis="x", alpha=0.6)
        ax.grid(False, axis="y")

    # Annotate each box with n and median from summary table
    categories = df["category"].cat.categories.tolist()
    for ax, region_name in zip(g.axes.flat, REGIONS.keys()):
        reg_summary = summary[summary["region"] == region_name]
        for yi, cat in enumerate(categories):
            row = reg_summary[reg_summary["category"] == cat]
            if row.empty:
                continue
            n      = int(row["n_matched"].values[0])
            median = row["median_m"].values[0]
            ax.text(
                MAX_DISTANCE_M * 0.98, yi,
                f"n={n}
med={median}m",
                va="center", ha="right",
                fontsize=7, color="0.3",
                linespacing=1.3,
            )

    g.fig.subplots_adjust(left=0.16, bottom=0.22, top=0.86, wspace=0.06)
    g.fig.supxlabel("Euclidean distance (metres)", y=0.06, fontsize=11)
    g.fig.supylabel("Food outlet category",        x=0.03, fontsize=11)

    out_path = OUTPUT_DIR_FIGURES / "positional_accuracy_boxplot.png"
    g.savefig(out_path, dpi=300, bbox_inches="tight")
    logging.info(f"Figure saved: {out_path}")
    plt.show()


if __name__ == "__main__":

    # 1. Match all regions in parallel
    with Pool(processes=NUM_PROCESSES) as pool:
        results = pool.map(match_region, list(REGIONS.keys()))

    results = [r for r in results if r is not None]
    df_all  = pd.concat(results, ignore_index=True)

    # 2. Build and save summary table
    summary    = build_summary_table(df_all)
    table_path = OUTPUT_DIR_TABLES / "positional_accuracy_summary.csv"
    summary.to_csv(table_path, index=False)
    logging.info(f"Summary table saved: {table_path}")
    print(summary.to_string(index=False))

    # 3. Plot
    plot_positional_accuracy(df_all, summary)
