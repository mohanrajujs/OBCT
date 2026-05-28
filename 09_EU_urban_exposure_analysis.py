#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_FILES = {
    "Amsterdam": "1_ams_hex500m_fd.geoparquet",
    "Berlin": "2_berlin_hex500m_fd.geoparquet",
    "Budapest": "3_budapest_500m_hex_fd.geoparquet",
    "Copenhagen": "4_copenhagen_500m_hexa_fd.geoparquet",
    "Paris": "5_paris_500m_hexa_fd.geoparquet",
    "Warsaw": "6_warsaw_hex500m_fd.geoparquet",
    "Dublin": "7_dublin_hex500m_fd.geoparquet",
    "Lisbon": "8_lisbon_hex500m_fd.geoparquet",
}
FOOD_COL_MAP = {
    "fd_per1000pop_1-Sweets & cafes": "Cafes_Bakeries",
    "fd_per1000pop_2-Restaurants": "Restaurants",
    "fd_per1000pop_3-Fast-food & snack outlets": "Fast_food",
    "fd_per1000pop_4-Groceries & food retail": "Supermarkets",
    "fd_per1000pop_5-Bar/pub": "Bars_Pubs",
}
CATS = list(FOOD_COL_MAP.values())
CAT_LABELS = ["Cafés/Bakeries", "Restaurants", "Fast-food", "Supermarkets", "Bars/Pubs"]
CLASS_ORDER = ["Low-access", "Moderate mixed", "Dining-out zone", "High density mixed"]
CLASS_COLORS = {
    "Low-access": "#7BAFD4",
    "Moderate mixed": "#8CC5A3",
    "Dining-out zone": "#E8A96B",
    "High density mixed": "#D06060",
}
CITY_ORDER = ["Amsterdam", "Berlin", "Budapest", "Copenhagen", "Paris", "Warsaw", "Dublin", "Lisbon"]


def assign_class_labels(profiles_df: pd.DataFrame) -> dict[int, str]:
    rows = profiles_df.copy()
    rows["mean_all"] = rows.mean(axis=1)
    named = {}

    low_idx = rows["mean_all"].idxmin()
    named[low_idx] = "Low-access"

    remaining = [i for i in rows.index if i != low_idx]
    high_idx = rows.loc[remaining, "mean_all"].idxmax()
    named[high_idx] = "High density mixed"
    remaining = [i for i in remaining if i != high_idx]

    if len(remaining) == 2:
        ff_vals = rows.loc[remaining, "Fast_food"]
        dining_idx = ff_vals.idxmin()
        moderate_idx = ff_vals.idxmax()
        named[dining_idx] = "Dining-out zone"
        named[moderate_idx] = "Moderate mixed"

    return named


def build_file_map(data_dir: Path) -> dict[str, Path]:
    return {city: data_dir / filename for city, filename in DEFAULT_FILES.items()}


def run_preparation(data_dir: Path, output_dir: Path, pop_threshold: int = 50, outlier_percentile: int = 99, n_classes: int = 4, n_init: int = 20):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = build_file_map(data_dir)

    all_city_gdfs = []
    summary_rows = []
    all_z_frames = []

    for city, path in files.items():
        print(f"Processing {city}...")
        gdf = gpd.read_parquet(path)
        df = gdf[list(FOOD_COL_MAP.keys()) + ["pop_500m", "geometry"]].rename(columns=FOOD_COL_MAP).copy()
        df = df[df["pop_500m"] > pop_threshold].copy()

        for col in CATS:
            cap = df[col].quantile(outlier_percentile / 100)
            df[col] = df[col].clip(upper=cap)

        scaler = StandardScaler()
        X = scaler.fit_transform(df[CATS])
        df_z = pd.DataFrame(X, columns=CATS, index=df.index)

        pca = PCA(n_components=2)
        pca_scores = pca.fit_transform(X)
        df["PC1"] = pca_scores[:, 0]
        df["PC2"] = pca_scores[:, 1]
        evr = pca.explained_variance_ratio_

        gm = GaussianMixture(n_components=n_classes, n_init=n_init, random_state=42)
        gm.fit(X)
        df["class_raw"] = gm.predict(X)

        df_z["class_raw"] = df["class_raw"].values
        profiles = df_z.groupby("class_raw")[CATS].mean()
        class_names = assign_class_labels(profiles)
        df["class_name"] = df["class_raw"].map(class_names)
        df["city"] = city

        df_z["class_name"] = df["class_name"].values
        df_z["city"] = city
        all_z_frames.append(df_z)

        dist = df["class_name"].value_counts(normalize=True).mul(100).round(1)
        row = {
            "City": city,
            "Hexagons (n)": len(df),
            "PC1 (%)": round(evr[0] * 100, 1),
            "PC2 (%)": round(evr[1] * 100, 1),
            "Total var (%)": round(sum(evr) * 100, 1),
        }
        for cls in CLASS_ORDER:
            row[cls] = dist.get(cls, 0.0)
        summary_rows.append(row)
        all_city_gdfs.append(df)

    output_pkl = output_dir / "all_city_gdfs.pkl"
    output_summary = output_dir / "cross_city_summary.csv"
    output_profiles = output_dir / "cross_city_profiles.csv"

    with open(output_pkl, "wb") as handle:
        pickle.dump(all_city_gdfs, handle)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_summary, index=False)

    all_z = pd.concat(all_z_frames, ignore_index=True)
    cross_prof = all_z.groupby("class_name")[CATS].mean()
    cross_prof.columns = CAT_LABELS
    cross_prof = cross_prof.reindex(CLASS_ORDER)
    cross_prof.to_csv(output_profiles)

    print(f"Saved: {output_pkl}")
    print(f"Saved: {output_summary}")
    print(f"Saved: {output_profiles}")


# -----------------------------------------------------------------------------
# Plot section: BIC class selection figure
# -----------------------------------------------------------------------------
def plot_bic(data_dir: Path, output_path: Path, pop_threshold: int = 50, outlier_percentile: int = 99, k_min: int = 2, k_max: int = 7, selected_k: int = 4, n_init: int = 10):
    files = build_file_map(data_dir)
    ks = list(range(k_min, k_max + 1))
    city_bics = {}

    for city, path in files.items():
        gdf = gpd.read_parquet(path)
        df = gdf[list(FOOD_COL_MAP.keys()) + ["pop_500m"]].rename(columns=FOOD_COL_MAP).copy()
        df = df[df["pop_500m"] > pop_threshold].copy()
        for col in CATS:
            df[col] = df[col].clip(upper=df[col].quantile(outlier_percentile / 100))
        X = StandardScaler().fit_transform(df[CATS])
        bics = {}
        for k in ks:
            gm = GaussianMixture(n_components=k, n_init=n_init, random_state=42)
            gm.fit(X)
            bics[k] = gm.bic(X)
        city_bics[city] = bics

    norm_bics = {city: {k: city_bics[city][k] - city_bics[city][ks[0]] for k in ks} for city in files}
    mean_norm = {k: float(np.mean([norm_bics[city][k] for city in files])) for k in ks}

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    vals = [mean_norm[k] for k in ks]
    ax.plot(ks, vals, "o-", color="#378ADD", linewidth=2.0, markersize=8, markerfacecolor="white", markeredgewidth=2.0, markeredgecolor="#378ADD")
    ax.axvline(selected_k, color="#D85A30", linestyle="--", linewidth=1.6, alpha=0.9, label=f"Selected (k={selected_k})")
    elbow_y = mean_norm[selected_k]
    ax.annotate(f"k={selected_k}", xy=(selected_k, elbow_y), xytext=(selected_k + 0.45, elbow_y + abs(elbow_y) * 0.08), fontsize=9, color="#D85A30", arrowprops=dict(arrowstyle="->", color="#D85A30", lw=1.1))
    ax.set_xlabel("Number of classes", fontsize=11)
    ax.set_ylabel("Bayesian Information Criterion (BIC)", fontsize=10)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.set_xticks(ks)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# -----------------------------------------------------------------------------
# Plot section: PCA scatter plots
# -----------------------------------------------------------------------------
def plot_pca_scatter(input_pkl: Path, input_summary: Path, output_path: Path):
    with open(input_pkl, "rb") as handle:
        all_city_gdfs = pickle.load(handle)
    summary_df = pd.read_csv(input_summary)
    city_lookup = {df["city"].iloc[0]: df for df in all_city_gdfs}

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes_flat = axes.flatten()

    for i, city in enumerate(CITY_ORDER):
        ax = axes_flat[i]
        df = city_lookup[city]
        pc1v = summary_df.loc[summary_df["City"] == city, "PC1 (%)"].values[0]
        pc2v = summary_df.loc[summary_df["City"] == city, "PC2 (%)"].values[0]

        for cls in CLASS_ORDER:
            mask = df["class_name"] == cls
            if mask.sum() > 0:
                ax.scatter(df.loc[mask, "PC1"], df.loc[mask, "PC2"], c=CLASS_COLORS[cls], label=cls, alpha=0.50, s=9, linewidths=0)

        ax.axhline(0, color="grey", linewidth=0.35, linestyle="--", alpha=0.5)
        ax.axvline(0, color="grey", linewidth=0.35, linestyle="--", alpha=0.5)
        ax.set_xlabel(f"PC1 ({pc1v}%)", fontsize=8.5)
        ax.set_ylabel(f"PC2 ({pc2v}%)", fontsize=8.5)
        ax.set_title(city, fontsize=10, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.5)

    handles = [plt.scatter([], [], c=CLASS_COLORS[cls], s=40, label=cls) for cls in CLASS_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5, framealpha=0.9, bbox_to_anchor=(0.5, 0.01))
    plt.suptitle("PCA scores by LCA class, eight European cities", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# -----------------------------------------------------------------------------
# Plot section: City maps
# -----------------------------------------------------------------------------
def plot_city_maps(input_pkl: Path, output_path: Path):
    with open(input_pkl, "rb") as handle:
        all_city_gdfs = pickle.load(handle)
    city_lookup = {df["city"].iloc[0]: df for df in all_city_gdfs}

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes_flat = axes.flatten()

    for i, city in enumerate(CITY_ORDER):
        ax = axes_flat[i]
        df = city_lookup[city]
        gdf = df.to_crs(epsg=4326)
        for cls in CLASS_ORDER:
            mask = gdf["class_name"] == cls
            if mask.sum() > 0:
                gdf[mask].plot(ax=ax, color=CLASS_COLORS[cls], edgecolor="white", linewidth=0.05)
        ax.set_axis_off()
        ax.set_title(f"{city}\n(n = {len(df):,})", fontsize=10, fontweight="bold", pad=3)

    legend_patches = [mpatches.Patch(color=CLASS_COLORS[cls], label=cls) for cls in CLASS_ORDER]
    fig.legend(handles=legend_patches, loc="lower center", ncol=4, fontsize=10, framealpha=0.9, bbox_to_anchor=(0.5, 0.01))
    plt.suptitle("Neighbourhood food environment classes, eight European cities (500 m hexagonal grids)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="EU city co-exposure analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser("prepare", help="Run data preparation, PCA, and class assignment")
    prep.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prep.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    prep.add_argument("--pop-threshold", type=int, default=50)
    prep.add_argument("--outlier-percentile", type=int, default=99)
    prep.add_argument("--n-classes", type=int, default=4)
    prep.add_argument("--n-init", type=int, default=20)

    bic = subparsers.add_parser("bic-figure", help="Plot BIC class selection figure")
    bic.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    bic.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_DIR / "fig_bic.png")
    bic.add_argument("--pop-threshold", type=int, default=50)
    bic.add_argument("--outlier-percentile", type=int, default=99)
    bic.add_argument("--k-min", type=int, default=2)
    bic.add_argument("--k-max", type=int, default=7)
    bic.add_argument("--selected-k", type=int, default=4)
    bic.add_argument("--n-init", type=int, default=10)

    scatter = subparsers.add_parser("pca-scatter", help="Plot PCA scatter figure")
    scatter.add_argument("--input-pkl", type=Path, default=DEFAULT_OUTPUT_DIR / "all_city_gdfs.pkl")
    scatter.add_argument("--input-summary", type=Path, default=DEFAULT_OUTPUT_DIR / "cross_city_summary.csv")
    scatter.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_DIR / "fig_pca_scatter.png")

    maps = subparsers.add_parser("city-maps", help="Plot city class maps")
    maps.add_argument("--input-pkl", type=Path, default=DEFAULT_OUTPUT_DIR / "all_city_gdfs.pkl")
    maps.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_DIR / "fig_city_maps.png")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "prepare":
        run_preparation(args.data_dir, args.output_dir, args.pop_threshold, args.outlier_percentile, args.n_classes, args.n_init)
    elif args.command == "bic-figure":
        plot_bic(args.data_dir, args.output_path, args.pop_threshold, args.outlier_percentile, args.k_min, args.k_max, args.selected_k, args.n_init)
        print(f"Saved figure: {args.output_path}")
    elif args.command == "pca-scatter":
        plot_pca_scatter(args.input_pkl, args.input_summary, args.output_path)
        print(f"Saved figure: {args.output_path}")
    elif args.command == "city-maps":
        plot_city_maps(args.input_pkl, args.output_path)
        print(f"Saved figure: {args.output_path}")


if __name__ == "__main__":
    main()
