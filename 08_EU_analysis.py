#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_MASTER = Path("data/master_12012026_39ctrs.geoparquet")
DEFAULT_OUTDIR = Path("outputs")
DEFAULT_DENSITY_CSV = Path("outputs/2.0_country_food_density_per1000_wide.csv")
EU_LABEL = "EU"
COLS = ["country_code", "main_category", "subcat_1", "subcat_2"]


def clean_str(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.upper() == "NULL" or text.lower() == "nan":
        return None
    return text


def add_counts(counter_dict, keys: Iterable, values: Iterable):
    for key, value in zip(keys, values):
        counter_dict[key] += int(value)


def ensure_outdir(outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def build_country_tables(master_file: Path, outdir: Path, batch_size: int = 500_000) -> dict[str, Path]:
    outdir = ensure_outdir(outdir)
    try:
        import pyarrow.dataset as ds
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("pyarrow is required for country-tables. Install it with pip install pyarrow.") from exc

    dataset = ds.dataset(master_file, format="parquet")

    ctry_total = defaultdict(int)
    ctry_main = defaultdict(int)
    ctry_s1 = defaultdict(int)
    ctry_s2 = defaultdict(int)

    scanner = dataset.scanner(
        columns=[c for c in COLS if c in dataset.schema.names],
        batch_size=batch_size,
    )

    for batch_index, batch in enumerate(scanner.to_batches(), start=1):
        df = batch.to_pandas()

        for col in COLS:
            if col not in df.columns:
                df[col] = None
            df[col] = df[col].map(clean_str)

        df = df[df["country_code"].notna()]
        if df.empty:
            continue

        g_tot = df.groupby("country_code").size()
        add_counts(ctry_total, g_tot.index.tolist(), g_tot.values.tolist())

        g_main = df.groupby(["country_code", "main_category"]).size()
        add_counts(ctry_main, g_main.index.tolist(), g_main.values.tolist())

        g_s1 = df.groupby(["country_code", "main_category", "subcat_1"]).size()
        add_counts(ctry_s1, g_s1.index.tolist(), g_s1.values.tolist())

        g_s2 = df.groupby(["country_code", "main_category", "subcat_1", "subcat_2"]).size()
        add_counts(ctry_s2, g_s2.index.tolist(), g_s2.values.tolist())

        if batch_index % 10 == 0:
            print(f"Processed batch {batch_index}")

    df_main = pd.DataFrame(
        [(cc, mc, n) for (cc, mc), n in ctry_main.items()],
        columns=["country_code", "main_category", "n"],
    )

    main_wide_counts = df_main.pivot_table(
        index="country_code",
        columns="main_category",
        values="n",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    df_tot = pd.DataFrame(
        [(cc, n) for cc, n in ctry_total.items()],
        columns=["country_code", "country_total_pois"],
    )
    main_wide_counts = main_wide_counts.merge(df_tot, on="country_code", how="left")

    cat_cols = [c for c in main_wide_counts.columns if c not in ["country_code", "country_total_pois"]]
    eu_counts = {c: int(main_wide_counts[c].sum()) for c in cat_cols}
    eu_total_pois = int(main_wide_counts["country_total_pois"].sum())
    eu_row_counts = {"country_code": EU_LABEL, "country_total_pois": eu_total_pois, **eu_counts}
    main_wide_counts = pd.concat([main_wide_counts, pd.DataFrame([eu_row_counts])], ignore_index=True)

    out_a = outdir / "A_country_main_category_counts_wide.csv"
    main_wide_counts.to_csv(out_a, index=False)

    share_df = main_wide_counts.copy()
    share_df["country_total_pois"] = pd.to_numeric(share_df["country_total_pois"], errors="coerce").fillna(0).astype(float)
    for col in cat_cols:
        share_df[col] = pd.to_numeric(share_df[col], errors="coerce").fillna(0) / share_df["country_total_pois"].replace(0, pd.NA) * 100.0
    share_df[cat_cols] = share_df[cat_cols].fillna(0)
    out_b = outdir / "B_country_main_category_share_percent_wide.csv"
    share_df.to_csv(out_b, index=False)

    df_s1 = pd.DataFrame(
        [(cc, mc, s1, n) for (cc, mc, s1), n in ctry_s1.items()],
        columns=["country_code", "main_category", "subcat_1", "n"],
    )
    df_s1 = df_s1.merge(df_tot, on="country_code", how="left")
    df_s1["share_within_country_%"] = (df_s1["n"] / df_s1["country_total_pois"]) * 100.0
    out_c = outdir / "C_country_subcat1_counts_long.csv"
    df_s1.to_csv(out_c, index=False)

    df_s2 = pd.DataFrame(
        [(cc, mc, s1, s2, n) for (cc, mc, s1, s2), n in ctry_s2.items()],
        columns=["country_code", "main_category", "subcat_1", "subcat_2", "n"],
    )
    df_s2 = df_s2.merge(df_tot, on="country_code", how="left")
    df_s2["share_within_country_%"] = (df_s2["n"] / df_s2["country_total_pois"]) * 100.0
    out_d = outdir / "D_country_subcat2_counts_long.csv"
    df_s2.to_csv(out_d, index=False)

    return {"main_counts": out_a, "main_shares": out_b, "subcat1": out_c, "subcat2": out_d}


# -----------------------------------------------------------------------------
# Plot section: EU category-wise density figure
# -----------------------------------------------------------------------------
def plot_density_figure(csv_path: Path, out_png: Path, country_col: str = "Country_name", dpi: int = 300):
    cat_cols = [
        "density_per1000_1-Sweets & cafes",
        "density_per1000_2-Restaurants",
        "density_per1000_3-Fast-food & snack outlets",
        "density_per1000_4-Groceries & food retail",
        "density_per1000_5-Bar/pub",
    ]
    cat_labels = [
        "Sweets & cafes",
        "Restaurants",
        "Fast-food & snack outlets",
        "Groceries & food retail",
        "Bars & pubs",
    ]
    cat_colors = ["#FFA500", "#21908C", "#FF0000", "#00AA00", "#DC6600"]
    x_ticks = [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0]

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=cat_cols, how="all").copy()
    df["total_density"] = df[cat_cols].sum(axis=1)
    df = df.sort_values("total_density", ascending=True)
    eu_avg = df["total_density"].mean()

    plt.figure(figsize=(8, 9))
    left = np.zeros(len(df))
    for col, color, label in zip(cat_cols, cat_colors, cat_labels):
        plt.barh(df[country_col], df[col], left=left, color=color, edgecolor="none", label=label, height=0.6)
        left += df[col]

    plt.axvline(eu_avg, color="grey", linestyle="--", linewidth=1.2)
    plt.text(eu_avg + 0.05, len(df) / 2, "EU Average", rotation=90, va="center", ha="left", fontsize=9, color="grey")
    plt.xlabel("Food outlets per 1 000 population", fontsize=11, fontweight="bold")
    plt.ylabel("Countries", fontsize=11, fontweight="bold")
    plt.xticks(x_ticks, labels=[f"{x:.1f}" for x in x_ticks])
    plt.title("")
    plt.legend(
        title="Food categories",
        title_fontproperties={"weight": "bold", "size": 10},
        bbox_to_anchor=(0.4, -0.15),
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.0,
    )
    plt.grid(False)
    plt.box(False)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=dpi)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="EU-level food environment analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    tables = subparsers.add_parser("country-tables", help="Build country-level count and share tables")
    tables.add_argument("--master-file", type=Path, default=DEFAULT_MASTER)
    tables.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    tables.add_argument("--batch-size", type=int, default=500_000)

    fig = subparsers.add_parser("density-figure", help="Create stacked density figure from wide CSV")
    fig.add_argument("--csv-path", type=Path, default=DEFAULT_DENSITY_CSV)
    fig.add_argument("--out-png", type=Path, default=DEFAULT_OUTDIR / "Fig2_categorywise_density_EUav2.png")
    fig.add_argument("--country-col", type=str, default="Country_name")
    fig.add_argument("--dpi", type=int, default=300)

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "country-tables":
        outputs = build_country_tables(args.master_file, args.outdir, batch_size=args.batch_size)
        for name, path in outputs.items():
            print(f"{name}: {path}")
    elif args.command == "density-figure":
        plot_density_figure(args.csv_path, args.out_png, country_col=args.country_col, dpi=args.dpi)
        print(f"Saved figure: {args.out_png}")


if __name__ == "__main__":
    main()
