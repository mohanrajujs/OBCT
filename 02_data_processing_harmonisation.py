from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, List, Optional

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point



MASTER_FOLDER = Path("/path/to/master_folder")
OUTPUT_FILE = MASTER_FOLDER / "master_harmonised.geoparquet"
FILE_GLOB = "*.geoparquet"
DEFAULT_CRS = "EPSG:4326"
DEDUPLICATE_ON = "place_id"
DROP_CLOSED = False

FINAL_COLUMNS = [
    "place_id",
    "name",
    "type",
    "subtypes",
    "category",
    "site",
    "phone",
    "full_address",
    "street",
    "city",
    "postal_code",
    "state",
    "country",
    "country_code",
    "latitude",
    "longitude",
    "unique_id",
    "geometry",
]

def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})
    return df


def add_source_file(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    if "source_file" not in df.columns:
        df["source_file"] = source_file
    return df


def ensure_unique_id(df: pd.DataFrame) -> pd.DataFrame:
    if "unique_id" in df.columns:
        return df

    if "place_id" in df.columns and "country_code" in df.columns:
        df["unique_id"] = (
            df["country_code"].fillna("na").astype(str).str.lower().str.strip()
            + "_"
            + df["place_id"].fillna("missing").astype(str).str.strip()
        )
    elif "place_id" in df.columns:
        df["unique_id"] = df["place_id"].astype(str)
    else:
        df["unique_id"] = [f"row_{i}" for i in range(len(df))]
    return df


def coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ensure_geometry(df: pd.DataFrame) -> gpd.GeoDataFrame:
    if isinstance(df, gpd.GeoDataFrame) and "geometry" in df.columns:
        gdf = df.copy()
        if gdf.crs is None:
            gdf = gdf.set_crs(DEFAULT_CRS, allow_override=True)
        return gdf

    if "geometry" in df.columns:
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs=DEFAULT_CRS)
        return gdf

    if {"longitude", "latitude"}.issubset(df.columns):
        geom = [
            Point(xy) if pd.notna(xy[0]) and pd.notna(xy[1]) else None
            for xy in zip(df["longitude"], df["latitude"])
        ]
        return gpd.GeoDataFrame(df.copy(), geometry=geom, crs=DEFAULT_CRS)

    return gpd.GeoDataFrame(df.copy(), geometry=None, crs=DEFAULT_CRS)


def keep_final_columns(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    df = df.drop(columns=[c for c in UNWANTED_CLASSIFICATION_COLUMNS if c in df.columns], errors="ignore")
    for col in FINAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[FINAL_COLUMNS].copy()


def filter_business_status(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not DROP_CLOSED or "business_status" not in df.columns:
        return df
    return df.loc[~df["business_status"].astype(str).str.upper().isin(CLOSED_VALUES)].copy()


def read_one_file(path: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(path)
    gdf = normalise_columns(gdf)
    gdf = add_source_file(gdf, path.name)
    gdf = ensure_unique_id(gdf)
    gdf = coerce_numeric(gdf, ["latitude", "longitude", "rating", "reviews"])
    gdf = ensure_geometry(gdf)
    gdf = filter_business_status(gdf)
    gdf = keep_final_columns(gdf)
    return gdf


def find_input_files(folder: Path, pattern: str) -> List[Path]:
    files = sorted([p for p in folder.rglob(pattern) if p.is_file()])
    files = [p for p in files if p.name != OUTPUT_FILE.name]
    return files


def harmonise_master_folder(master_folder: Path, output_file: Path) -> Path:
    files = find_input_files(master_folder, FILE_GLOB)
    if not files:
        raise FileNotFoundError(f"No input GeoParquet files found in: {master_folder}")

    frames = []
    for path in files:
        print(f"Reading: {path.name}")
        frames.append(read_one_file(path))

    master = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=DEFAULT_CRS)

    if DEDUPLICATE_ON in master.columns:
        master = master.drop_duplicates(subset=[DEDUPLICATE_ON], keep="first").copy()

    output_file.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(output_file, index=False)
    print(f"Saved harmonised master file: {output_file}")
    print(f"Rows: {len(master):,}")
    print(f"Columns: {list(master.columns)}")
    return output_file


if __name__ == "__main__":
    harmonise_master_folder(MASTER_FOLDER, OUTPUT_FILE)
