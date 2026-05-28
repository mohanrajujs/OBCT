from pathlib import Path
import re
from typing import Dict, List, Tuple

import geopandas as gpd
import pandas as pd


INPUT_FILE = Path("/path/to/classification_input.geoparquet")
OUTPUT_FILE = INPUT_FILE.with_name(INPUT_FILE.stem + "_classified.geoparquet")
TEXT_COLUMNS = ["name", "type", "subtypes", "category", "description"]

CLASSIFICATION_MAP: Dict[str, Dict[str, List[str]]] = {
    "restaurant": {
        "fast_food": ["fast food", "takeaway", "take away", "takeout", "burger", "kebab", "pizza delivery"],
        "full_service_restaurant": ["restaurant", "bistro", "brasserie", "grill", "steakhouse", "eatery"],
        "cafe": ["cafe", "coffee shop", "espresso bar", "tea house", "tea store"],
    },
    "bakery_sweets": {
        "bakery": ["bakery", "baker", "bäckerei", "patisserie", "pastry shop"],
        "dessert_icecream": ["dessert", "ice cream", "gelato", "frozen dessert", "confectionery"],
    },
    "food_retail": {
        "supermarket": ["supermarket", "hypermarket", "grocery store", "grocer", "food store"],
        "specialty_food_store": ["organic shop", "health food", "tea store", "fruit wholesaler", "natural foods"],
    },
    "drinking_places": {
        "bar_pub": ["bar", "pub", "wine bar", "beer hall", "cocktail bar"],
    },
    "other_food": {
        "hotel_foodservice": ["hotel"],
        "canteen_institutional": ["canteen", "cafeteria", "school cafeteria", "soup kitchen"],
    },
}


# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------
def clean_text(x) -> str:
    if pd.isna(x):
        return ""
    x = str(x).lower()
    x = re.sub(r"[^\w\s]", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def build_text_blob(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    existing = [c for c in columns if c in df.columns]
    if not existing:
        return pd.Series([""] * len(df), index=df.index)
    return (
        df[existing]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .map(clean_text)
    )


def classify_text(text: str) -> Tuple[str | None, str | None, float, str | None]:
    matches = []
    for broad_category, subcategory_map in CLASSIFICATION_MAP.items():
        for standard_subcategory, keywords in subcategory_map.items():
            hit_count = sum(1 for keyword in keywords if keyword in text)
            if hit_count > 0:
                matches.append((broad_category, standard_subcategory, hit_count))

    if not matches:
        return None, None, 0.0, "no_match"

    matches = sorted(matches, key=lambda x: x[2], reverse=True)
    best_broad, best_sub, best_score = matches[0]
    second_score = matches[1][2] if len(matches) > 1 else 0
    confidence = best_score / max(best_score + second_score, 1)
    reject_reason = None if confidence >= 0.5 else "ambiguous_match"
    return best_broad, best_sub, round(confidence, 3), reject_reason


def assign_categories(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["text_blob"] = build_text_blob(gdf, TEXT_COLUMNS)

    results = gdf["text_blob"].map(classify_text)
    gdf["broad_category"] = results.map(lambda x: x[0])
    gdf["standard_subcategory"] = results.map(lambda x: x[1])
    gdf["pred_subcategory"] = gdf["standard_subcategory"]
    gdf["confidence"] = results.map(lambda x: x[2])
    gdf["margin"] = pd.NA
    gdf["entropy"] = pd.NA
    gdf["reject_reason"] = results.map(lambda x: x[3])
    return gdf


def classify_geoparquet(input_file: Path, output_file: Path) -> Path:
    gdf = gpd.read_parquet(input_file)
    gdf = assign_categories(gdf)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(output_file, index=False)
    print(f"Saved classified file: {output_file}")
    return output_file


if __name__ == "__main__":
    classify_geoparquet(INPUT_FILE, OUTPUT_FILE)
