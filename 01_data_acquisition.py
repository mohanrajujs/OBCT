#!/usr/bin/env python3


import time
import requests
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
API_KEY = "YOUR_GOOGLE_PLACES_API_KEY"   # <── add your key here

NEARBY_SEARCH_URL  = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
PLACE_DETAILS_URL  = "https://maps.googleapis.com/maps/api/place/details/json"

SEARCH_RADIUS_M    = 500    # metres
REQUEST_DELAY_S    = 0.1    # delay between API requests
SAVE_EVERY_N       = 100    # save to disk every N records

BOUNDARY_FILE      = "data/boundaries/europe.parquet"   # GeoParquet boundary file

# Food outlet types (Google Places supported types)
# https://developers.google.com/maps/documentation/places/web-service/supported_types
FOOD_TYPES = [
    "supermarket",
    "grocery_or_supermarket",
    "convenience_store",
    "restaurant",
    "fast_food_restaurant",
    "bakery",
    "cafe",
    "meal_delivery",
    "meal_takeaway",
    "food",
    "butcher_shop",
    "deli",
    "candy_store",
    "dessert_shop",
    "liquor_store",
]

# Output schema — matches project CSV format
OUTPUT_COLUMNS = [
    "name", "subtypes", "category", "type", "site",
    "phone", "full_address", "street", "city", "postal_code",
    "country", "country_code", "latitude", "longitude", "h3", "time_zone",
    "rating", "reviews",
    "reviews_per_score_1", "reviews_per_score_2", "reviews_per_score_3",
    "reviews_per_score_4", "reviews_per_score_5",
    "photos_count", "working_hours", "working_hours_csv_compatible",
    "business_status", "about", "range",
    "description", "typical_time_spent",
    "verified", "owner_title", "place_id", "located_in"
]

DETAIL_FIELDS = [
    "place_id", "name", "types", "vicinity", "formatted_address",
    "geometry", "rating", "user_ratings_total", "price_level",
    "opening_hours", "website", "formatted_phone_number", "business_status",
]



def load_seed_points(boundary_file=BOUNDARY_FILE, spacing_deg=0.009):
    """
    Load Europe boundary from GeoParquet and generate seed points
    on a regular grid (spacing_deg ≈ 1 km) clipped to land area.
    Only points falling within the boundary polygon are kept.
    """
    gdf   = gpd.read_parquet(boundary_file).to_crs("EPSG:4326")
    union = gdf.union_all()

    bounds   = union.bounds   # (minx, miny, maxx, maxy)
    lons     = [bounds[0] + j * spacing_deg
                for j in range(int((bounds[2] - bounds[0]) / spacing_deg) + 1)]
    lats     = [bounds[1] + i * spacing_deg
                for i in range(int((bounds[3] - bounds[1]) / spacing_deg) + 1)]

    points   = [Point(lon, lat) for lat in lats for lon in lons]
    within   = [p for p in points if union.contains(p)]
    seeds    = [(p.y, p.x) for p in within]

    print(f"Boundary loaded: {len(seeds):,} seed points inside Europe")
    return seeds


def nearby_search(lat, lon, place_type):
    """Nearby Search from one seed point, paginated (up to 60 results)."""
    results = []
    params  = {
        "location": f"{lat},{lon}",
        "radius": SEARCH_RADIUS_M,
        "type": place_type,
        "key": API_KEY,
    }
    while True:
        resp = requests.get(NEARBY_SEARCH_URL, params=params, timeout=10)
        resp.raise_for_status()
        data   = resp.json()
        status = data.get("status")

        if status not in ("OK", "ZERO_RESULTS"):
            print(f"  API warning [{status}]: {data.get('error_message', '')}")
            break

        results.extend(data.get("results", []))

        next_token = data.get("next_page_token")
        if not next_token:
            break
        time.sleep(2)   # required pause before next_page_token becomes valid
        params = {"pagetoken": next_token, "key": API_KEY}

    time.sleep(REQUEST_DELAY_S)
    return results


def get_place_details(place_id):
    """Fetch full Place Details for a given place_id."""
    params = {
        "place_id": place_id,
        "fields": ",".join(DETAIL_FIELDS),
        "key": API_KEY,
    }
    resp = requests.get(PLACE_DETAILS_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    time.sleep(REQUEST_DELAY_S)
    return data.get("result", {}) if data.get("status") == "OK" else {}


def parse_price_level(level):
    return {0: "Free", 1: "€", 2: "€€", 3: "€€€", 4: "€€€€"}.get(level)


def parse_opening_hours(opening_hours):
    if not opening_hours:
        return None, None
    days_map = {}
    for entry in opening_hours.get("weekday_text", []):
        if ":" in entry:
            day, hours = entry.split(":", 1)
            days_map[day.strip()] = hours.strip()
    wh_json = str(days_map).replace("'", '"') if days_map else None
    wh_csv  = "|".join(f"{d},{h}" for d, h in days_map.items()) if days_map else None
    return wh_json, wh_csv


def parse_address(formatted_address):
    parts       = [p.strip() for p in formatted_address.split(",")]
    street      = parts[0] if len(parts) > 0 else None
    city        = parts[1] if len(parts) > 1 else None
    postal_code = None
    for part in parts:
        for token in part.strip().split():
            if any(c.isdigit() for c in token) and len(token) >= 4:
                postal_code = token
                break
    return street, city, postal_code


def detail_to_row(detail):
    loc              = detail.get("geometry", {}).get("location", {})
    street, city, pc = parse_address(detail.get("formatted_address", ""))
    wh_json, wh_csv  = parse_opening_hours(detail.get("opening_hours"))
    types            = detail.get("types", [])

    row = {col: None for col in OUTPUT_COLUMNS}
    row.update({
        "name":                         detail.get("name"),
        "subtypes":                     ", ".join(types),
        "category":                     types[0].replace("_", " ").title() if types else None,
        "type":                         types[0].replace("_", " ").title() if types else None,
        "site":                         detail.get("website"),
        "phone":                        detail.get("formatted_phone_number"),
        "full_address":                 detail.get("formatted_address"),
        "street":                       street,
        "city":                         city,
        "postal_code":                  pc,
        "latitude":                     loc.get("lat"),
        "longitude":                    loc.get("lng"),
        "rating":                       detail.get("rating"),
        "reviews":                      detail.get("user_ratings_total"),
        "working_hours":                wh_json,
        "working_hours_csv_compatible": wh_csv,
        "business_status":              detail.get("business_status", "OPERATIONAL"),
        "range":                        parse_price_level(detail.get("price_level")),
        "place_id":                     detail.get("place_id"),
        "located_in":                   detail.get("vicinity"),
    })
    return row


def collect(boundary_file=BOUNDARY_FILE, output_dir="data/raw"):
    """
    Run Nearby Search from all seed points derived from the Europe boundary,
    fetch Place Details for each result, and save incrementally.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path    = Path(output_dir) / "europe_food_outlets_raw.csv"
    seed_points = load_seed_points(boundary_file)

    rows    = []
    n_saved = 0

    for i, (lat, lon) in enumerate(seed_points):
        print(f"[{i+1}/{len(seed_points)}] ({lat:.4f}, {lon:.4f})")

        for food_type in FOOD_TYPES:
            places = nearby_search(lat, lon, food_type)
            for p in places:
                detail = get_place_details(p.get("place_id"))
                if detail:
                    rows.append(detail_to_row(detail))

            if len(rows) - n_saved >= SAVE_EVERY_N:
                pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(out_path, index=False)
                n_saved = len(rows)
                print(f"  Saved {n_saved:,} records...")

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    df.to_csv(out_path, index=False)
    print(f"\nDone — {len(df):,} records → {out_path}")
    return df


if __name__ == "__main__":
    # Requires:
    #   1. API_KEY set above
    #   2. data/boundaries/europe.parquet  (Europe land boundary in any CRS)
    collect()
