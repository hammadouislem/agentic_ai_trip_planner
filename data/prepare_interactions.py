"""Builds data/interactions.csv (user,item,rating) and data/items.csv from the Yelp Open Dataset."""
import argparse
import json
from collections import Counter

import pandas as pd

from config import INTERACTIONS, ITEMS

# Yelp category keywords -> our 5 shared categories (first match wins)
CATEGORY_MAP = [
    ("history", ["Landmarks & Historical Buildings", "Historical Tours", "Castles"]),
    ("culture", ["Museums", "Art Galleries", "Cultural Center", "Performing Arts"]),
    ("architecture", ["Churches", "Mosques", "Synagogues", "Religious Organizations", "Public Art"]),
    ("nature", ["Parks", "Botanical Gardens", "Beaches", "Hiking", "Lakes", "Zoos"]),
    ("food", ["Restaurants"]),
]


def map_category(yelp_categories):
    """Return our category for a Yelp business, or None if it is out of scope."""
    cats = [c.strip() for c in (yelp_categories or "").split(",")]
    for ours, keys in CATEGORY_MAP:
        if any(k in cats for k in keys):
            return ours
    return None


def load_businesses(path, city, max_restaurants):
    """Read business.json and keep in-scope places, capping restaurants so they don't dominate."""
    rows, n_food = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if city and b.get("city") != city:
                continue
            cat = map_category(b.get("categories"))
            if cat is None or (cat == "food" and n_food >= max_restaurants):
                continue
            n_food += cat == "food"
            price = (b.get("attributes") or {}).get("RestaurantsPriceRange2")
            level = (int(price) - 1) / 3 if price and str(price).isdigit() else 0.25
            rows.append({"item": b["business_id"], "name": b["name"], "category": cat, "price_level": level,
                         "text": f"{b['name']}. {cat}. {b.get('categories', '')}"})
    return pd.DataFrame(rows)


def load_reviews(path, item_ids, max_reviews):
    """Stream review.json (several GB) and keep reviews of the selected items only."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["business_id"] in item_ids:
                rows.append((r["user_id"], r["business_id"], r["stars"]))
                if len(rows) >= max_reviews:
                    break
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


def k_core(df, min_user, min_item):
    """Iteratively drop users and items with too few interactions."""
    while True:
        uc, ic = Counter(df.user), Counter(df.item)
        keep = df.user.map(uc).ge(min_user) & df.item.map(ic).ge(min_item)
        if keep.all():
            return df
        df = df[keep]


def main():
    """Filter Yelp to a small multi-category subset and save the two CSV files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--yelp_dir", required=True, help="folder with yelp_academic_dataset_*.json")
    ap.add_argument("--city", default="Philadelphia", help="keep one city to stay small ('' = all)")
    ap.add_argument("--max_restaurants", type=int, default=1500)
    ap.add_argument("--max_reviews", type=int, default=400_000)
    args = ap.parse_args()
    items = load_businesses(f"{args.yelp_dir}/yelp_academic_dataset_business.json", args.city, args.max_restaurants)
    print("Items per category:", items.category.value_counts().to_dict())
    reviews = load_reviews(f"{args.yelp_dir}/yelp_academic_dataset_review.json", set(items.item), args.max_reviews)
    reviews = reviews.groupby(["user", "item"], as_index=False).rating.mean()
    reviews = k_core(reviews, min_user=5, min_item=3)
    items = items[items.item.isin(reviews.item)]
    reviews.to_csv(INTERACTIONS, index=False)
    items.to_csv(ITEMS, index=False)
    print(f"Saved {len(reviews)} interactions, {reviews.user.nunique()} users, {len(items)} items")


if __name__ == "__main__":
    main()
