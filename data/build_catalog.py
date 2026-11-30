"""Builds data/attractions.json from the cached open sources (run data/fetch_sources.py first).

Every field carries its origin in record["sources"]. Values no source provides stay null (hours, price);
visit_duration_h and indoor come from the documented rules in config (ASSUMED_VISIT_HOURS, INDOOR_KINDS).
"""
import json
import math
import re

from agent.lexicon import CITY_ALIASES
from config import ASSUMED_VISIT_HOURS, ATTRACTIONS, CATALOG_SEED, DUKSMAPS, INDOOR_KINDS, RAW

WILAYA_CITY = {al["ar_wilaya"]: city for city, al in CITY_ALIASES.items()}  # DuksMaps wilaya name -> city
SLUG_KIND = {"plages": "beach", "criques": "beach", "cascades": "waterfall", "lac": "lake", "forets": "forest",
             "montagnes": "mountain", "deserts": "desert", "riviere": "river", "hammam": "thermal_bath", "mnatk-syahy": "site"}
KIND_WORDS = [  # first match on the name (then OSM tags / description) decides the kind
    ("museum", r"museum|musée|musee|متحف"), ("place_of_worship", r"mosque|mosquée|mosquee|church|basilica|cathedral|église|eglise|sanctuaire|notre[- ]dame|djamaa"),
    ("archaeological_site", r"ruin|rouine|roman|archaeolog|timgad|lambaesis|djémila|djemila|tipasa|medracen"),
    ("palace", r"palace|palais|mechouar"), ("monument", r"monument|memorial|maqam|mausole|tombeau|fountain|fontaine|statue|bridge|pont"),
    ("garden", r"garden|jardin|parc|park|zoo"), ("district", r"casbah|ksar|medina|m'zab|souk|isguen|azelouaz"),
    ("desert", r"erg |dune|desert|tassili|tadrart"), ("mountain", r"mount|mont |chenoua|canyon|ghoufi|plateau|lala setti|grotte|cave")]
EXCLUDE = r"\bmall\b|guest house|complex|dream park|dounia park|teri park"  # commercial/leisure, outside our 5 categories
CATEGORY_OF_KIND = {"museum": "culture", "district": "culture", "place_of_worship": "architecture", "palace": "history",
                    "monument": "history", "archaeological_site": "history", "restaurant": "food"}


def load(name, key):
    """One cached raw file."""
    return json.loads((RAW / name).read_text(encoding="utf-8"))[key]


def hav(a, b, c, d):
    """Great-circle km."""
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(x))


def osm_point(e):
    """(lat, lon) of a node or the centre of a way/relation."""
    c = e.get("center") or e
    return (c["lat"], c["lon"]) if "lat" in c else None


def parse_hours(raw):
    """OSM opening_hours -> 'HH:MM - HH:MM' for the first (main) rule, or None if it has no plain time range."""
    if not raw:
        return None
    if raw.strip() == "24/7":
        return "00:00 - 23:59"
    times = re.findall(r"(\d{1,2}:\d{2})-(\d{1,2}:\d{2})", raw.split(";")[0])
    return f"{min(t[0] for t in times).zfill(5)} - {max(t[1] for t in times).zfill(5)}" if times else None


def parse_price(tags):
    """OSM fee/charge -> DZD per person: 0 if fee=no, the amount if charge names one, else None (unknown)."""
    if tags.get("fee") == "no":
        return 0
    m = re.search(r"(\d+)\s*(DZD|DA|دج)", tags.get("charge", ""), re.I)
    return int(m.group(1)) if m else None


def detect_kind(name, tags=None, text="", slug=None):
    """Place kind from the name, then OSM tags, then the description, then the DuksMaps category."""
    tags = tags or {}
    if tags.get("amenity") in ("restaurant", "fast_food"):
        return "restaurant"
    for source in (name, " ".join(f"{k}={v}" for k, v in tags.items()), text):
        for kind, rx in KIND_WORDS:
            if re.search(rx, (source or "").lower()):
                return kind
    return SLUG_KIND.get(slug, "site")


def dm_latin(dm):
    """Latin part of a DuksMaps bilingual name, e.g. 'TIMGAD - مدينة' -> 'Timgad'."""
    return dm["name"].split(" - ")[0].strip().title()


def top_reviews(dm, n=5):
    """Longest few real visitor comments (DuksMaps), as RAG material."""
    texts = sorted({r["comment"].strip() for r in dm.get("reviews", []) if len((r.get("comment") or "").split()) >= 4},
                   key=len, reverse=True)
    return texts[:n]


def finish(rec, kind, src):
    """Add kind-based assumptions and the sources map."""
    rec.update(kind=kind, visit_duration_h=ASSUMED_VISIT_HOURS[kind], indoor=kind in INDOOR_KINDS)
    src.update(visit_duration_h=f"assumption: config.ASSUMED_VISIT_HOURS['{kind}']", indoor="assumption: config.INDOOR_KINDS")
    rec["sources"] = src
    return rec


def from_seed(p, ents, wiki, osm_by_wd, osm_by_ref, finds, dms):
    """Merge every source linked to one seed place; None when nothing real was found."""
    wd, wp, dm = ents.get(p.get("wikidata"), {}), wiki.get(p.get("wikidata"), {}), dms.get(p.get("duksmaps"))
    el = osm_by_wd.get(p.get("wikidata")) or osm_by_ref.get(p.get("osm"))
    if p.get("find"):
        cands = [e for e in finds.get(p["id"], []) if osm_point(e)]
        el = min(cands, key=lambda e: hav(*p["find"]["near"], *osm_point(e)), default=None)
    tags, src = (el or {}).get("tags", {}), {}
    osm_url = f"https://www.openstreetmap.org/{el['type']}/{el['id']}" if el else None
    wd_url = f"https://www.wikidata.org/wiki/{p['wikidata']}" if wd else None
    dm_url = f"https://app.duksmaps.com (DuksMaps place {dm['id']}, via Kaggle)" if dm else None
    lab = wd.get("labels", {})
    name = (lab.get("en") or lab.get("fr") or {}).get("value") or tags.get("name:en") or tags.get("name") or (dm and dm_latin(dm))
    src["name"] = wd_url if lab else osm_url if tags.get("name") else dm_url
    try:
        v = wd["claims"]["P625"][0]["mainsnak"]["datavalue"]["value"]
        (lat, lon), src["lat_lon"] = (v["latitude"], v["longitude"]), wd_url
    except (KeyError, IndexError):
        pt = osm_point(el) if el else None
        (lat, lon), src["lat_lon"] = (pt, osm_url) if pt else ((dm["lat"], dm["lng"]), dm_url) if dm else ((None, None), None)
    desc = wp.get("extract") or (wd.get("descriptions", {}).get("en") or {}).get("value") or tags.get("description") \
        or (dm or {}).get("description")
    src["description"] = wp.get("url") or wd_url or osm_url or dm_url
    if not name or lat is None:
        return None
    hours_raw = tags.get("opening_hours")
    rec = {"id": p["id"], "name": name, "city": p["city"], "category": p["category"], "description": desc or "",
           "lat": lat, "lon": lon, "opening_hours": parse_hours(hours_raw), "opening_hours_raw": hours_raw,
           "price_dzd": parse_price(tags), "fee_charged": tags.get("fee") == "yes",
           "rating": dm["rating"] if dm else None, "n_reviews": len(dm["reviews"]) if dm else 0,
           "description_ar": (dm or {}).get("description") or "", "reviews": top_reviews(dm) if dm else [],
           "match_note": p.get("match_note")}
    src["opening_hours"] = osm_url if hours_raw else None
    src["price_dzd"] = osm_url if rec["price_dzd"] is not None else None
    src["reviews"] = dm_url
    return finish(rec, "restaurant" if p["category"] == "food" else detect_kind(name, tags, desc), src)


def from_duksmaps(dm, used_ids):
    """A DuksMaps place in one of the wilayas in CITY_ALIASES that the seed does not already cover."""
    city, latin = WILAYA_CITY.get(dm["wilaya"]["name"]), dm_latin(dm)
    if not city or re.search(EXCLUDE, latin.lower()):
        return None
    pid = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", latin.lower())).strip("_") or f"duksmaps_{dm['id']}"
    pid = pid if pid not in used_ids else f"{pid}_{dm['id']}"
    kind = detect_kind(latin, slug=dm["category_slug"])
    category = "nature" if dm["category_slug"] != "mnatk-syahy" else CATEGORY_OF_KIND.get(kind, "nature" if kind == "garden" else "culture")
    url = f"https://app.duksmaps.com (DuksMaps place {dm['id']}, via Kaggle)"
    rec = {"id": pid, "name": latin, "city": city, "category": category, "description": dm.get("description") or "",
           "lat": dm["lat"], "lon": dm["lng"], "opening_hours": None, "opening_hours_raw": None, "price_dzd": None,
           "fee_charged": False, "rating": dm["rating"], "n_reviews": len(dm["reviews"]),
           "description_ar": dm.get("description") or "", "reviews": top_reviews(dm), "match_note": None}
    src = {k: url for k in ("name", "lat_lon", "description", "reviews")}
    src.update(category=f"rule: DuksMaps category '{dm['category_slug']}' / kind '{kind}'", opening_hours=None, price_dzd=None)
    return finish(rec, kind, src)


def main():
    """Merge seed places and DuksMaps additions, report what came from where, write attractions.json."""
    seed = json.loads(CATALOG_SEED.read_text(encoding="utf-8"))["places"]
    ents, wiki = load("wikidata.json", "entities"), load("wikipedia.json", "summaries")
    elements, finds = load("osm.json", "elements"), load("osm.json", "finds")
    dms = {d["id"]: d for d in json.loads(DUKSMAPS.read_text(encoding="utf-8"))}
    osm_by_wd = {e["tags"]["wikidata"]: e for e in elements if "wikidata" in e.get("tags", {})}
    osm_by_ref = {f"{e['type']}/{e['id']}": e for e in elements}
    places, dropped = [], []
    for p in seed:
        rec = from_seed(p, ents, wiki, osm_by_wd, osm_by_ref, finds, dms)
        (places.append(rec) if rec else dropped.append(p["id"]))
    used = {p["id"] for p in places}
    linked = {p.get("duksmaps") for p in seed}
    for dm in dms.values():
        rec = None if dm["id"] in linked else from_duksmaps(dm, used)
        if rec:
            places.append(rec)
            used.add(rec["id"])
    ATTRACTIONS.write_text(json.dumps(places, ensure_ascii=False, indent=1), encoding="utf-8")
    n_seed = len(seed) - len(dropped)
    print(f"Wrote {len(places)} places ({n_seed} seed + {len(places) - n_seed} DuksMaps additions) to {ATTRACTIONS}")
    print(f"Dropped (no open-data record found): {dropped}")
    print(f"Sourced opening hours: {sum(p['opening_hours'] is not None for p in places)}, "
          f"sourced prices: {sum(p['price_dzd'] is not None for p in places)}, fee charged but amount unknown: "
          f"{sum(p['fee_charged'] for p in places)}")


if __name__ == "__main__":
    main()
