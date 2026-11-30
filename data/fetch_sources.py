"""Downloads the open sources behind the catalog into data/raw/ (cached; delete a file to refresh it).

Sources: DuksMaps (Kaggle, MIT), Wikidata (CC0), Wikipedia summaries (CC BY-SA), OpenStreetMap via Overpass (ODbL).
"""
import datetime as dt
import json
import time
import urllib.parse

import requests

from config import CATALOG_SEED, CITIES, DUKSMAPS, DUKSMAPS_URL, RAW

UA = {"User-Agent": "algeria-trip-planner-dataprep/0.1 (student project; python-requests)"}
OVERPASS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
OSM_KINDS = {"restaurant": '["amenity"~"^(restaurant|fast_food)$"]["name"]', "museum": '["tourism"="museum"]["name"]'}


def http_json(url, params=None, data=None, tries=5):
    """GET/POST with polite retries on rate limits and gateway errors."""
    for i in range(tries):
        try:
            r = (requests.post(url, data=data, headers=UA, timeout=180) if data is not None
                 else requests.get(url, params=params, headers=UA, timeout=60))
            if r.status_code in (429, 502, 503, 504):
                raise requests.HTTPError(str(r.status_code))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  retry {i + 1}/{tries}: {e}")
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"giving up on {url}")


def save(name, payload):
    """Write a raw file with its retrieval date."""
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_text(json.dumps({"retrieved": dt.date.today().isoformat(), **payload},
                                       ensure_ascii=False, indent=1), encoding="utf-8")


def fetch_duksmaps():
    """The DuksMaps POI dataset (366 places, ratings, reviews) published on Kaggle."""
    if not DUKSMAPS.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        r = requests.get(DUKSMAPS_URL, headers=UA, timeout=300)
        r.raise_for_status()
        DUKSMAPS.write_bytes(r.content)
    print("DuksMaps:", len(json.loads(DUKSMAPS.read_text(encoding="utf-8"))), "places")


def fetch_wikidata(qids):
    """Labels, descriptions, coordinates, classes and Wikipedia links of the seed items."""
    ents = {}
    for i in range(0, len(qids), 50):
        ents.update(http_json("https://www.wikidata.org/w/api.php", {
            "action": "wbgetentities", "ids": "|".join(qids[i:i + 50]), "format": "json",
            "props": "labels|descriptions|claims|sitelinks", "languages": "en|fr|ar"})["entities"])
    save("wikidata.json", {"entities": ents})
    return ents


def fetch_wikipedia(ents):
    """Lead-section summary of each item's Wikipedia article (English first, then French)."""
    out = {}
    for q, e in ents.items():
        for lang in ("en", "fr"):
            title = e.get("sitelinks", {}).get(f"{lang}wiki", {}).get("title")
            if title:
                s = http_json(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title, safe='')}")
                out[q] = {"lang": lang, "title": s.get("title"), "extract": s.get("extract"),
                          "url": s.get("content_urls", {}).get("desktop", {}).get("page")}
                break
        time.sleep(1)
    save("wikipedia.json", {"summaries": out})


def overpass(query):
    """Run an Overpass query, trying a second public endpoint if the first fails."""
    for url in OVERPASS:
        try:
            return http_json(url, data={"data": f"[out:json][timeout:120];{query}out tags center;"}, tries=3)["elements"]
        except RuntimeError:
            continue
    raise RuntimeError("all Overpass endpoints failed")


def wd_point(entity):
    """(lat, lon) of a Wikidata entity, or None."""
    try:
        v = entity["claims"]["P625"][0]["mainsnak"]["datavalue"]["value"]
        return v["latitude"], v["longitude"]
    except (KeyError, IndexError):
        return None


def fetch_osm(seed, ents):
    """OSM elements: tagged with our Wikidata ids (hours/fees), explicit refs, and 'find' candidates."""
    # one small query: each Wikidata id looked up only within 3 km of its own coordinates
    # (a country-wide tag search times out on the public Overpass servers)
    parts = "".join(f'nwr(around:3000,{pt[0]},{pt[1]})["wikidata"="{q}"];'
                    for q, e in ents.items() if (pt := wd_point(e)))
    els = overpass(f"({parts});")
    refs = [p["osm"].split("/") for p in seed if p.get("osm")]
    if refs:
        els += overpass("(" + "".join(f"{t}({i});" for t, i in refs) + ");")
    finds = {}
    for p in seed:
        if p.get("find"):
            f = p["find"]
            finds[p["id"]] = overpass(f'nwr(around:{f["radius_m"]},{f["near"][0]},{f["near"][1]}){OSM_KINDS[f["kind"]]};')
            time.sleep(2)
    save("osm.json", {"elements": els, "finds": finds})
    print("OSM:", len(els), "linked elements,", sum(map(len, finds.values())), "find candidates")


def main():
    """Fetch everything the catalog builder needs (skips files already in data/raw/)."""
    seed = json.loads(CATALOG_SEED.read_text(encoding="utf-8"))["places"]
    assert all(p["city"] in CITIES for p in seed), "seed city outside config.CITIES"
    qids = sorted({p["wikidata"] for p in seed if p.get("wikidata")})
    fetch_duksmaps()
    if not (RAW / "wikidata.json").exists():
        fetch_wikidata(qids)
    ents = json.loads((RAW / "wikidata.json").read_text(encoding="utf-8"))["entities"]
    print("Wikidata:", len(ents), "items")
    if not (RAW / "wikipedia.json").exists():
        fetch_wikipedia(ents)
    if not (RAW / "osm.json").exists():
        fetch_osm(seed, ents)
    print(f"Raw sources in {RAW}. Next: python -m data.build_catalog")


if __name__ == "__main__":
    main()
