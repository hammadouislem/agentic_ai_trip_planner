"""Writes one RAG fact sheet per place into data/docs/ from the sourced catalog (data/attractions.json).

Only sourced text goes in: Wikipedia/Wikidata/OSM descriptions, DuksMaps descriptions and visitor reviews,
and practical info where a source has it. Missing facts are stated as missing, never filled in.
"""
import json

from config import ATTRACTIONS, DOCS

REQUIRED = ["id", "name", "city", "category", "kind", "description", "lat", "lon", "visit_duration_h",
            "opening_hours", "price_dzd", "sources"]


def load_attractions():
    """Return the attraction catalog as a list of dicts."""
    with open(ATTRACTIONS, encoding="utf-8") as f:
        return json.load(f)


def check_catalog(places):
    """Raise if a field is missing or an id repeats (catches a broken build before the agent uses it)."""
    seen = set()
    for p in places:
        missing = [k for k in REQUIRED if k not in p]
        if missing:
            raise ValueError(f"{p.get('id')}: missing fields {missing}")
        if p["id"] in seen:
            raise ValueError(f"duplicate id {p['id']}")
        seen.add(p["id"])


def practical_line(p):
    """Opening hours, admission and visit length, saying explicitly when open data has no value."""
    hours = (f"opening hours {p['opening_hours_raw']} (OpenStreetMap)" if p.get("opening_hours")
             else "opening hours not available in open data")
    if p["price_dzd"] is not None:
        price = "free admission" if p["price_dzd"] == 0 else f"admission {p['price_dzd']} DZD per person"
    else:
        price = ("a fee is charged but the amount is not published in open data" if p.get("fee_charged")
                 else "admission price not available in open data")
    return (f"{p['name']} practical info: {hours}; {price}; {'indoor' if p.get('indoor') else 'outdoor'} "
            f"{p['kind'].replace('_', ' ')}, plan about {p['visit_duration_h']} hours.")


def render_doc(p):
    """Text of one fact sheet (one fact per line so each line can be a RAG chunk)."""
    lines = [f"{p['name']} ({p['city']}): {p['description']}".strip()]
    if p.get("description_ar") and p["description_ar"] != p["description"]:
        lines.append(f"{p['name']} local description: {p['description_ar']}")
    lines.append(practical_line(p))
    if p.get("rating") is not None and p.get("n_reviews"):
        lines.append(f"{p['name']} visitor rating: {p['rating']}/5 from {p['n_reviews']} DuksMaps reviews.")
    if p.get("reviews"):
        lines.append(f"{p['name']} what visitors say: " + " | ".join(r.replace("\n", " ") for r in p["reviews"]))
    return "\n".join(lines)


def main():
    """Validate the catalog, write data/docs/<id>.txt for every place and delete sheets of removed places."""
    places = load_attractions()
    check_catalog(places)
    DOCS.mkdir(parents=True, exist_ok=True)
    keep = {f"{p['id']}.txt" for p in places}
    for old in DOCS.glob("*.txt"):
        if old.name not in keep:
            old.unlink()
    for p in places:
        (DOCS / f"{p['id']}.txt").write_text(render_doc(p), encoding="utf-8")
    print(f"Wrote {len(places)} fact sheets to {DOCS}")


if __name__ == "__main__":
    main()
