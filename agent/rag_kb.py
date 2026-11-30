"""RAG knowledge base: embeds data/docs/*.txt into Chroma and returns the top-k passages for a query."""
import hashlib
import re
from functools import lru_cache

from config import CHROMA_DIR, DOCS

COLLECTION = "algeria_attractions"


def load_chunks():
    """Split every fact sheet into one chunk per line, tagged with the place id."""
    chunks = []
    for path in sorted(DOCS.glob("*.txt")):
        for j, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                chunks.append({"id": f"{path.stem}_{j}", "text": line.strip(), "place": path.stem})
    return chunks


def fingerprint(chunks):
    """Hash of the embedder and every chunk id and text: any change triggers a rebuild (not just a new count)."""
    from config import EMBED_MODEL  # a new embedder also invalidates the index (different vector space)
    body = EMBED_MODEL + "\n" + "\n".join(f"{c['id']}\t{c['text']}" for c in chunks)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def collection():
    """Open the persistent Chroma collection, rebuilding it when the docs changed; None if Chroma is missing."""
    try:
        import chromadb
        from training.features import embed
    except ImportError:
        return None
    client, chunks = chromadb.PersistentClient(path=str(CHROMA_DIR)), load_chunks()
    meta = {"hnsw:space": "cosine", "docs_hash": fingerprint(chunks)}
    col = client.get_or_create_collection(COLLECTION, metadata=meta)
    if (col.metadata or {}).get("docs_hash") != meta["docs_hash"] or col.count() != len(chunks):
        client.delete_collection(COLLECTION)  # drops stale and orphaned chunks too
        col = client.create_collection(COLLECTION, metadata=meta)
        col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
                embeddings=embed([c["text"] for c in chunks]).tolist(),
                metadatas=[{"place": c["place"]} for c in chunks])
    return col


def _lexical_search(query, k, place):
    """Word-overlap fallback used when Chroma / sentence-transformers are unavailable."""
    words = set(re.findall(r"\w{3,}", query.lower()))
    chunks = [c for c in load_chunks() if place is None or c["place"] == place]
    chunks.sort(key=lambda c: -len(words & set(re.findall(r"\w{3,}", c["text"].lower()))))
    return [c["text"] for c in chunks[:k]]


def search(query, k=3, place=None):
    """Return the k most relevant passages (optionally restricted to one place id)."""
    col = collection()
    if col is None:
        return _lexical_search(query, k, place)
    from training.features import embed
    res = col.query(query_embeddings=embed([query]).tolist(), n_results=k,
                    where={"place": place} if place else None)
    return res["documents"][0] if res["documents"] else []


def facts_for(place_ids, query_hint="tips best time to visit", k=2):
    """Top passages for each recommended place, as {id: [passages]}."""
    return {pid: search(f"{pid.replace('_', ' ')} {query_hint}", k=k, place=pid) for pid in place_ids}


if __name__ == "__main__":
    for q in ["opening hours of Timgad", "where to eat seafood in Algiers", "indoor visit in Constantine when it rains"]:
        print(f"\nQ: {q}")
        for passage in search(q, k=3):
            print("  -", passage)
