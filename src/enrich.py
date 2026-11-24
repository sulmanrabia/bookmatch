"""Enrich Goodbooks-10k with Open Library subjects and page counts.

Run from the project folder:  python src/enrich.py
The Open Library Books API (https://openlibrary.org/dev/docs/api/books) takes many ISBNs per request.
Results are cached in data/processed/openlibrary_cache.json, so a rerun only fetches what is missing.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

RAW = Path("data/raw/books.csv")
CACHE = Path("data/processed/openlibrary_cache.json")
OUT = Path("data/processed/openlibrary.parquet")
URL = "https://openlibrary.org/api/books"
HEADERS = {"User-Agent": "BookMatch student project (github.com/sulmanrabia)"}
BATCH = 50
SUBJECT_FIELDS = ("subjects", "subject_people", "subject_places", "subject_times")


def isbn_keys(books):
    """Goodbooks drops leading zeros in isbn and stores isbn13 as a float: repair both."""
    isbn10 = books["isbn"].astype("string").str.strip().str.zfill(10)
    isbn13 = books["isbn13"].astype("Int64").astype("string")
    return pd.DataFrame({"book_id": books["book_id"], "isbn10": isbn10, "isbn13": isbn13})


def parse(rec):
    """Keep only what we use from one Open Library record."""
    if not rec:
        return None
    subjects = [s["name"] for f in SUBJECT_FIELDS for s in rec.get(f, [])]
    return {"ol_subjects": subjects, "ol_pages": rec.get("number_of_pages"),
            "ol_url": rec.get("url")}


def fetch(keys, cache):
    """Ask the API for every ISBN not yet in the cache, BATCH at a time."""
    todo = [k for k in keys if k not in cache]
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        params = {"bibkeys": ",".join(f"ISBN:{k}" for k in chunk), "format": "json", "jscmd": "data"}
        for attempt in range(3):
            try:
                r = requests.get(URL, params=params, headers=HEADERS, timeout=30)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  retry {attempt + 1}: {e}")
                time.sleep(5 * (attempt + 1))
        else:
            continue                              # skip this batch; the next run tries again
        data = r.json()
        for k in chunk:
            cache[k] = parse(data.get(f"ISBN:{k}"))   # None = not in Open Library
        CACHE.write_text(json.dumps(cache))
        print(f"{min(i + BATCH, len(todo))}/{len(todo)} ISBNs fetched")
        time.sleep(1)                             # be polite: about one request per second


def to_token(subject):
    """'Fantasy fiction' -> 'fantasy-fiction': one token per subject, like the tags."""
    return re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")


def main():
    books = pd.read_csv(RAW, dtype={"isbn": str})
    ids = isbn_keys(books)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    fetch(ids["isbn13"].dropna().tolist(), cache)
    not_found = [pd.isna(k) or cache.get(k) is None for k in ids["isbn13"]]
    fetch(ids.loc[not_found, "isbn10"].dropna().tolist(), cache)

    rows = []
    for book_id, i10, i13 in ids.itertuples(index=False):
        rec = (cache.get(i13) if pd.notna(i13) else None) or (cache.get(i10) if pd.notna(i10) else None)
        rec = rec or {"ol_subjects": [], "ol_pages": None, "ol_url": None}
        tokens = list(dict.fromkeys(t for t in map(to_token, rec["ol_subjects"]) if t))
        rows.append({"book_id": book_id, "found": rec["ol_url"] is not None,
                     "ol_subjects": " | ".join(rec["ol_subjects"]), "ol_text": " ".join(tokens),
                     "ol_n_subjects": len(tokens), "ol_pages": rec["ol_pages"], "ol_url": rec["ol_url"]})
    out = pd.DataFrame(rows)
    out["ol_pages"] = pd.to_numeric(out["ol_pages"], errors="coerce")
    out.to_parquet(OUT, index=False)

    print(f"Found: {out['found'].mean():.1%} | with subjects: {(out['ol_n_subjects'] > 0).mean():.1%} "
          f"| with page count: {out['ol_pages'].notna().mean():.1%}")


if __name__ == "__main__":
    main()
