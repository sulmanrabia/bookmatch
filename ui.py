"""Shared helpers for the BookMatch app: styling, book data, the hybrid recommender and book cards.

The books and models come from the notebooks:
  data/processed/books.parquet, book_tags.parquet   (notebook 02)
  models/book_ids.npy, content_matrix.npz,
  cf_item_factors.npy, popularity_score.npy          (notebook 03)
If they are missing, a small placeholder list is used so the app still opens.
"""
import base64
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

COVER_COLOURS = ["#762F3D", "#243C54", "#5C6B4E", "#8A5A3B", "#3E3A52", "#9C6B5A"]

# Share of collaborative filtering in the hybrid score (the rest is content-based).
# 0.25 was chosen in notebook 04, section 5.1: the highest precision with broad coverage.
HYBRID_WEIGHT_CF = 0.25

# Tags that describe reading status, not content (same list as notebook 03)
NOISE_TAGS = {"to-read", "currently-reading", "favorites", "favourites", "owned", "books-i-own",
              "default", "my-books", "library", "kindle", "ebook", "audiobook", "wish-list", "re-read"}

SERIES_RE = re.compile(r"\(([^()#]+?),?\s*#\s*[\d.]+\)\s*$")


# ---------------------------------------------------------------------------
# Data and models
# ---------------------------------------------------------------------------
def _placeholder_books():
    rows = [
        (1, "Pride and Prejudice", "Jane Austen", 1813, ["romance", "classics", "society", "england"], 4.3),
        (2, "Jane Eyre", "Charlotte Brontë", 1847, ["romance", "classics", "gothic", "england"], 4.1),
        (3, "Nineteen Eighty-Four", "George Orwell", 1949, ["dystopia", "politics", "classics", "science fiction"], 4.2),
        (4, "Brave New World", "Aldous Huxley", 1932, ["dystopia", "science fiction", "society", "classics"], 4.0),
        (5, "The Hobbit", "J. R. R. Tolkien", 1937, ["fantasy", "adventure", "dragons", "classics"], 4.3),
        (6, "A Wizard of Earthsea", "Ursula K. Le Guin", 1968, ["fantasy", "magic", "adventure", "coming of age"], 4.0),
    ]
    return [{"book_id": b, "title": t, "author": a, "year": y, "subjects": s, "avg_rating": r,
             "cover_url": None, "series": None, "genre": s[0]} for b, t, a, y, s, r in rows]


@st.cache_data(show_spinner="Opening the bookshop…")
def load_books():
    """All books as a list of dicts, in the same order as the saved models."""
    if not (DATA / "books.parquet").exists() or not (MODELS / "book_ids.npy").exists():
        return _placeholder_books(), False

    book_ids = np.load(MODELS / "book_ids.npy")
    books = pd.read_parquet(DATA / "books.parquet").set_index("book_id").reindex(book_ids)

    # The strongest content tags of every book, used on the cards and on "Why this book?"
    tags = pd.read_parquet(DATA / "book_tags.parquet")
    if "book_id" not in tags.columns and "goodreads_book_id" in tags.columns:
        tags = tags.merge(books.reset_index()[["book_id", "goodreads_book_id"]], on="goodreads_book_id")
    tag_col = "tag_name" if "tag_name" in tags.columns else "tag_id"
    tags[tag_col] = tags[tag_col].astype(str).str.strip().str.lower()
    tags = tags[~tags[tag_col].isin(NOISE_TAGS)]
    if "count" in tags.columns:
        tags = tags.sort_values("count", ascending=False)
    top_tags = tags.groupby("book_id")[tag_col].apply(lambda s: list(dict.fromkeys(s))[:8])

    title_col = "title" if "title" in books.columns else "original_title"
    author_col = "main_author" if "main_author" in books.columns else "authors"
    result = []
    for bid, row in books.iterrows():
        title = str(row.get(title_col, ""))
        year = row.get("original_publication_year")
        url = row.get("image_url")
        series = SERIES_RE.search(title)
        genre = str(row.get("genre", "") or "").split("|")[0].strip().lower()
        result.append({
            "book_id": int(bid),
            "title": title,
            "author": str(row.get(author_col, "")),
            "year": int(year) if pd.notna(year) else "–",
            "subjects": top_tags.get(bid, []),
            "avg_rating": round(float(row.get("average_rating", 0) or 0), 2),
            "cover_url": url if isinstance(url, str) and url.startswith("http") and "nophoto" not in url else None,
            "series": series.group(1).strip() if series else None,
            "genre": genre if genre and genre != "nan" else "",
        })
    return result, True


@st.cache_resource(show_spinner="Loading the recommender…")
def load_models():
    if not (MODELS / "content_matrix.npz").exists():
        return None
    return {
        "book_ids": np.load(MODELS / "book_ids.npy"),
        "content": sparse.load_npz(MODELS / "content_matrix.npz").tocsr(),
        "cf": np.load(MODELS / "cf_item_factors.npy"),
        "popularity": np.load(MODELS / "popularity_score.npy"),
    }


BOOKS, USING_REAL_DATA = load_books()
BOOKS_BY_ID = {b["book_id"]: b for b in BOOKS}
MODEL = load_models() if USING_REAL_DATA else None
if MODEL is not None:
    BOOK_POS = {int(b): i for i, b in enumerate(MODEL["book_ids"])}
    POP_ORDER = np.argsort(-MODEL["popularity"])
else:
    BOOK_POS, POP_ORDER = {}, None


def popular_books(n=8):
    """Most liked books overall, used before a reader has picked anything."""
    if POP_ORDER is None:
        return sorted(BOOKS, key=lambda b: b["avg_rating"], reverse=True)[:n]
    return [BOOKS[i] for i in POP_ORDER[:n]]


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def load_css():
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    # The muted flower print is added here, because a CSS file cannot read files from assets/ itself
    flower_file = ASSETS / "flower_print.svg"
    if flower_file.exists():
        flower = base64.b64encode(flower_file.read_bytes()).decode()
        css += ('\n[data-testid="stSidebar"] { background: '
                f'url("data:image/svg+xml;base64,{flower}") no-repeat right 8px bottom 0 / auto 36vh, #EDE5D9 !important; }}')
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_state():
    st.session_state.setdefault("favourites", [])   # list of book_ids
    st.session_state.setdefault("bookshelf", {})    # book_id -> status
    st.session_state.setdefault("why_book", None)   # (seed_id, rec_id)


# ---------------------------------------------------------------------------
# Recommendations: hybrid of collaborative filtering and content-based
# ---------------------------------------------------------------------------
def _z(scores):
    return (scores - scores.mean()) / (scores.std() + 1e-9)


def similarity(a, b):
    """Content similarity between two books (cosine of their tag + subject vectors), 0 to 1."""
    if MODEL is not None and a["book_id"] in BOOK_POS and b["book_id"] in BOOK_POS:
        X = MODEL["content"]
        return float(X[BOOK_POS[a["book_id"]]].multiply(X[BOOK_POS[b["book_id"]]]).sum())
    sa, sb = set(a["subjects"]), set(b["subjects"])
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def hybrid_scores(seed_idx, weight_cf=HYBRID_WEIGHT_CF):
    """Score every book for a reader who picked the books at positions seed_idx."""
    X, F = MODEL["content"], MODEL["cf"]
    cf = F @ F[seed_idx].sum(axis=0)                                   # fold-in, as in notebook 04
    content = X @ np.asarray(X[seed_idx].mean(axis=0)).ravel()
    return weight_cf * _z(cf) + (1 - weight_cf) * _z(content)


def get_recommendations(seed_ids, n=6):
    """Return a list of (book, match 0–1, seed_book), at most one book per series."""
    seeds = [s for s in seed_ids if s in BOOKS_BY_ID]
    if not seeds:
        return [(b, None, None) for b in popular_books(n)]

    if MODEL is None:                                                  # placeholder mode
        results = []
        for book in BOOKS:
            if book["book_id"] in seeds:
                continue
            best = max(((similarity(BOOKS_BY_ID[s], book), BOOKS_BY_ID[s]) for s in seeds), key=lambda x: x[0])
            results.append((book, best[0], best[1]))
        return sorted(results, key=lambda x: x[1], reverse=True)[:n]

    seed_idx = [BOOK_POS[s] for s in seeds if s in BOOK_POS]
    scores = hybrid_scores(seed_idx)
    scores[seed_idx] = -np.inf
    lo, hi = np.nanmin(scores[np.isfinite(scores)]), scores.max()

    results, used_series = [], set()
    for i in np.argsort(-scores):
        if not np.isfinite(scores[i]) or len(results) == n:
            break
        book = BOOKS[i]
        if book["series"] and book["series"] in used_series:
            continue                                                   # at most one book per series
        if book["series"]:
            used_series.add(book["series"])
        seed = max((BOOKS_BY_ID[s] for s in seeds), key=lambda s: similarity(s, book))
        match = (scores[i] - lo) / (hi - lo + 1e-9)
        results.append((book, float(match), seed))
    return results


# ---------------------------------------------------------------------------
# HTML pieces
# ---------------------------------------------------------------------------
def cover_html(book):
    if book.get("cover_url"):
        return f'<div class="cover has-img"><img src="{book["cover_url"]}" alt="{book["title"]}"></div>'
    colour = COVER_COLOURS[book["book_id"] % len(COVER_COLOURS)]
    return (
        f'<div class="cover" style="background:{colour}">'
        f'<div class="cover-title">{book["title"]}</div>'
        f'<div class="cover-author">{book["author"]}</div></div>'
    )


def book_card(book, key, score=None, actions=True):
    """Cover card with title, author and optional favourite / shelf buttons."""
    match = f'<div class="match">{score:.0%} match</div>' if score is not None else ""
    st.markdown(
        f'<div class="book-card">{cover_html(book)}'
        f'<div class="card-title">{book["title"]}</div>'
        f'<div class="card-meta">{book["author"]} · {book["year"]} · ★ {book["avg_rating"]}</div>'
        f"{match}</div>",
        unsafe_allow_html=True,
    )
    if not actions:
        return
    bid = book["book_id"]
    c1, c2 = st.columns(2)
    is_fav = bid in st.session_state.favourites
    if c1.button("♥ Saved" if is_fav else "♡ Love", key=f"{key}_fav_{bid}", use_container_width=True):
        if is_fav:
            st.session_state.favourites.remove(bid)
        else:
            st.session_state.favourites.append(bid)
        st.rerun()
    on_shelf = bid in st.session_state.bookshelf
    if c2.button("✓ Shelf" if on_shelf else "+ Shelf", key=f"{key}_shelf_{bid}",
                 use_container_width=True, disabled=on_shelf):
        st.session_state.bookshelf[bid] = "Want to read"
        st.rerun()


def book_grid(books, key, per_row=4, scores=None):
    for start in range(0, len(books), per_row):
        cols = st.columns(per_row, gap="medium")
        for i, book in enumerate(books[start:start + per_row]):
            with cols[i]:
                score = scores[start + i] if scores else None
                book_card(book, key=f"{key}_{start + i}", score=score)


def empty_state(text):
    st.markdown(f'<div class="empty fade-in">{text}</div>', unsafe_allow_html=True)


def page_header(eyebrow, title, lead=None):
    lead_html = f'<p class="lead">{lead}</p>' if lead else ""
    notes = {
        "Discover": "Take your time. The right story has a way of finding you.",
        "My favourites": "A few stories that have found a place on your shelf.",
        "Recommendations": "A fresh chapter might be closer than you think.",
        "Why this book?": "Every good match has a little story behind it.",
        "My bookshelf": "A place for the stories you want to keep close.",
    }
    note = notes.get(eyebrow, "A little note from one reader to another.")
    st.markdown(
        f'<div class="page-heading fade-in"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1>{lead_html}'
        f'<div class="page-handnote">{note}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
