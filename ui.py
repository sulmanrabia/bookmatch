"""Shared helpers for the BookMatch app: styling, book data, the hybrid recommender and book cards.

The books and models come from the project pipeline:
  data/processed/books.parquet, book_tags.parquet   (src/data.py)
  models/book_ids.npy, content_matrix.npz,
  cf_item_factors.npy, popularity_score.npy,
  popularity_count.npy                               (notebook 03)
  models/hybrid_weight.json                          (notebook 04)
If they are missing, a small placeholder list is used so the app still opens.
"""
import base64
import json
import re
from pathlib import Path
from urllib.parse import quote_plus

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
# The weight is chosen in notebook 04, section 5.1, on hidden training ratings, and saved to
# models/hybrid_weight.json. 0.25 is only used if that file has not been created yet.
def _hybrid_weight(default=0.25):
    try:
        return float(json.loads((MODELS / "hybrid_weight.json").read_text())["w_cf"])
    except (OSError, ValueError, KeyError):
        return default


HYBRID_WEIGHT_CF = _hybrid_weight()

# Tags that describe reading status, not content (same list as notebook 03)
NOISE_TAGS = {"to-read", "currently-reading", "favorites", "favourites", "owned", "books-i-own",
              "default", "my-books", "library", "kindle", "ebook", "audiobook", "wish-list", "re-read"}

# Where a reader can find a book. Goodreads and Open Library link to the book itself; the others are
# searches by title and author. If a search link stops filling in the title, adjust its format here.
LIBRARY_SEARCH = "https://www.overdrive.com/search?q={q}"            # OverDrive/Libby: e-books and audiobooks from libraries
AUDIOBOOK_SEARCH = "https://www.storytel.com/se/search?query={q}"     # Storytel (audiobooks, Sweden)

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

    # Open Library pages found by src/enrich.py (missing file: the app searches Open Library instead)
    ol_file = DATA / "openlibrary.parquet"
    ol_urls = (pd.read_parquet(ol_file, columns=["book_id", "ol_url"]).dropna().set_index("book_id")["ol_url"]
               if ol_file.exists() else pd.Series(dtype=str))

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
            "goodreads_id": int(row["goodreads_book_id"]) if pd.notna(row.get("goodreads_book_id")) else None,
            "ol_url": ol_urls.get(bid),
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
        "popularity": np.load(MODELS / "popularity_score.npy"),      # smoothed like rate ("Most loved")
        # number of likes ("Most read"); older model folders may not have it yet
        "popularity_count": (np.load(MODELS / "popularity_count.npy")
                             if (MODELS / "popularity_count.npy").exists() else None),
    }


BOOKS, USING_REAL_DATA = load_books()
BOOKS_BY_ID = {b["book_id"]: b for b in BOOKS}
MODEL = load_models() if USING_REAL_DATA else None
if MODEL is not None:
    BOOK_POS = {int(b): i for i, b in enumerate(MODEL["book_ids"])}
    POP_ORDER = np.argsort(-MODEL["popularity"])                     # best liked first
    COUNT_ORDER = (np.argsort(-MODEL["popularity_count"])            # most liked by number first
                   if MODEL["popularity_count"] is not None else None)
else:
    BOOK_POS, POP_ORDER, COUNT_ORDER = {}, None, None


def popular_books(n=8):
    """The books with the most likes, used before a reader has picked anything.

    This is the "most liked" baseline from notebooks 03 and 04: widely read books that most
    readers enjoyed, a safe start for someone the app knows nothing about yet.
    """
    order = COUNT_ORDER if COUNT_ORDER is not None else POP_ORDER
    if order is None:
        return sorted(BOOKS, key=lambda b: b["avg_rating"], reverse=True)[:n]
    return [BOOKS[i] for i in order[:n]]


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
                f'url("data:image/svg+xml;base64,{flower}") no-repeat right 2px bottom 0 / auto 36vh, '
                'radial-gradient(rgba(104,83,60,.05) .6px, transparent .6px) 0 0 / 6px 6px, #FFFBF3 !important; }')
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_state():
    st.session_state.setdefault("favourites", [])   # list of book_ids
    st.session_state.setdefault("bookshelf", {})    # book_id -> status
    st.session_state.setdefault("why_book", None)   # (seed_id, rec_id)
    st.session_state.setdefault("mood", "thoughtful")   # chosen reading mood (one is open when the page loads)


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
# Reading moods (homepage): a mood is a set of tags, matched against each book's tags
# ---------------------------------------------------------------------------
ICON_PATHS = {
    "heart": "M12 20s-7-4.5-7-10a4 4 0 0 1 7-2.5A4 4 0 0 1 19 10c0 5.5-7 10-7 10z",
    "search": "M11 4a7 7 0 1 0 0 14a7 7 0 1 0 0-14M20 20l-4-4",
    "sun": "M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6L19 19M5 19l1.4-1.4M17.6 6.4L19 5",
    "book": "M4 5c3-1 6-1 8 1c2-2 5-2 8-1v14c-3-1-6-1-8 1c-2-2-5-2-8-1zM12 6v14",
}

MOODS = [
    {"key": "heartfelt", "label": "Something heartfelt", "icon": "heart",
     "blurb": "Moving stories about relationships, family and life.",
     "tags": {"literary-fiction", "contemporary", "romance", "family", "love", "drama",
              "relationships", "women", "contemporary-fiction", "chick-lit", "society"},
     "bg": "#EBDDD8", "ink": "#7A3B45", "ribbon": "#A8606A"},
    {"key": "mystery", "label": "A little mystery", "icon": "search",
     "blurb": "Suspense, and wanting to find out what happens next.",
     "tags": {"mystery", "thriller", "suspense", "crime", "mystery-thriller", "detective",
              "psychological-thriller", "murder-mystery", "mystery-suspense", "gothic"},
     "bg": "#DCE0D1", "ink": "#465440", "ribbon": "#71825F"},
    {"key": "escape", "label": "An escape from reality", "icon": "sun",
     "blurb": "Another world to disappear into for a while.",
     "tags": {"fantasy", "adventure", "magic", "magical-realism", "epic-fantasy", "high-fantasy",
              "urban-fantasy", "science-fiction", "sci-fi-fantasy", "dragons", "fairy-tales"},
     "bg": "#ECDFC4", "ink": "#6E5530", "ribbon": "#B08A4E"},
    {"key": "thoughtful", "label": "Something thoughtful", "icon": "book",
     "blurb": "Books that make you reflect, learn or see life differently.",
     "tags": {"philosophy", "classics", "literary-fiction", "literature", "psychology",
              "non-fiction", "history", "spirituality", "essays", "politics", "dystopia"},
     "bg": "#D9DFE4", "ink": "#2E4760", "ribbon": "#5C7790"},
]
MOODS_BY_KEY = {m["key"]: m for m in MOODS}

# Position of every book in the "most loved" order, used to break ties between books
_POP_RANK = ({int(i): r for r, i in enumerate(POP_ORDER)} if POP_ORDER is not None else {})


def mood_books(mood_key, n=8, exclude=()):
    """Books that fit a reading mood: most matching tags first, then the best-liked books."""
    tags = MOODS_BY_KEY[mood_key]["tags"]
    scored = []
    for pos, book in enumerate(BOOKS):
        if book["book_id"] in exclude:
            continue
        hits = len(tags & set(book["subjects"]))
        if hits:
            scored.append((-hits, _POP_RANK.get(pos, -book["avg_rating"]), pos))
    scored.sort()
    picked, used_series = [], set()
    for _, _, pos in scored:
        book = BOOKS[pos]
        if book["series"] and book["series"] in used_series:
            continue                                           # at most one book per series
        if book["series"]:
            used_series.add(book["series"])
        picked.append(book)
        if len(picked) == n:
            break
    return picked


_BOW = (
    '<svg class="mood-bow" aria-hidden="true" viewBox="0 0 60 56" width="60" height="56">'
    '<g fill="{c}" stroke="rgba(60,40,30,.35)" stroke-width="1">'
    '<path d="M30 26 C 20 10, 4 10, 6 22 C 8 32, 22 30, 30 26Z"/>'
    '<path d="M30 26 C 40 10, 56 10, 54 22 C 52 32, 38 30, 30 26Z"/>'
    '<path d="M28 28 C 24 38, 20 46, 14 54 L 22 52 L 25 56 C 28 46, 30 38, 31 29Z"/>'
    '<path d="M32 28 C 36 38, 40 46, 46 54 L 38 52 L 35 56 C 32 46, 30 38, 29 29Z"/>'
    '<ellipse cx="30" cy="26" rx="5.5" ry="5"/></g>'
    '<path d="M12 18 C 16 15, 22 16, 26 22 M48 18 C 44 15, 38 16, 34 22" stroke="rgba(255,255,255,.35)" '
    'stroke-width="1.2" fill="none"/></svg>'
)


def mood_card_html(mood, chosen=False):
    """One mood as an index card; the chosen one gets a stitched edge and a ribbon with a bow."""
    stitched = f"outline:1.5px dashed {mood['ribbon']};outline-offset:-9px;" if chosen else ""
    ribbon = (f'<div class="mood-ribbon" aria-hidden="true"><span style="background-color:{mood["ribbon"]}"></span></div>'
              + _BOW.format(c=mood["ribbon"])) if chosen else ""
    icon = (f'<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round"><path d="{ICON_PATHS[mood["icon"]]}"/></svg>')
    return (
        f'<div class="mood-card{" chosen" if chosen else ""}" style="background-color:{mood["bg"]};{stitched}">'
        f'{ribbon}<div class="mood-head" style="color:{mood["ink"]}">'
        f'<span class="mood-icon" aria-hidden="true">{icon}</span>'
        f'<span class="mood-title">{mood["label"]}</span></div>'
        f'<div class="mood-blurb">{mood["blurb"]}</div></div>'
    )


@st.cache_data
def flower_data_uri():
    """The flower print as a data URI, for the top of the homepage (None if the file is missing)."""
    f = ASSETS / "flower_print.svg"
    return "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else None


# ---------------------------------------------------------------------------
# Where to read or listen
# ---------------------------------------------------------------------------
def book_links(book):
    """(name, url, what it offers) for one book. Search links use the title without its series tag."""
    title = SERIES_RE.sub("", book["title"]).strip()
    q = quote_plus(f"{title} {book['author']}")
    links = []
    if book.get("goodreads_id"):
        links.append(("Goodreads", f"https://www.goodreads.com/book/show/{book['goodreads_id']}",
                      "Reviews, editions and where to buy"))
    links.append(("Open Library", book.get("ol_url") or f"https://openlibrary.org/search?q={q}",
                  "Free, run by the Internet Archive; many books can be borrowed online"))
    links.append(("Your library", LIBRARY_SEARCH.format(q=q),
                  "E-books and audiobooks through Libby / OverDrive"))
    links.append(("Storytel", AUDIOBOOK_SEARCH.format(q=q), "Audiobook and e-book subscription"))
    return links


def find_book_html(book):
    """The "Find this book" note on the Why this book? page."""
    items = "".join(
        f'<a class="find-link" href="{url}" target="_blank" rel="noopener noreferrer">'
        f'<span class="find-name">{name} ↗</span><span class="find-note">{note}</span></a>'
        for name, url, note in book_links(book))
    return (f'<div class="find-book"><div class="eyebrow">Find this book</div>'
            f'<p class="muted" style="margin:.2rem 0 .9rem">Where to read or listen to <i>{book["title"]}</i>. '
            f'Links open in a new tab; search links show what each service has.</p>'
            f'<div class="find-links">{items}</div></div>')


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
    """Cover card with title, author and optional favourite / shelf buttons.

    The card sits in its own container, so the CSS can give every card in a row the same height
    and line the buttons up along the bottom, however long the titles are.
    """
    match = f'<div class="match">{score:.0%} match</div>' if score is not None else ""
    goodreads = (f'<a class="card-link" href="https://www.goodreads.com/book/show/{book["goodreads_id"]}" '
                 f'target="_blank" rel="noopener noreferrer">Goodreads ↗</a>') if book.get("goodreads_id") else ""
    with st.container(key=f"bookcard_{key}"):
        st.markdown(
            f'<div class="book-card">{cover_html(book)}'
            f'<div class="card-title">{book["title"]}</div>'
            f'<div class="card-meta">{book["author"]} · {book["year"]} · ★ {book["avg_rating"]}</div>'
            f"{match}{goodreads}</div>",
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
