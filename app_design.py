"""BookMatch - design skeleton. Run with: streamlit run app_design.py

The look is final; the recommendations are placeholders (shared tags).
When the model is ready, replace get_recommendations() with the real recommender.
"""
import base64
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data" / "processed"
ASSETS = Path(__file__).parent / "assets"


def image_url(name):
    """Embed a local image so CSS can use it (works locally and when deployed)."""
    path = ASSETS / name
    if not path.exists():
        return None
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')};base64,{data}"

st.set_page_config(page_title="BookMatch", page_icon="📚", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2.5rem; max-width: 1200px; }

.hero { position: relative; border-radius: 20px; overflow: hidden; padding: 3.2rem 2.5rem;
        margin-bottom: 1.5rem; background: #293241 center / cover no-repeat; }
.hero::before { content: ""; position: absolute; inset: 0;
                background: linear-gradient(90deg, rgba(20,26,36,.85) 0%, rgba(20,26,36,.45) 60%, rgba(20,26,36,.15) 100%); }
.hero > * { position: relative; }
.hero .hero-title { color: #FAF8F5 !important; }
.hero p { color: #E6E1D8 !important; }
.footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #E5DED3;
          color: #8A939C; font-size: .82rem; }
.footer a { color: #3D5A80; text-decoration: none; }
.hero-title { font-family: 'Fraunces', serif; font-size: 3rem; line-height: 1.1;
           color: #1F2933; margin: 0 0 .4rem 0; letter-spacing: -0.02em; }
.hero p  { color: #5B6670; font-size: 1.1rem; margin: 0 0 1.6rem 0; }
.section-title { font-family: 'Fraunces', serif; font-size: 1.5rem; color: #1F2933;
                 margin: 1.8rem 0 .9rem 0; }

.card { background: #FFFFFF; border-radius: 14px; padding: 12px; height: 100%;
        box-shadow: 0 1px 2px rgba(31,41,51,.06), 0 4px 14px rgba(31,41,51,.06);
        transition: transform .15s ease, box-shadow .15s ease; }
.card:hover { transform: translateY(-3px);
              box-shadow: 0 2px 4px rgba(31,41,51,.08), 0 10px 24px rgba(31,41,51,.10); }
.cover-wrap { position: relative; width: 100%; aspect-ratio: 2 / 3; border-radius: 8px; overflow: hidden; }
.cover-img { position: absolute; inset: 0; background-size: cover; background-position: center; }
.cover-fallback { position: absolute; inset: 0; display: flex;
                  align-items: center; justify-content: center; padding: 10px;
                  background: linear-gradient(160deg, #3D5A80, #293241); color: #FAF8F5;
                  font-family: 'Fraunces', serif; font-size: .95rem; text-align: center; }
.badge { display: inline-block; margin-top: 10px; padding: 2px 8px; border-radius: 999px;
         background: #E3EBF4; color: #3D5A80; font-size: .75rem; font-weight: 600; }
.title { font-weight: 600; color: #1F2933; font-size: .92rem; line-height: 1.3; margin-top: 6px;
         display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.author { color: #5B6670; font-size: .82rem; margin-top: 2px; }
.rating { color: #B7791F; font-size: .8rem; margin-top: 4px; }
.chips { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 4px; }
.chip { background: #F0ECE6; color: #5B6670; border-radius: 999px; padding: 1px 8px;
        font-size: .7rem; }
</style>
""", unsafe_allow_html=True)


# ---------- Data ----------
@st.cache_data
def load():
    books = pd.read_parquet(DATA / "books.parquet").set_index("book_id")
    tags = pd.read_parquet(DATA / "book_tags.parquet")
    bayes = pd.read_parquet(DATA / "bayes.parquet")["bayes"]
    book_tags = tags.groupby("book_id")["tag_name"].apply(list).to_dict()
    return books, book_tags, bayes


books, book_tags, bayes = load()


def get_recommendations(liked, k=10, hide_authors=True):
    """PLACEHOLDER: books sharing the most tags with the favourites.
    Replace with the real recommender (rec.recommend / rerank) later."""
    liked_tags = {t for b in liked for t in book_tags.get(b, [])}
    scores = pd.Series({b: len(liked_tags & set(t)) for b, t in book_tags.items()})
    scores = scores.drop(liked, errors="ignore")
    if hide_authors:
        authors = set(books.loc[liked, "main_author"])
        scores = scores[~books.loc[scores.index, "main_author"].isin(authors).values]
    scores = (scores + bayes.reindex(scores.index).fillna(0) / 10).nlargest(k)
    return pd.DataFrame({"book_id": scores.index,
                         "match": scores.values / scores.max()})


def card(book_id, match=None, liked=()):
    b = books.loc[book_id]
    title, author = escape(b["title"]), escape(b["main_author"])
    url = b["image_url"]
    # The title card sits underneath; the cover image is drawn on top if it loads.
    img = (f'<div class="cover-img" style="background-image:url(\'{escape(url)}\')"></div>'
           if isinstance(url, str) and "nophoto" not in url else "")
    cover = f'<div class="cover-wrap"><div class="cover-fallback">{title}</div>{img}</div>'
    shared = [t for t in book_tags.get(book_id, []) if t in
              {x for l in liked for x in book_tags.get(l, [])}][:3]
    chips = "".join(f'<span class="chip">{escape(t)}</span>'
                    for t in (shared or book_tags.get(book_id, [])[:3]))
    badge = f'<span class="badge">{match:.0%} match</span>' if match is not None else ""
    return (f'<div class="card">{cover}{badge}'
            f'<div class="title">{title}</div><div class="author">{author}</div>'
            f'<div class="rating">★ {b["average_rating"]:.2f}</div>'
            f'<div class="chips">{chips}</div></div>')


def grid(items, n_cols=5):
    for start in range(0, len(items), n_cols):
        cols = st.columns(n_cols, gap="medium")
        for col, html in zip(cols, items[start:start + n_cols]):
            col.markdown(html, unsafe_allow_html=True)
        st.write("")


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Settings")
    method = st.radio("Recommend by",
                      ["Smart match", "Similar themes", "Readers like you"],
                      help="Placeholder: all three give the same result until the model is plugged in.")
    k = st.slider("Number of books", 5, 20, 10, step=5)
    hide_authors = st.toggle("Hide authors I already picked", value=True)

# ---------- Main ----------
banner = image_url("banner.jpg")
banner_css = f"background-image: url('{banner}');" if banner else ""
st.markdown(f'<div class="hero" style="{banner_css}">'
            '<div class="hero-title">Find your next book</div>'
            '<p>Pick a few books you loved. BookMatch finds what to read next.</p></div>',
            unsafe_allow_html=True)

tab_rec, tab_map = st.tabs(["For you", "Reading-taste map"])

with tab_rec:
    labels = (books["title"] + " — " + books["main_author"]).to_dict()
    liked = st.multiselect("Your favourite books", options=list(labels),
                           format_func=labels.get, max_selections=10,
                           placeholder="Start typing a title, e.g. The Hunger Games")

    if liked:
        recs = get_recommendations(liked, k=k, hide_authors=hide_authors)
        st.markdown('<div class="section-title">Recommended for you</div>', unsafe_allow_html=True)
        grid([card(r.book_id, r.match, liked) for r in recs.itertuples()])
    else:
        st.markdown('<div class="section-title">Popular with readers</div>', unsafe_allow_html=True)
        grid([card(b) for b in bayes.nlargest(10).index])

with tab_map:
    st.info("The reading-taste map from Step 4 goes here.")

st.markdown('<div class="footer">Built by Rabi · Data: Goodbooks-10k · '
            '<a href="https://github.com/sulmanrabia">GitHub</a></div>',
            unsafe_allow_html=True)
