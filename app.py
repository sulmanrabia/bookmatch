"""BookMatch – entry point. Run with: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from ui import init_state, load_css

st.set_page_config(page_title="BookMatch | Find your next story", page_icon="📖", layout="wide")
load_css()
init_state()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/discover.py", title="Discover", icon=":material/search:"),
    st.Page("views/favourites.py", title="My favourites", icon=":material/favorite:"),
    st.Page("views/recommendations.py", title="Recommendations", icon=":material/auto_awesome:"),
    st.Page("views/why_this_book.py", title="Why this book?", icon=":material/lightbulb:"),
    st.Page("views/bookshelf.py", title="My bookshelf", icon=":material/shelves:"),
]

# Painted shop sign for the sidebar; falls back to the plain title if the file is missing
SIGN_FILE = Path(__file__).parent / "assets" / "sign.svg"
if SIGN_FILE.exists():
    title_html = f'<div class="shop-sign">{SIGN_FILE.read_text(encoding="utf-8").replace(chr(10), " ")}</div>'
else:
    title_html = '<h2 style="margin-bottom:0">BookMatch</h2>'

with st.sidebar:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Parisienne&display=swap');
        section[data-testid="stSidebar"] p.ink-tagline,
        section[data-testid="stSidebar"] p.ink-tagline span {
            font-family: 'Parisienne', cursive !important;
            font-size: 1.45rem !important;
            line-height: 1.4 !important;
            color: #3B2A22 !important;
            text-align: center;
            text-shadow: 0 0 1px rgba(59,42,34,0.45);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    tagline_html = '<p class="ink-tagline">A quieter way to find your next read.</p>'
    st.markdown(title_html + tagline_html, unsafe_allow_html=True)
    st.divider()

st.navigation(pages).run()
st.markdown(
    """
    <div style="text-align:center; font-size:0.85rem; opacity:0.7;">
    © 2026 Rabi. My original images may not be reused without permission.<br>
    BookMatch is a non-commercial student project.
    Book covers belong to their respective owners.<br>
    Data: <a href="https://github.com/zygmuntz/goodbooks-10k">goodbooks-10k</a>
    by Zygmunt Zając,
    <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>,
    processed for this app.
    </div>
    """,
    unsafe_allow_html=True,
)