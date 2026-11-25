import base64
from pathlib import Path

import streamlit as st

from ui import BOOKS, book_grid

# The watercolor is embedded as HTML so the CSS can frame it (no fullscreen button, no stretching)
HERO = Path(__file__).parent.parent / "assets" / "reading_watercolor_banner.jpg"
hero_img = base64.b64encode(HERO.read_bytes()).decode()

left, right = st.columns([1, 1.1], gap="large")

with left:
    st.markdown(
        '<section class="hero-panel textured">'
        '<div class="hero-kicker">BookMatch · a reading companion</div>'
        '<div class="hero-title">Find the story<br>that stays<br>with you.</div>'
        '<p class="hero-copy">Some books entertain us. Others become part of us. '
        'Tell us what you love, and let BookMatch help you discover what to read next.</p>'
        '<div class="hero-rule"></div>'
        '<div class="paper-note"><p>A little inspiration for your next chapter.</p>'
        '<div class="sign">— BookMatch</div></div>'
        '</section>',
        unsafe_allow_html=True,
    )
    st.write("")
    b1, b2 = st.columns([1, 1.25])
    if b1.button("Explore the collection", type="primary", use_container_width=True):
        st.switch_page("views/discover.py")
    if b2.button("Find my recommendations", use_container_width=True):
        st.switch_page("views/recommendations.py")

with right:
    st.markdown(
        f'<figure class="hero-print"><img src="data:image/jpeg;base64,{hero_img}" alt="Reading in a meadow">'
        '<figcaption>A bookshop feeling, wherever you are</figcaption></figure>',
        unsafe_allow_html=True,
    )

st.write("")
st.divider()
st.markdown(
    '<div class="section-kicker">A few good places to begin</div>'
    '<div class="section-heading">On our reading table</div>'
    '<p class="muted">A small selection from the collection, chosen to spark your curiosity.</p>',
    unsafe_allow_html=True,
)

top = sorted(BOOKS, key=lambda book: book["avg_rating"], reverse=True)[:4]
book_grid(top, key="home")

st.write("")
st.markdown(
    '<div class="closing-note"><span class="handwritten-note">For the books we haven’t met yet.</span>'
    '<span class="closing-flourish">✳</span></div>',
    unsafe_allow_html=True,
)