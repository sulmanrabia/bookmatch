"""Homepage: a page from a reading journal, with the reading moods as index cards."""
import base64
from pathlib import Path

import streamlit as st

from ui import MOODS, MOODS_BY_KEY, book_grid, flower_data_uri, mood_books, mood_card_html

# The watercolor is embedded as HTML so the CSS can frame it (no fullscreen button, no stretching)
HERO = Path(__file__).parent.parent / "assets" / "reading_watercolor_banner.jpg"
hero_img = base64.b64encode(HERO.read_bytes()).decode()

# ---- top of the page: the kicker, and the flower print reaching down beside the hero
flower = flower_data_uri()
flower_html = (f'<div class="journal-flower"><img src="{flower}" alt="Hand-printed flower illustration"></div>'
               if flower else "")
st.markdown(
    f'<div class="journal-top"><div class="hero-kicker">BookMatch · a reading companion</div>{flower_html}</div>',
    unsafe_allow_html=True,
)

# ---- hero: a notebook page on the left, the framed watercolor on the right
left, right = st.columns([1.2, 1], gap="large")

with left, st.container(key="hero_sheet"):
    st.markdown(
        '<div class="hero-title">Find the story that stays with you.</div>'
        '<p class="hero-copy">Some books entertain us. Others become part of us. '
        'Tell us what you love, and let BookMatch help you discover what to read next.</p>'
        '<svg class="hand-underline" width="120" height="12" viewBox="0 0 120 12" aria-hidden="true">'
        '<path d="M2 7 C 30 3, 60 10, 118 5" stroke="#762F3D" stroke-width="2.2" fill="none" '
        'stroke-linecap="round"/></svg>',
        unsafe_allow_html=True,
    )
    # The two buttons sit side by side when there is room and wrap onto two lines when there is not
    with st.container(key="hero_buttons"):
        if st.button("Explore the collection", type="primary"):
            st.switch_page("views/discover.py")
        if st.button("Find my recommendations"):
            st.switch_page("views/recommendations.py")
    st.markdown(
        '<div class="paper-note"><p>A little inspiration for your next chapter.</p>'
        '<div class="sign">— BookMatch</div></div>',
        unsafe_allow_html=True,
    )

with right:
    st.markdown(
        f'<figure class="hero-print"><img src="data:image/jpeg;base64,{hero_img}" '
        'alt="Watercolour of two children reading in a meadow" style="object-position:48% 60%">'
        '<figcaption>A bookshop feeling, wherever you are</figcaption></figure>',
        unsafe_allow_html=True,
    )

# ---- reading moods
st.markdown(
    '<svg class="hand-divider" viewBox="0 0 1000 14" preserveAspectRatio="none" aria-hidden="true">'
    '<path d="M0 8 C 160 3, 340 12, 520 6 S 860 4, 1000 9" stroke="#C9B595" stroke-width="1.4" fill="none"/></svg>'
    '<div class="mood-intro"><div>'
    '<div class="section-kicker">A small place to begin</div>'
    '<div class="section-heading">What are you in the mood for?</div>'
    '<p class="muted">Choose a feeling, and a few stories to match will appear below.</p></div>'
    '<div class="mood-hint">pick one — there are no wrong answers ↘</div></div>',
    unsafe_allow_html=True,
)

# Each card is drawn as HTML; an invisible button on top of it makes the whole card clickable.
# Clicking a card opens its books; clicking the chosen card again closes them.
cols = st.columns(len(MOODS), gap="medium")
for col, mood in zip(cols, MOODS):
    chosen = st.session_state.mood == mood["key"]
    with col, st.container(key=f"moodcard_{mood['key']}"):
        st.markdown(mood_card_html(mood, chosen), unsafe_allow_html=True)
        if st.button(mood["label"], key=f"moodbtn_{mood['key']}", use_container_width=True):
            st.session_state.mood = None if chosen else mood["key"]
            st.rerun()

# ---- the books for the chosen mood, on a sheet of paper
chosen = st.session_state.mood
if chosen:
    mood = MOODS_BY_KEY[chosen]
    with st.container(key="mood_shelf"):
        st.markdown(
            f'<div class="section-kicker">{mood["label"]}</div>'
            f'<p class="muted" style="margin-top:.3rem">{mood["blurb"]}</p>',
            unsafe_allow_html=True,
        )
        books = mood_books(chosen, n=8, exclude=set(st.session_state.favourites))
        if books:
            book_grid(books, key=f"moodbooks_{chosen}")
        else:
            st.markdown('<p class="muted">No books match this mood yet.</p>', unsafe_allow_html=True)

st.markdown(
    '<div class="closing-note"><span class="handwritten-note">For the books we haven’t met yet.</span>'
    '<span class="closing-flourish">✳</span></div>',
    unsafe_allow_html=True,
)
