import streamlit as st

from ui import BOOKS, BOOKS_BY_ID, USING_REAL_DATA, book_card, get_recommendations, page_header

page_header("Recommendations", "Picked for you",
            "Chosen from what readers with a similar taste loved, and from the themes of the books you love.")

seeds = st.session_state.favourites
if not seeds:
    st.info("You have no favourites yet, so pick one book to start from.")
    titles = {b["title"]: b["book_id"] for b in BOOKS}
    seeds = [titles[st.selectbox("Start from", sorted(titles))]]

st.markdown(
    '<p class="muted">Based on: ' + ", ".join(BOOKS_BY_ID[s]["title"] for s in seeds) + "</p>",
    unsafe_allow_html=True,
)
if not USING_REAL_DATA:
    st.caption("Running on placeholder books: the saved data and models were not found.")

recs = get_recommendations(seeds, n=8)
per_row = 4
for start in range(0, len(recs), per_row):
    cols = st.columns(per_row, gap="medium")
    for i, (book, score, seed) in enumerate(recs[start:start + per_row]):
        with cols[i]:
            book_card(book, key=f"rec_{start + i}", score=score)
            if seed is not None:
                st.markdown(f'<p class="muted">Because you liked <i>{seed["title"]}</i></p>',
                            unsafe_allow_html=True)
                if st.button("Why this book?", key=f"why_{book['book_id']}", use_container_width=True):
                    st.session_state.why_book = (seed["book_id"], book["book_id"])
                    st.switch_page("views/why_this_book.py")
