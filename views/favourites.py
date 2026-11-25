import streamlit as st

from ui import BOOKS_BY_ID, book_grid, empty_state, page_header

page_header("My favourites", "Books you love",
            "These books are used as the starting point for your recommendations.")

favs = [BOOKS_BY_ID[i] for i in st.session_state.favourites]

if not favs:
    empty_state("No favourites yet. Press ♡ Love on a book in Discover to add it here.")
    st.write("")
    if st.button("Go to Discover", type="primary"):
        st.switch_page("views/discover.py")
else:
    book_grid(favs, key="favs")
    st.write("")
    if st.button("See recommendations →", type="primary"):
        st.switch_page("views/recommendations.py")
