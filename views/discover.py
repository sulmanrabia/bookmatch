import streamlit as st

from ui import BOOKS, COUNT_ORDER, POP_ORDER, book_grid, empty_state, page_header

PAGE_SIZE = 24

page_header("Discover", "Browse the collection",
            "Search by title or author, or narrow it down by genre.")

genres = sorted({b["genre"] for b in BOOKS if b.get("genre")})
c1, c2, c3 = st.columns([2, 1.2, 1])
query = c1.text_input("Search", placeholder="Title or author…")
genre = c2.selectbox("Genre", ["All genres"] + genres)
sort = c3.selectbox("Sort by", ["Most loved", "Most read", "Rating", "Title", "Newest"],
                    help="Most loved: the share of readers who liked the book. "
                         "Most read: the number of readers who liked it.")

# Start from the first page again whenever the search or the filters change
filters = (query, genre, sort)
if st.session_state.get("discover_filters") != filters:
    st.session_state.discover_filters = filters
    st.session_state.discover_limit = PAGE_SIZE

books = BOOKS
if query:
    q = query.lower()
    books = [b for b in books if q in b["title"].lower() or q in b["author"].lower()]
if genre != "All genres":
    books = [b for b in books if b.get("genre") == genre]

order = {"Most loved": POP_ORDER, "Most read": COUNT_ORDER}.get(sort)
if order is not None:
    rank = {int(i): r for r, i in enumerate(order)}
    position = {b["book_id"]: i for i, b in enumerate(BOOKS)}
    books = sorted(books, key=lambda b: rank.get(position[b["book_id"]], 10**9))
elif sort in ("Most loved", "Most read", "Rating"):
    books = sorted(books, key=lambda b: -b["avg_rating"])
elif sort == "Title":
    books = sorted(books, key=lambda b: b["title"])
else:
    books = sorted(books, key=lambda b: -(b["year"] if isinstance(b["year"], int) else -10**6))

limit = st.session_state.discover_limit
st.markdown(f'<p class="muted">{len(books):,} books</p>', unsafe_allow_html=True)
if books:
    book_grid(books[:limit], key="discover")
    if len(books) > limit:
        st.write("")
        if st.button(f"Show more books ({len(books) - limit:,} left)", use_container_width=True):
            st.session_state.discover_limit += PAGE_SIZE
            st.rerun()
else:
    empty_state("No books match that search.")
