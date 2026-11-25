import streamlit as st

from ui import BOOKS_BY_ID, cover_html, empty_state, page_header

STATUSES = ["Want to read", "Reading", "Finished"]

page_header("My bookshelf", "Your reading list",
            "Books saved with + Shelf end up here. Move them along as you read.")

shelf = st.session_state.bookshelf
if not shelf:
    empty_state("Your shelf is empty. Press + Shelf on any book to save it.")
else:
    tabs = st.tabs([f"{s} ({sum(v == s for v in shelf.values())})" for s in STATUSES])
    for tab, status in zip(tabs, STATUSES):
        with tab:
            ids = [i for i, s in shelf.items() if s == status]
            if not ids:
                empty_state("Nothing here yet.")
            for bid in ids:
                book = BOOKS_BY_ID[bid]
                c1, c2, c3 = st.columns([0.6, 3, 1.4], vertical_alignment="center")
                c1.markdown(cover_html(book), unsafe_allow_html=True)
                c2.markdown(f'<div class="card-title" style="margin:0">{book["title"]}</div>'
                            f'<div class="card-meta">{book["author"]} · {book["year"]}</div>',
                            unsafe_allow_html=True)
                new = c3.selectbox("Status", STATUSES, index=STATUSES.index(status),
                                   key=f"status_{bid}", label_visibility="collapsed")
                if c3.button("Remove", key=f"rm_{bid}", use_container_width=True):
                    del shelf[bid]
                    st.rerun()
                if new != status:
                    shelf[bid] = new
                    st.rerun()
                st.divider()
