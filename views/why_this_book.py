import streamlit as st

from ui import BOOKS, BOOKS_BY_ID, cover_html, find_book_html, page_header, similarity

page_header("Why this book?", "How the match was made",
            "Recommendations come from two places: readers with a similar taste, and the themes the books share.")

titles = {b["title"]: b["book_id"] for b in BOOKS}
names = sorted(titles)
seed_id, rec_id = st.session_state.why_book or (BOOKS[0]["book_id"], BOOKS[1]["book_id"])
seed_title, rec_title = BOOKS_BY_ID[seed_id]["title"], BOOKS_BY_ID[rec_id]["title"]

c1, c2 = st.columns(2)
seed = BOOKS_BY_ID[titles[c1.selectbox("You liked", names, index=names.index(seed_title))]]
rec = BOOKS_BY_ID[titles[c2.selectbox("Recommended", names, index=names.index(rec_title))]]

score = similarity(seed, rec)
shared = set(seed["subjects"]) & set(rec["subjects"])

st.write("")
left, mid, right = st.columns([1, 1.6, 1], gap="large")
left.markdown(cover_html(seed), unsafe_allow_html=True)
right.markdown(cover_html(rec), unsafe_allow_html=True)


def chips(subjects):
    if not subjects:
        return '<span class="muted">No tags known</span>'
    return "".join(f'<span class="chip {"shared" if s in shared else ""}">{s}</span>' for s in subjects)


if shared:
    reason = f"Both books are described as {', '.join(sorted(shared)[:3])}."
else:
    reason = "The two books share few tags, so this match comes mainly from readers who loved both."

with mid:
    st.markdown(
        f'<div class="fade-in">'
        f'<div class="eyebrow">Theme similarity</div>'
        f'<h2 style="margin:0">{score:.0%}</h2>'
        f'<div class="bar"><div style="width:{min(score, 1):.0%}"></div></div><br>'
        f'<div class="eyebrow">{seed["title"]}</div>{chips(seed["subjects"])}<br><br>'
        f'<div class="eyebrow">{rec["title"]}</div>{chips(rec["subjects"])}<br><br>'
        f'<p class="muted">{reason} Dark chips are tags both books share.</p>'
        f"</div>",
        unsafe_allow_html=True,
    )

# Where the recommended book can be read or listened to
st.write("")
st.markdown(find_book_html(rec), unsafe_allow_html=True)
