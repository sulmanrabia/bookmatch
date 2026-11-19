"""Clean the Goodbooks-10k CSV files and save them as Parquet."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Tags that describe the reader's shelf, not the book
JUNK = re.compile(
    r"to-read|currently|favou?rite|(?:^|-)own(?:ed)?(?:-|$)|^read|re-read|library|kindle|e-?book|"
    r"audio|audible|default|wish|have|buy|tbr|shelf|^my-|bookclub|book-club|^\d{4}|"
    r"abandon|dnf|did-not|stars|finished|^books?$|borrowed|gave-up|download|"
    r"finish|maybe|unread|reread|fave|must-read|on-hold|listened|review|netgalley|first-reads|"
    r"paperback|hardcover|^arc$|nook|calibre|book-group|for-school|rory-gilmore|"
    # shelf tags found in the exploration notebook that the rules above missed
    r"toread|done-reading|^done$|purchased|completed|^mine$|^favs?$|"
    # vague labels that say nothing about the book
    r"^misc$|^general$|^other$"
)

# Different spellings of the same theme -> one tag
SYNONYMS = {
    "dystopia": "dystopian",
    "sci-fi": "science-fiction", "scifi": "science-fiction",
    "scifi-fantasy": "sci-fi-fantasy", "fantasy-sci-fi": "sci-fi-fantasy",
    "fantasy-scifi": "sci-fi-fantasy", "sf-fantasy": "sci-fi-fantasy", "science-fiction-fantasy": "sci-fi-fantasy",
    "nonfiction": "non-fiction", "non-fic": "non-fiction",
    "ya": "young-adult", "ya-fiction": "young-adult", "young-adult-fiction": "young-adult",
    "ya-lit": "young-adult", "ya-books": "young-adult", "teen-fiction": "young-adult",
    "classic": "classics",
    "novel": "novels",
    "mysteries": "mystery",
    "thrillers": "thriller",
    "children": "childrens", "children-s": "childrens", "kids": "childrens", "kids-books": "childrens",
    "children-s-books": "childrens", "childrens-books": "childrens", "children-books": "childrens",
    "children-s-literature": "childrens", "children-s-lit": "childrens", "childrens-lit": "childrens",
    "kid-books": "childrens",
    "graphic-novel": "graphic-novels", "comic": "comics", "comic-books": "comics",
    "chicklit": "chick-lit", "chic-lit": "chick-lit",
    "humour": "humor", "funny": "humor",
    "memoirs": "memoir", "biographies": "biography",
    "vampire": "vampires", "vamps": "vampires",
    "wwii": "world-war-ii", "ww2": "world-war-ii",
    "lgbtq": "lgbt",
    "fairy-tale": "fairy-tales",
    "mangas": "manga",
    "bad-boy": "bad-boys", "book-boyfriend": "book-boyfriends",
}


# Genre tags used to give each book one main genre
GENRES = ["fantasy", "romance", "mystery", "thriller", "science-fiction", "horror",
          "historical-fiction", "young-adult", "classics", "non-fiction", "biography",
          "poetry", "childrens", "graphic-novels", "contemporary"]


def clean_books():
    books = pd.read_csv(RAW / "books.csv")
    books["original_title"] = books["original_title"].fillna(books["title"])
    books["original_publication_year"] = books["original_publication_year"].astype("Int64")
    books["main_author"] = books["authors"].str.split(",").str[0].str.strip()
    cols = ["book_id", "goodreads_book_id", "title", "original_title", "authors",
            "main_author", "original_publication_year", "language_code",
            "average_rating", "ratings_count", "image_url"]
    return books[cols]


def author_tags(authors):
    """Tag spellings of the author names, e.g. 'suzanne-collins', 'collins-suzanne', 'collins'."""
    names = set()
    for author in authors.split(","):
        words = author.strip().lower().replace(".", "").split()
        if not words:
            continue
        names.add("-".join(words))                      # suzanne-collins
        names.add("-".join(words[-1:] + words[:-1]))    # collins-suzanne
        if len(words) > 1:
            names.add(words[-1])                         # collins
    return names


def clean_tags(books, top_n=20, min_books=10):
    tags = pd.read_csv(RAW / "tags.csv")
    book_tags = pd.read_csv(RAW / "book_tags.csv")
    bt = book_tags.merge(tags, on="tag_id")
    # book_tags uses goodreads_book_id, so map it to our book_id
    bt = bt.merge(books[["book_id", "goodreads_book_id"]], on="goodreads_book_id")
    # merge different spellings; if a book has both, keep the higher count
    bt["tag_name"] = bt["tag_name"].replace(SYNONYMS)
    bt = bt.sort_values("count", ascending=False).drop_duplicates(["book_id", "tag_name"])
    bt = bt[~bt["tag_name"].str.contains(JUNK)]
    bt = bt[bt["tag_name"].str.len() > 2]
    # remove tags that are just the book's author name (the author is added separately later)
    authors = {row.book_id: author_tags(row.authors) for row in books.itertuples()}
    is_author = [tag in authors[b] for b, tag in zip(bt["book_id"], bt["tag_name"])]
    bt = bt[~pd.Series(is_author, index=bt.index)]
    # keep tags used on at least `min_books` books
    usage = bt.groupby("tag_name")["book_id"].nunique()
    bt = bt[bt["tag_name"].isin(usage[usage >= min_books].index)]
    # keep each book's top_n tags by count
    bt = bt.sort_values(["book_id", "count"], ascending=[True, False])
    bt = bt.groupby("book_id").head(top_n)
    return bt[["book_id", "tag_name", "count"]]


def add_genre_and_text(books, tags):
    """genre = the book's most-used genre tag; tag_text = all its tags as one text."""
    g = (tags[tags["tag_name"].isin(GENRES)]
         .sort_values("count", ascending=False)
         .drop_duplicates("book_id")
         .set_index("book_id")["tag_name"])
    books["genre"] = books["book_id"].map(g).fillna("other")
    text = tags.groupby("book_id")["tag_name"].apply(" ".join)
    books["tag_text"] = books["book_id"].map(text).fillna("")
    return books


def clean_ratings():
    ratings = pd.read_csv(RAW / "ratings.csv")
    return ratings.drop_duplicates(["user_id", "book_id"])


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    books = clean_books()
    tags = clean_tags(books)
    books = add_genre_and_text(books, tags)
    ratings = clean_ratings()
    books.to_parquet(PROCESSED / "books.parquet", index=False)
    tags.to_parquet(PROCESSED / "book_tags.parquet", index=False)
    ratings.to_parquet(PROCESSED / "ratings.parquet", index=False)
    print(f"books: {len(books):,}  tag rows: {len(tags):,}  ratings: {len(ratings):,}")


if __name__ == "__main__":
    main()