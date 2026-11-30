# BookMatch (a quieter way to find your next book)
A book recommender with listening links


**Live app:** [abookmatch.streamlit.app](https://abookmatch.streamlit.app/)

BookMatch is a book recommender built for the machine learning purpose. It answers two questions: can it be predicted whether a reader will like a book, and which way of recommending books works best? The work is done in four Jupyter notebooks, and the results are used in a Streamlit app where a reader picks a few favourite books, or a reading mood, and gets personal suggestions with an explanation of why each book was chosen.

## Contents

```
bookmatch/
├── app.py                     Streamlit entry point (streamlit run app.py)
├── ui.py                      Shared app code: data loading, hybrid recommender, reading moods, book cards
├── views/                     The app's pages
│   ├── home.py                Homepage with the reading moods
│   ├── discover.py            Browse and search the collection
│   ├── favourites.py          Books the reader loves (the starting point for recommendations)
│   ├── recommendations.py     Personal recommendations
│   ├── why_this_book.py       Why a book was suggested, and where to read or listen to it
│   └── bookshelf.py           Reading list: want to read, reading, finished
├── src/
│   ├── data.py                Cleans the raw CSV files and saves them as Parquet
│   ├── enrich.py              Adds subjects and page counts from the Open Library Books API
│   └── recommender.py         Feature code used in notebook 02
├── notebooks/
│   ├── 01_exploration.ipynb   Exploratory data analysis and statistical tests
│   ├── 02_features.ipynb      Target, train/test split, features, Open Library data
│   ├── 03_models.ipynb        Classifiers, recommenders, K-means, model comparison
│   └── 04_evaluation.ipynb    Confidence intervals, reader groups, new users, hybrid, conclusion
├── assets/                    Stylesheet, illustrations and the BookMatch sign
├── data/
│   ├── raw/                   Goodbooks-10k CSV files (see Data)
│   └── processed/             Cleaned data and train/test split (created by src/ and notebook 02)
├── models/                    Saved models (created by notebooks 03 and 04)
└── requirements.txt
```

## Data

- **Goodbooks-10k** ([github.com/zygmuntz/goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k)): 10,000 popular books and about 6 million ratings (1–5 stars) from 53,424 Goodreads readers, together with the tags readers gave the books. The files `books.csv`, `ratings.csv`, `tags.csv` and `book_tags.csv` are placed in `data/raw/`.
- **Open Library Books API** ([openlibrary.org/dev/docs/api/books](https://openlibrary.org/dev/docs/api/books)): subjects and page counts for each book, looked up by ISBN. 90% of the books were found.

## How to run

The project was developed in VS Code on Windows with Python 3.

1. Create a virtual environment and install the packages:

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1          (Windows PowerShell; on macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

2. Prepare the data (only needed if `data/processed/` is empty):

   ```
   python src/data.py
   python src/enrich.py
   ```

   `enrich.py` calls the Open Library API and caches the answers, so a second run is fast.

3. Run the notebooks in order: `01_exploration`, `02_features`, `03_models`, `04_evaluation`. Notebook 02 saves the train/test split, notebook 03 saves the models and notebook 04 saves the hybrid weight in `models/`.

4. Start the app:

   ```
   streamlit run app.py
   ```

   The app opens at http://localhost:8501. If the saved data or models are missing, it opens with a few placeholder books instead.

## Method

- **Target:** a rating of 4 or 5 counts as *liked*. 69% of all ratings are likes, so accuracy alone is not used.
- **Split:** 20% of each reader's ratings are hidden as a test set. All features are computed from the training ratings only, and leave-one-out is used so that no rating sees its own answer.
- **Classification:** logistic regression and a random forest predict whether a reader likes a book, from 13 features. The most important are how much the reader has liked the same author and the same genre before.
- **Recommenders:** two popularity baselines (smoothed like rate and most liked), a content-based model (TF-IDF on Goodreads tags and Open Library subjects), collaborative filtering (truncated SVD with 50 factors), and the classifier used as a recommender.
- **New users:** a new app user only picks a few books. This is simulated with readers who are left out completely when collaborative filtering is fitted.
- **Hybrid:** the app mixes collaborative filtering and the content model. The weight was chosen on hidden *training* ratings and checked once on the test set.
- **Unsupervised learning:** K-means groups the books into 15 themes.
- **Statistical tests:** Mann-Whitney, Kruskal–Wallis, chi-square and Spearman in the exploration; McNemar, Wilcoxon signed-rank and bootstrap confidence intervals for the models.

## Main results

| Question | Result |
|---|---|
| Can a like be predicted? | ROC-AUC 0.80 and macro F1 0.70 for both classifiers, against 0.5 and 0.41 for the baseline |
| Any leakage from Goodreads columns? | No: without them the ROC-AUC stays at 0.802 |
| Best recommender for known readers | Collaborative filtering, precision@10 0.22, about three times the most-liked list (0.075), Wilcoxon p ≈ 7.2 × 10⁻¹⁰¹ |
| Do Open Library subjects help? | Yes: the content model rises from 0.094 to 0.115 precision@10 (p ≈ 7.5 × 10⁻⁹) |
| New user with three picked books | Collaborative filtering 0.096 against 0.073 for the content model (p ≈ 1.9 × 10⁻¹⁵) |
| Hybrid (25% CF, 75% content) | 0.106 precision@10 on the test set against 0.096 for CF alone (p ≈ 8.1 × 10⁻⁵), with 43% catalogue coverage instead of 7.5% |

## The app

- **Home:** a reading-journal homepage where a reader can choose a mood (heartfelt, mystery, escape, thoughtful) and get matching books.
- **Discover:** search by title or author, filter by genre, and sort by most loved, most read, rating, title or year.
- **My favourites → Recommendations:** books the reader loves are used as the starting point; the hybrid recommender chooses the books, with at most one book per series.
- **Why this book?:** shows the shared tags between a favourite and a recommended book, and links to Goodreads, Open Library, the reader's library (Libby / OverDrive) and Storytel.
- **My bookshelf:** a simple reading list.

## Limitations

- Only books a reader chose to rate are known, so a book never read cannot be told apart from one that would have been disliked. This makes all precision values look lower than in practice.
- The evaluation is offline: it checks whether recommended books appear among the books a reader went on to like, not whether a real user would be happy with the list.
- Collaborative filtering mostly recommends widely read books, which partly explains its accuracy.
- The ratings have no dates, so the test books were hidden at random rather than being the books each reader read last.
- The books come from one platform and are mostly in English, up to 2017.

## Author

Rabi (GitHub: sulmanrabia) – machine learning course project, 2026.
