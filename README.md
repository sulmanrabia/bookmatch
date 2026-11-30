# BookMatch (a quieter way to find your next book)

A book recommender with listening links.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://abookmatch.streamlit.app/)

**Live app:** [abookmatch.streamlit.app](https://abookmatch.streamlit.app/)

BookMatch is my machine learning course project. It answers two questions:

1. Can we predict whether a reader will like a book?
2. Which way of recommending books works best?

The work is done in four Jupyter notebooks, and the results power a Streamlit app. A reader picks a few favourite books, or a reading mood, and gets personal suggestions with an explanation of why each book was chosen.

## Main results

| Question | Result |
|---|---|
| Can a like be predicted? | Yes: ROC-AUC 0.80 and macro F1 0.70 for both classifiers, against 0.5 and 0.41 for the baseline |
| Any leakage from Goodreads columns? | No: without them the ROC-AUC stays at 0.802 |
| Best recommender for known readers | Collaborative filtering, precision@10 0.22, about three times the most-liked list (0.075), Wilcoxon p ≈ 7.2 × 10⁻¹⁰¹ |
| Do Open Library subjects help? | Yes: the content model rises from 0.094 to 0.115 precision@10 (p ≈ 7.5 × 10⁻⁹) |
| New user with three picked books | Collaborative filtering 0.096 against 0.073 for the content model (p ≈ 1.9 × 10⁻¹⁵) |
| Hybrid (25% CF, 75% content) | 0.106 precision@10 against 0.096 for CF alone (p ≈ 8.1 × 10⁻⁵), with 43% catalogue coverage instead of 7.5% |

## How the project was built

### 1. Data
- **Goodbooks-10k** ([github.com/zygmuntz/goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k)): 10,000 popular books and about 6 million ratings (1–5 stars) from 53,424 Goodreads readers, plus the tags readers gave the books. Files: `books.csv`, `ratings.csv`, `tags.csv`, `book_tags.csv` in `data/raw/`.
- **Open Library Books API** ([openlibrary.org/dev/docs/api/books](https://openlibrary.org/dev/docs/api/books)): subjects and page counts for each book, looked up by ISBN. 90% of the books were found.

### 2. Preparation
- `src/data.py` cleans the raw CSV files and saves them as Parquet in `data/processed/`.
- `src/enrich.py` adds Open Library subjects and page counts, and caches the answers so a second run is fast.

### 3. Exploration (`01_exploration`)
- 69% of all ratings are 4 or 5 stars, so the data is imbalanced and accuracy alone would be misleading.
- Statistical tests: Mann-Whitney, Kruskal–Wallis, chi-square and Spearman.

### 4. Features (`02_features`)
- **Target:** a rating of 4 or 5 counts as *liked*.
- **Split:** 20% of each reader's ratings are hidden as a test set.
- **No leakage:** all 13 features are computed from training ratings only, with leave-one-out so no rating sees its own answer.

### 5. Models (`03_models`)
- **Classification:** logistic regression and a random forest predict likes. The strongest features are how much the reader has liked the same author and the same genre before.
- **Recommenders:** two popularity baselines (smoothed like rate, most liked), a content-based model (TF-IDF on Goodreads tags and Open Library subjects), collaborative filtering (truncated SVD with 50 factors), and the classifier used as a recommender.
- **Unsupervised learning:** K-means groups the books into 15 themes.

### 6. Evaluation (`04_evaluation`)
- McNemar, Wilcoxon signed-rank and bootstrap confidence intervals compare the models.
- **New users** are simulated with readers left out completely when collaborative filtering is fitted.
- **Hybrid:** the app mixes collaborative filtering and the content model. The weight was chosen on hidden *training* ratings and checked once on the test set.

### 7. The app
- **Home:** choose a reading mood (heartfelt, mystery, escape, thoughtful) and get matching books.
- **Discover:** search by title or author, filter by genre, and sort by most loved, most read, rating, title or year.
- **My favourites → Recommendations:** the hybrid recommender suggests books from your favourites, with at most one book per series.
- **Why this book?:** shared tags between a favourite and a recommendation, plus links to Goodreads, Open Library, Libby / OverDrive and Storytel.
- **My bookshelf:** a reading list (want to read, reading, finished).

### 8. Deployment
- The code is on GitHub and the app runs on Streamlit Community Cloud from the `main` branch.
- `data/` is in `.gitignore`, so only the processed files the app needs were added with `git add -f data/processed`. The raw CSV files stay local.
- Every push to `main` updates the live app automatically.

## How to run it yourself

Developed in VS Code on Windows with Python 3.

1. **Install:**
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1          (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. **Prepare the data** (only if `data/processed/` is empty; download Goodbooks-10k into `data/raw/` first):
   ```
   python src/data.py
   python src/enrich.py
   ```
3. **Run the notebooks in order:** `01_exploration`, `02_features`, `03_models`, `04_evaluation`. Notebook 02 saves the train/test split, 03 saves the models and 04 saves the hybrid weight in `models/`.
4. **Start the app:**
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501. If the data or models are missing, it shows a few placeholder books instead.

## Project structure

```
bookmatch/
├── app.py                     Streamlit entry point
├── ui.py                      Shared app code: data loading, hybrid recommender, moods, book cards
├── views/                     The app's pages (home, discover, favourites, recommendations, why_this_book, bookshelf)
├── src/
│   ├── data.py                Cleans the raw CSV files and saves them as Parquet
│   ├── enrich.py              Adds Open Library subjects and page counts
│   └── recommender.py         Feature code used in notebook 02
├── notebooks/                 01_exploration → 02_features → 03_models → 04_evaluation
├── assets/                    Stylesheet, illustrations and the BookMatch sign
├── data/
│   ├── raw/                   Goodbooks-10k CSV files (not on GitHub)
│   └── processed/             Cleaned data and train/test split
├── models/                    Saved models
└── requirements.txt
```

## Limitations

- Only books a reader chose to rate are known, so a book never read can't be told apart from one they would have disliked. This makes all precision values look lower than in practice.
- The evaluation is offline: it checks whether recommended books appear among books a reader went on to like, not whether a real user would be happy with the list.
- Collaborative filtering mostly recommends widely read books, which partly explains its accuracy.
- The ratings have no dates, so test books were hidden at random rather than being each reader's most recent books.
- The books come from one platform, are mostly in English, and go up to 2017.

## Author

Rabi (GitHub: [sulmanrabia](https://github.com/sulmanrabia)), machine learning course project, 2026.
