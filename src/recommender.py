"""Shared BookMatch code: used by the notebooks and by app.py."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

M_PRIOR = 155          # Bayesian weight m from 01_exploration (25th percentile of ratings per book)


# ---------------------------------------------------------------- Step 2: features
def feature_stats(train, books):
    """Sums per user, per book and per user + genre/cluster, from train only. Computed once."""
    groups = [c for c in ("genre", "cluster") if c in books]
    tb = train.merge(books[["book_id", *groups]], on="book_id")
    stats = {
        "C": train["rating"].mean(),
        "P": train["liked"].mean(),
        "user": train.groupby("user_id").agg(u_sum=("rating", "sum"), u_like=("liked", "sum"),
                                             u_n=("rating", "size")),
        "book": train.groupby("book_id").agg(b_sum=("rating", "sum"), b_like=("liked", "sum"),
                                             b_n=("rating", "size")),
    }
    for col in groups:
        stats[col] = tb.groupby(["user_id", col]).size().rename(f"{col}_n")
    return stats


def build_features(pairs, stats, books, loo=False):
    """Features for (user_id, book_id) pairs.

    loo=True: `pairs` are rows of train itself, so each row's own rating is removed from
    the statistics (leave-one-out). Otherwise the model would see the answer in its features.
    """
    groups = [c for c in ("genre", "cluster") if c in stats]
    X = (pairs[["user_id", "book_id"]].reset_index(drop=True)
         .merge(books[["book_id", "original_publication_year", *groups]], on="book_id", how="left")
         .join(stats["user"], on="user_id").join(stats["book"], on="book_id"))
    for col in groups:
        X = X.join(stats[col], on=["user_id", col])
    count_cols = ["b_sum", "b_like", "b_n"] + [f"{c}_n" for c in groups]
    X[count_cols] = X[count_cols].fillna(0)

    if loo:
        r, l = pairs["rating"].to_numpy(), pairs["liked"].to_numpy()
        X["u_sum"] -= r; X["u_like"] -= l; X["u_n"] -= 1
        X["b_sum"] -= r; X["b_like"] -= l; X["b_n"] -= 1
        for col in groups:
            X[f"{col}_n"] -= 1

    C, P = stats["C"], stats["P"]
    year = X["original_publication_year"].astype(float)
    out = pd.DataFrame({
        "user_mean": X["u_sum"] / X["u_n"],
        "user_like_rate": X["u_like"] / X["u_n"],
        "user_n_log": np.log1p(X["u_n"]),
        "book_bayes": (X["b_sum"] + M_PRIOR * C) / (X["b_n"] + M_PRIOR),
        "book_like_rate": (X["b_like"] + M_PRIOR * P) / (X["b_n"] + M_PRIOR),
        "book_n_log": np.log1p(X["b_n"]),
    })
    for col in groups:
        out[f"{col}_affinity"] = X[f"{col}_n"] / X["u_n"]
    out["year"] = year.fillna(1990).clip(lower=1800)
    return out


# ---------------------------------------------------------------- Step 3A: recommender
def _z(x):
    """Standardise scores so collaborative and content scores can be added."""
    return (x - x.mean()) / (x.std() + 1e-9)


class Recommender:
    """Unsupervised candidate generation: SVD collaborative filtering + TF-IDF content."""

    def __init__(self, train, books, parts):
        self.train = train.sort_values("user_id").reset_index(drop=True)
        self._users = self.train["user_id"].to_numpy()
        self.book_ids = parts["book_ids"]
        self.b_idx = pd.Series(np.arange(len(self.book_ids)), index=self.book_ids)
        self.u_idx = pd.Series(np.arange(len(parts["user_ids"])), index=parts["user_ids"])
        self.uf, self.bf, self.T = parts["user_factors"], parts["book_factors"], parts["tfidf"]
        self.w_cf = parts.get("w_cf", 0.3)
        self.books = books.drop(columns="cluster", errors="ignore").merge(
            pd.DataFrame({"book_id": self.book_ids, "cluster": parts["clusters"]}), on="book_id")
        self.cluster_names = parts["cluster_names"]
        self.parts = parts
        b = self.train.groupby("book_id")["rating"].agg(["sum", "size"])
        C = self.train["rating"].mean()
        self.bayes = ((b["sum"] + M_PRIOR * C) / (b["size"] + M_PRIOR)).reindex(self.book_ids, fill_value=C)
        self.counts = b["size"].reindex(self.book_ids, fill_value=0).astype(float)

    # -- saving and loading
    def save(self, path):
        joblib.dump(self.parts, path)

    @classmethod
    def load(cls, path, train, books):
        return cls(train, books, joblib.load(path))

    # -- the user's history
    def rated(self, user_id):
        lo, hi = np.searchsorted(self._users, [user_id, user_id + 1])
        return self.train.iloc[lo:hi]

    # -- scores for every book
    def cf_scores(self, user_id):
        """Collaborative filtering: predicted rating above or below the user's own average."""
        return self.uf[self.u_idx[user_id]] @ self.bf.T

    def content_scores(self, book_ids):
        """Cosine similarity between every book and the average TF-IDF profile of `book_ids`."""
        profile = np.asarray(self.T[self.b_idx[list(book_ids)].to_numpy()].mean(axis=0))
        return cosine_similarity(profile, self.T).ravel()

    def user_content_scores(self, user_id):
        hist = self.rated(user_id)
        liked = hist.loc[hist["rating"] >= 4, "book_id"]
        return self.content_scores(liked if len(liked) else hist["book_id"])

    # -- recommendation lists (unrated books only)
    def _top(self, score, user_id, n, allowed=None):
        s = pd.Series(score, index=self.book_ids)
        if allowed is not None:                      # app filters: keep only these book_ids
            s = s[s.index.isin(allowed)]
        return s.drop(self.rated(user_id)["book_id"], errors="ignore").nlargest(n)

    def popular(self, user_id, n=10):
        """Baseline: highest Bayesian average the user has not rated."""
        return self._top(self.bayes.to_numpy(), user_id, n)

    def most_rated(self, user_id, n=10):
        """Baseline: the most-rated books the user has not rated."""
        return self._top(self.counts.to_numpy(), user_id, n)

    def cf_only(self, user_id, n=10):
        return self._top(self.cf_scores(user_id), user_id, n)

    def content_only(self, user_id, n=10):
        return self._top(self.user_content_scores(user_id), user_id, n)

    def candidates(self, user_id, n=50, allowed=None):
        """Hybrid: weighted sum of standardised CF and content scores."""
        score = self.w_cf * _z(self.cf_scores(user_id)) + (1 - self.w_cf) * _z(self.user_content_scores(user_id))
        return self._top(score, user_id, n, allowed)

    def similar_books(self, book_ids, n=10, allowed=None):
        """Content-based: works for any list of books, so also for brand-new users."""
        book_ids = [book_ids] if np.isscalar(book_ids) else list(book_ids)
        s = pd.Series(self.content_scores(book_ids), index=self.book_ids).drop(book_ids)
        if allowed is not None:
            s = s[s.index.isin(allowed)]
        return s.nlargest(n)

    # -- Step 3B: re-rank the candidates with a classifier
    def recommend(self, user_id, clf, stats, n=10, n_candidates=50, alpha=0.5, allowed=None):
        """Top n books: alpha * hybrid score + (1 - alpha) * the classifier's P(like).

        allowed: optional set of book_ids (the app's filters). The filter is applied before the
        top candidates are chosen, so a narrow filter still gives n suggestions when it can.
        """
        cand = self.candidates(user_id, n_candidates, allowed)
        if cand.empty:
            return pd.DataFrame(columns=["p_like", "score"])
        pairs = pd.DataFrame({"user_id": user_id, "book_id": cand.index})
        X = build_features(pairs, stats, self.books)[list(clf.feature_names_in_)]
        pairs["p_like"] = clf.predict_proba(X)[:, 1]
        pairs["score"] = alpha * _z(cand.to_numpy()) + (1 - alpha) * _z(pairs["p_like"].to_numpy())
        return (pairs.sort_values("score", ascending=False).head(n)
                     .set_index("book_id")[["p_like", "score"]])
