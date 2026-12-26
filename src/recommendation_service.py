from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from src.user_cf import UserBasedCF
from src.ranking import top_k_indices
from src.hybrid import weighted_rrf, select_weight


MODEL_NAMES = {
    "cosine_cf": "Cosine Collaborative Filtering",
    "implicit_als": "Implicit ALS",
    "adaptive_hybrid": "Adaptive Hybrid",
    "weighted_hybrid": "Weighted Hybrid",
    "adaptive_weighted_balanced": "Adaptive Weighted Balanced",
    "adaptive_weighted_optimized": "Adaptive Weighted Optimized"
}

DEFAULT_MODEL = "adaptive_weighted_balanced"


class RecommendationService:

    def __init__(
        self,
        matrix,
        users,
        books,
        user_factors,
        item_factors,
        threads=4
    ):

        self.matrix = csr_matrix(
            matrix, dtype=np.float32
        )

        self.users = np.asarray(users)
        self.books = np.asarray(books)

        self.P = np.asarray(user_factors)
        self.Q = np.asarray(item_factors)

        self.threads = int(threads)

        if self.threads < 1:
            raise ValueError("Invalid thread count.")

        if self.matrix.shape != (
            len(self.users),
            len(self.books)
        ):
            raise ValueError("Matrix dimension mismatch.")

        if len(np.unique(self.users)) != len(self.users):
            raise ValueError("Duplicate user identifiers.")

        if len(np.unique(self.books)) != len(self.books):
            raise ValueError("Duplicate book identifiers.")

        if self.P.ndim != 2 or self.Q.ndim != 2:
            raise ValueError("Factors must be matrices.")

        if self.P.shape[0] != len(self.users):
            raise ValueError("User factor mismatch.")

        if self.Q.shape[0] != len(self.books):
            raise ValueError("Item factor mismatch.")

        if self.P.shape[1] != self.Q.shape[1]:
            raise ValueError("Latent dimension mismatch.")

        if not np.isfinite(self.P).all():
            raise ValueError("Invalid user factors.")

        if not np.isfinite(self.Q).all():
            raise ValueError("Invalid item factors.")

        self.user_index = {
            int(user): index
            for index, user in enumerate(self.users)
        }

        self.book_index = {
            int(book): index
            for index, book in enumerate(self.books)
        }

        self.counts = np.diff(
            self.matrix.indptr
        )

        self.cf = UserBasedCF(
            self.matrix,
            neighbors=30
        )

        popularity = np.asarray(
            self.matrix.getnnz(axis=0)
        ).ravel()

        self.popularity = np.lexsort(
            (
                np.arange(len(self.books)),
                -popularity
            )
        )

    @classmethod
    def from_reports(
        cls,
        reports_dir="reports",
        threads=4
    ):

        root = Path(reports_dir)

        train_file = root / "train.csv"

        factor_file = root / (
            "implicit_als_test_f64_i10"
            "_r0.1_a1.0_factors.npz"
        )

        if not train_file.exists():
            raise FileNotFoundError(train_file)

        if not factor_file.exists():
            raise FileNotFoundError(factor_file)

        train = pd.read_csv(
            train_file,
            usecols=[
                "user_id",
                "book_id",
                "rating"
            ]
        )

        users = np.sort(
            train.user_id.unique()
        )

        books = np.sort(
            train.book_id.unique()
        )

        row = np.searchsorted(
            users, train.user_id
        )

        col = np.searchsorted(
            books, train.book_id
        )

        matrix = csr_matrix(
            (
                train.rating.to_numpy(
                    dtype=np.float32
                ),
                (row, col)
            ),
            shape=(
                len(users),
                len(books)
            )
        )

        with np.load(
            factor_file,
            allow_pickle=False
        ) as factors:

            P = factors["P"]
            Q = factors["Q"]

            if not np.array_equal(
                users, factors["users"]
            ):
                raise ValueError(
                    "User factor alignment failed."
                )

            if not np.array_equal(
                books, factors["books"]
            ):
                raise ValueError(
                    "Book factor alignment failed."
                )

        return cls(
            matrix,
            users,
            books,
            P,
            Q,
            threads=threads
        )

    def available_models(self):

        return MODEL_NAMES.copy()

    def interaction_count(self, user_id):

        index = self.user_index.get(
            int(user_id)
        )

        if index is None:
            return 0

        return int(self.counts[index])

    def get_cf_weight(
        self,
        model,
        interaction_count
    ):

        if model not in MODEL_NAMES:
            raise ValueError("Unknown model.")

        if interaction_count < 0:
            raise ValueError("Invalid interaction count.")

        if interaction_count == 0:
            return None

        if model == "cosine_cf":
            return 1.0

        if model == "implicit_als":
            return 0.0

        if model == "adaptive_hybrid":
            return (
                1.0
                if interaction_count <= 50
                else 0.0
            )

        if model == "weighted_hybrid":
            return 0.75

        if model == "adaptive_weighted_balanced":
            return select_weight(
                interaction_count,
                50,
                1.0,
                0.5
            )

        if model == "adaptive_weighted_optimized":
            return select_weight(
                interaction_count,
                75,
                0.75,
                0.5
            )

    def user_profile(self, user_id):

        user_id = int(user_id)

        index = self.user_index.get(user_id)

        if index is None:

            return {
                "user_id": user_id,
                "known_user": False,
                "interaction_count": 0,
                "average_rating": None,
                "positive_ratings": 0,
                "group": "cold-start"
            }

        row = self.matrix[index]

        count = int(row.nnz)

        if count == 0:
            group = "cold-start"
        elif count <= 20:
            group = "1-20"
        elif count <= 50:
            group = "21-50"
        else:
            group = "51+"

        return {
            "user_id": user_id,
            "known_user": True,
            "interaction_count": count,
            "average_rating": (
                float(row.data.mean())
                if count else None
            ),
            "positive_ratings": int(
                (row.data >= 4).sum()
            ),
            "group": group
        }

    def user_history(self, user_id):

        index = self.user_index.get(
            int(user_id)
        )

        if index is None:

            return pd.DataFrame(
                columns=[
                    "book_id",
                    "rating"
                ]
            )

        row = self.matrix[index]

        history = pd.DataFrame({
            "book_id":
                self.books[row.indices],
            "rating":
                row.data
        })

        return history.sort_values(
            ["rating", "book_id"],
            ascending=[False, True]
        ).reset_index(drop=True)

    def recommend(
        self,
        user_id,
        model=DEFAULT_MODEL,
        k=10
    ):

        if model not in MODEL_NAMES:
            raise ValueError("Unknown model.")

        if k < 0:
            raise ValueError("Invalid recommendation count.")

        user_id = int(user_id)
        k = int(k)

        start = perf_counter()

        index = self.user_index.get(
            user_id
        )

        count = self.interaction_count(
            user_id
        )

        weight = self.get_cf_weight(
            model,
            count
        )

        candidates = max(100, k)

        if k == 0:

            items = []

            effective_model = (
                "popularity"
                if weight is None
                else model
            )

        elif weight is None:

            items = (
                self.popularity[:k]
                .tolist()
            )

            effective_model = "popularity"

        else:

            effective_model = model

            with threadpool_limits(
                limits=self.threads
            ):

                cf_items = []
                als_items = []

                if weight > 0:

                    cf_items = (
                        self.cf.recommend_batch(
                            [index],
                            candidates
                        )[0]
                    )

                if weight < 1:

                    scores = (
                        self.P[index:index+1]
                        @ self.Q.T
                    )[0]

                    als_items = top_k_indices(
                        scores,
                        self.matrix[index].indices,
                        candidates
                    ).tolist()

                if weight == 1:

                    items = cf_items[:k]

                elif weight == 0:

                    items = als_items[:k]

                else:

                    items = weighted_rrf(
                        cf_items,
                        als_items,
                        weight=weight,
                        rank_constant=60,
                        k=k
                    )

        book_ids = [
            int(self.books[item])
            for item in items
        ]

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        return {
            "user_id": user_id,
            "requested_model": model,
            "effective_model": effective_model,
            "interaction_count": count,
            "cf_weight": weight,
            "als_weight": (
                None
                if weight is None
                else 1.0 - weight
            ),
            "latency_ms": elapsed_ms,
            "book_ids": book_ids
        }

    def compare_models(
        self,
        user_id,
        k=10
    ):

        return [
            self.recommend(
                user_id,
                model=model,
                k=k
            )
            for model in MODEL_NAMES
        ]
