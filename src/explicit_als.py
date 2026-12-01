import numpy as np
from scipy.linalg import solve


def update_factors(matrix, fixed, reg):

    if reg <= 0 or not np.isfinite(reg):
        raise ValueError("Regularization must be positive.")

    factors = fixed.shape[1]
    identity = np.eye(factors, dtype=np.float32)

    result = np.zeros(
        (matrix.shape[0], factors),
        dtype=np.float32
    )

    for i in range(matrix.shape[0]):

        a, b = matrix.indptr[i:i+2]

        ids = matrix.indices[a:b]
        values = matrix.data[a:b]

        if len(ids) == 0:
            continue

        V = fixed[ids]

        A = V.T @ V + reg * identity
        rhs = V.T @ values

        result[i] = solve(
            A,
            rhs,
            assume_a="pos",
            check_finite=False
        )

    return result


def calculate_objective(P, Q, row, col, ratings, reg):

    squared_error = 0.0

    for offset in range(0, len(row), 50000):

        stop = offset + 50000

        predicted = np.einsum(
            "ij,ij->i",
            P[row[offset:stop]],
            Q[col[offset:stop]]
        )

        error = predicted - ratings[offset:stop]

        squared_error += float(
            np.sum(error.astype(np.float64)**2)
        )

    rmse = np.sqrt(squared_error / len(ratings))

    objective = squared_error + reg * (
        np.sum(P.astype(np.float64)**2)
        + np.sum(Q.astype(np.float64)**2)
    )

    return rmse, objective
