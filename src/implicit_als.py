import numpy as np
from scipy.linalg import solve


def update_factors(matrix, fixed, reg, alpha):

    if reg <= 0 or not np.isfinite(reg):
        raise ValueError("Regularization must be positive.")

    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("Alpha must be non-negative.")

    factors = fixed.shape[1]
    identity = np.eye(factors, dtype=np.float32)

    gram = fixed.T @ fixed
    base = gram + reg * identity

    output = np.zeros(
        (matrix.shape[0], factors),
        dtype=np.float32
    )

    for i in range(matrix.shape[0]):

        a, b = matrix.indptr[i:i+2]
        ids = matrix.indices[a:b]

        if len(ids) == 0:
            continue

        V = fixed[ids]

        A = base + alpha * (V.T @ V)
        rhs = (1 + alpha) * V.sum(axis=0)

        output[i] = solve(
            A,
            rhs,
            assume_a="pos",
            check_finite=False
        )

    return output


def calculate_objective(X, Y, pr, pc, reg, alpha):

    xf = X.astype(np.float64)
    yf = Y.astype(np.float64)

    gx = xf.T @ xf
    gy = yf.T @ yf

    total = float(np.sum(gx * gy))

    for offset in range(0, len(pr), 50000):

        stop = offset + 50000

        prediction = np.einsum(
            "ij,ij->i",
            xf[pr[offset:stop]],
            yf[pc[offset:stop]]
        )

        correction = (
            (1 + alpha) * (1 - prediction)**2
            - prediction**2
        )

        total += float(correction.sum())

    penalty = reg * (
        np.sum(xf**2) + np.sum(yf**2)
    )

    return total + penalty
