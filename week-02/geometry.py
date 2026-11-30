import numpy as np

def gram_schmidt(A):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        v = A[:, j] - Q[:, :j] @ (Q[:, :j].T @ A[:, j])  # remove all earlier projections at once
        Q[:, j] = v / np.linalg.norm(v)
    return Q


def assign(X, C):
    D = (X**2).sum(axis=1)[:, None] + (C**2).sum(axis=1)[None, :] - 2 * X @ C.T
    D = np.maximum(D, 0)          # rounding can make tiny negatives
    labels = D.argmin(axis=1)
    return D, labels



if __name__ == "__main__":
    A = np.random.default_rng(0).normal(size=(5, 3))
    Q = gram_schmidt(A)
    print(np.allclose(Q.T @ Q, np.eye(3)))