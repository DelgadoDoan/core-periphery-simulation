import numpy as np
from dataclasses import dataclass


@dataclass
class Metrics:
    eigenvalues: np.ndarray
    top4_eigenvals: np.ndarray
    neg_ones: int
    zeros: int


# ideal cp (fully interconnected nodes with each peripheral node attached to each core)
def make_ideal_cp(blocks):
    n = sum(c + p for c, p in blocks)
    A = np.zeros((n, n), dtype=int)
    idx = 0

    for c, p in blocks:
        cores = list(range(idx, idx + c))
        periphery = list(range(idx + c, idx + c + p))

        # core-core connections (clique, no self-loops)
        for i in cores:
            for j in cores:
                if i != j:
                    A[i, j] = 1

        # periphery-core connections (both directions)
        for i in periphery:
            for j in cores:
                A[i, j] = 1
                A[j, i] = 1

        idx += c + p

    return A


# make random edits
def make_edits(A, num_edits, seed=42):
    np.random.seed(seed)
    n = A.shape[0]
    A_new = A.copy()
    possible_indices = [(i, j) for i in range(n) for j in range(n) if i != j]
    edit_indices = np.random.choice(len(possible_indices), size=num_edits, replace=False)

    for idx in edit_indices:
        i, j = possible_indices[idx]
        A_new[i, j] = 1 - A_new[i, j]
        A_new[j, i] = 1 - A_new[j, i]

    return A_new


# make random edits but no intercore edges are created
def make_edits_no_intercore(A, num_edits, seed=42):
    np.random.seed(seed)
    n = A.shape[0]
    A_new = A.copy()

    # find connected components (blocks) from adjacency
    visited = [False] * n
    components = []

    for start in range(n):
        if not visited[start]:
            stack = [start]
            comp = []
            while stack:
                u = stack.pop()
                if not visited[u]:
                    visited[u] = True
                    comp.append(u)
                    neighbors = np.where(A[u] > 0)[0]
                    stack.extend(neighbors)
            components.append(comp)

    # candidate edges: only within the same component
    possible_indices = []
    for comp in components:
        for i in comp:
            for j in comp:
                if i < j:  # avoid duplicates, no self-loops
                    possible_indices.append((i, j))

    if num_edits > len(possible_indices):
        raise ValueError(
            f"num_edits={num_edits} exceeds allowed={len(possible_indices)} within-block edges"
        )

    edit_indices = np.random.choice(len(possible_indices), size=num_edits, replace=False)

    # flip chosen edges
    for idx in edit_indices:
        i, j = possible_indices[idx]
        A_new[i, j] = 1 - A_new[i, j]
        A_new[j, i] = 1 - A_new[j, i]

    return A_new


def compute_metrics(A: np.ndarray) -> Metrics:
    eigvals = np.linalg.eigvals(A)
    real_vals = np.real(eigvals)

    # Top-4 eigenvalues by absolute magnitude
    top4 = np.sort(np.abs(real_vals))[::-1][:4]

    # Count near -1 and 0 eigenvalues
    neg_ones = int(np.sum(np.isclose(real_vals, -1.0, atol=1e-8)))
    zeros    = int(np.sum(np.isclose(real_vals,  0.0, atol=1e-8)))

    return Metrics(
        eigenvalues=real_vals,
        top4_eigenvals=top4,
        neg_ones=neg_ones,
        zeros=zeros
    )