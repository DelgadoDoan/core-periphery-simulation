import numpy as np
from utils import (
    make_ideal_cp, 
    make_edits,
    make_edits_no_intercore,
)


# input [(c1, p1), (c2, p2), ...]
matrix = make_ideal_cp([(2, 3), (3, 2)])

# ideal
print("Ideal:\n")

print("Adjacency Matrix:")
print(matrix)

eigenvalues, _ = np.linalg.eig(matrix)
print("\nEigenvalues:")
print(eigenvalues)

print("\n")

# with edits
print("With edits:\n")

edited = make_edits(matrix, num_edits=5, seed=42)

print("Adjacency Matrix:")
print(edited)

edited_eigenvalues, _ = np.linalg.eig(edited)
print("\nEigenvalues:")
print(edited_eigenvalues)

# with no intercore edits
print("With no intercore edits:\n")

edited_no_intercore = make_edits_no_intercore(matrix, num_edits=20, seed=42)

print("Adjacency Matrix:")
print(edited_no_intercore)

edited_no_intercore_eigenvalues, _ = np.linalg.eig(edited_no_intercore)
print("\nEigenvalues:")
print(edited_no_intercore_eigenvalues)