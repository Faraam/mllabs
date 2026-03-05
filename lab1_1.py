import numpy as np

def inv(A, b):
    A = np.array(A, dtype=float)
    B = np.array(b, dtype=float)
    return np.linalg.inv(A).dot(B)

def solve(A,b):
    A = np.array(A, dtype=float)
    B = np.array(b, dtype=float)
    return np.linalg.solve(A, B)

def cramer(A, b):
    A = np.array(A, dtype=float)
    B = np.array(b, dtype=float)

    n = A.shape

    detA = np.linalg.det(A)

    x = np.zeros(n[0], dtype=float)
    for i in range(n[0]):
        Ai = A.copy()
        Ai[:, i] = B
        x[i] = np.linalg.det(Ai) / detA
    return x

A = [[2, 3, -1],
    [3, -1, 4],
    [5, -2, 2]]
b = [5, 13, 7]
print("inv ", inv(A, b))
print("cramer ",cramer(A, b))
print("solve ",solve(A, b))