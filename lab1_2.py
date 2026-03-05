import numpy as np

A_test = np.array([[1, 2],
                   [3, 4],
                   [5, 6]], dtype=float)

np.savetxt("A.csv", A_test, delimiter=",", fmt="%.6f")

A = np.loadtxt("A.csv", delimiter=",", dtype=float)

AT = A.T

ATA = AT.dot(A)

det = np.linalg.det(ATA)

ATA_INV = np.linalg.inv(ATA)

ATA_INV_AT = ATA_INV.dot(AT)

print("A=\n", A)

print("A^T=\n", AT)

print("A^T A=\n", ATA)

print("(A^T A)^-1 A^T=\n", ATA_INV_AT)
