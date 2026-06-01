# ============================================================
# 03 - Linear Algebra with NumPy (Core of ML Math)
# ============================================================
import numpy as np

np.random.seed(42)

# --- 1. Matrix Multiplication ---
# The most important operation in deep learning
A = np.array([[1, 2], [3, 4], [5, 6]])   # shape (3, 2)
B = np.array([[1, 0], [0, 1]])            # shape (2, 2) — identity

C = A @ B          # preferred syntax (Python 3.5+)
D = np.dot(A, B)   # equivalent

print("A @ B:\n", C)

# Neural network forward pass: output = X @ W + b
X = np.random.rand(10, 4)    # 10 samples, 4 features
W = np.random.rand(4, 3)     # weights: 4 inputs → 3 outputs
b = np.zeros(3)              # bias

Z = X @ W + b                # linear transformation
print("\nForward pass output shape:", Z.shape)   # (10, 3)

# --- 2. Transpose ---
W_T = W.T
print("\nW shape:", W.shape, "→ W.T shape:", W_T.shape)

# --- 3. Dot Product (1D vectors) ---
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
dot = np.dot(v1, v2)   # 1*4 + 2*5 + 3*6 = 32
print("\nDot product:", dot)

# --- 4. Norms (used in regularization, distance metrics) ---
v = np.array([3.0, 4.0])

l1_norm = np.linalg.norm(v, ord=1)   # Manhattan → 7
l2_norm = np.linalg.norm(v)          # Euclidean → 5
print(f"\nL1 norm: {l1_norm}, L2 norm: {l2_norm}")

# --- 5. Matrix Inverse ---
A_sq  = np.array([[2.0, 1.0], [1.0, 3.0]])
A_inv = np.linalg.inv(A_sq)
print("\nA * A_inv (should be identity):\n", (A_sq @ A_inv).round(5))

# --- 6. Eigenvalues & Eigenvectors (PCA foundation) ---
cov_matrix = np.array([[4.0, 2.0], [2.0, 3.0]])
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
print("\nEigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)

# --- 7. SVD — Singular Value Decomposition (used in PCA, recommendations) ---
X = np.random.rand(5, 3)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
print(f"\nSVD shapes — U:{U.shape}, S:{S.shape}, Vt:{Vt.shape}")

# Reconstruct original matrix from SVD
X_reconstructed = U @ np.diag(S) @ Vt
print("Reconstruction error:", np.allclose(X, X_reconstructed))  # True

# --- 8. Solve Linear System Ax = b (used in Linear Regression) ---
# Normal equation: θ = (X^T X)^-1 X^T y
np.random.seed(0)
X_data = np.random.rand(20, 3)
y_true = np.random.rand(20)

# Add bias column
X_b = np.c_[np.ones(20), X_data]   # shape (20, 4)

# Closed-form solution for linear regression
theta = np.linalg.lstsq(X_b, y_true, rcond=None)[0]
print("\nLinear Regression coefficients:", theta.round(4))

y_pred = X_b @ theta
mse    = np.mean((y_true - y_pred) ** 2)
print(f"MSE: {mse:.6f}")
