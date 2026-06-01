# ============================================================
# 02 - NumPy Operations for ML/AI
# ============================================================
import numpy as np

np.random.seed(42)

# --- 1. Element-wise Operations ---
a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([0.5, 1.5, 2.5, 3.5])

print(a + b)      # add
print(a * b)      # multiply (NOT matrix multiply)
print(a ** 2)     # square each element
print(np.sqrt(a)) # sqrt each element

# --- 2. Broadcasting ---
# NumPy automatically expands dimensions — critical for ML
X      = np.random.rand(100, 5)   # 100 samples, 5 features
mean   = X.mean(axis=0)           # shape (5,) — mean per feature
std    = X.std(axis=0)            # shape (5,)

# Broadcasting: (100,5) - (5,) → normalizes each feature
X_norm = (X - mean) / std
print("Mean after norm:", X_norm.mean(axis=0).round(5))  # ≈ 0
print("Std  after norm:", X_norm.std(axis=0).round(5))   # ≈ 1

# --- 3. Aggregation Functions ---
losses = np.array([0.9, 0.7, 0.5, 0.4, 0.3])

print(f"Mean loss  : {losses.mean():.4f}")
print(f"Min  loss  : {losses.min():.4f}")
print(f"Max  loss  : {losses.max():.4f}")
print(f"Std  loss  : {losses.std():.4f}")
print(f"Sum  loss  : {losses.sum():.4f}")

# axis argument
X = np.random.rand(4, 3)
print("\nRow means  :", X.mean(axis=1))   # mean per sample
print("Col means  :", X.mean(axis=0))    # mean per feature

# --- 4. Activation Functions (implemented with NumPy) ---
def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    exp_z = np.exp(z - np.max(z))   # subtract max for numerical stability
    return exp_z / exp_z.sum()

z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

print("\nReLU   :", relu(z))
print("Sigmoid:", sigmoid(z).round(4))
print("Softmax:", softmax(z).round(4))
print("Softmax sum:", softmax(z).sum())  # should be 1.0

# --- 5. Loss Functions ---
def mse_loss(y_true, y_pred):
    """Mean Squared Error — used in regression."""
    return np.mean((y_true - y_pred) ** 2)

def binary_cross_entropy(y_true, y_pred, eps=1e-8):
    """BCE — used in binary classification."""
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

y_true = np.array([1, 0, 1, 1, 0])
y_pred = np.array([0.9, 0.1, 0.8, 0.7, 0.2])

print(f"\nMSE Loss : {mse_loss(y_true, y_pred):.4f}")
print(f"BCE Loss : {binary_cross_entropy(y_true, y_pred):.4f}")

# --- 6. Argmax & Argmin ---
logits     = np.array([0.1, 2.5, 0.3, 1.2])
predicted  = np.argmax(logits)   # index of highest score
print(f"\nPredicted class: {predicted}")   # 1

# Multi-sample predictions
batch_logits = np.random.rand(5, 4)   # 5 samples, 4 classes
predictions  = np.argmax(batch_logits, axis=1)
print("Batch predictions:", predictions)
