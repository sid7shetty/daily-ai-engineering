# ============================================================
# 01 - NumPy Arrays — Foundation of ML/AI in Python
# ============================================================
import numpy as np

# --- 1. Creating Arrays ---
a = np.array([1, 2, 3, 4, 5])             # 1D array
b = np.array([[1, 2, 3], [4, 5, 6]])      # 2D array (matrix)
c = np.zeros((3, 3))                       # 3x3 zeros
d = np.ones((2, 4))                        # 2x4 ones
e = np.eye(4)                              # 4x4 identity matrix
f = np.random.randn(100, 10)              # 100 samples, 10 features

print("Shape:", b.shape)     # (2, 3)
print("Dtype:", b.dtype)     # int64
print("Ndim :", b.ndim)      # 2
print("Size :", b.size)      # 6

# --- 2. arange and linspace ---
epochs   = np.arange(1, 11)               # [1, 2, ..., 10]
lr_decay = np.linspace(0.01, 0.0001, 10) # 10 evenly spaced LR values

print(epochs)
print(lr_decay.round(5))

# --- 3. Indexing & Slicing ---
X = np.random.rand(10, 5)    # 10 samples, 5 features

first_row  = X[0]            # first sample
last_col   = X[:, -1]        # last feature for all samples
top3       = X[:3]           # first 3 samples
sub_matrix = X[2:5, 1:4]     # rows 2-4, cols 1-3

print("X shape  :", X.shape)
print("sub shape:", sub_matrix.shape)

# --- 4. Boolean Indexing (very useful in data filtering) ---
scores = np.array([0.9, 0.4, 0.7, 0.2, 0.85])
high   = scores[scores > 0.6]   # filter high-confidence predictions
print("High-confidence:", high)

# --- 5. Reshaping ---
flat    = np.arange(12)          # [0, 1, ..., 11]
matrix  = flat.reshape(3, 4)    # 3x4 matrix
back    = matrix.flatten()      # back to 1D

print(matrix)
print("Flattened:", back)

# Reshape for neural network input (add batch dimension)
image   = np.random.rand(28, 28)         # grayscale image
batched = image.reshape(1, 28 * 28)      # flatten for FC layer
print("Batched shape:", batched.shape)   # (1, 784)

# --- 6. Random Operations ---
np.random.seed(42)    # reproducibility — always set in ML!

X_data = np.random.randn(1000, 20)   # 1000 samples, 20 features
y_data = np.random.randint(0, 3, 1000)  # 3-class labels

# Shuffle dataset
indices = np.random.permutation(len(X_data))
X_shuffled = X_data[indices]
y_shuffled = y_data[indices]

print("Shuffled X shape:", X_shuffled.shape)

# --- 7. Train/Test Split (manual) ---
split      = int(0.8 * len(X_data))
X_train    = X_shuffled[:split]
X_test     = X_shuffled[split:]
y_train    = y_shuffled[:split]
y_test     = y_shuffled[split:]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
