# ============================================================
# 02 - Control Flow for ML/AI
# ============================================================

# --- 1. if / elif / else ---
accuracy = 0.93

if accuracy >= 0.95:
    print("Excellent model performance")
elif accuracy >= 0.85:
    print("Good model performance")
elif accuracy >= 0.70:
    print("Acceptable — consider tuning")
else:
    print("Poor performance — revisit data or model")

# --- 2. for loops ---
# Simulating training epochs
epochs     = 5
train_loss = 1.0

for epoch in range(1, epochs + 1):
    train_loss *= 0.75   # fake loss decay
    print(f"Epoch {epoch}/{epochs} — Loss: {train_loss:.4f}")

# Loop over a list
features = ["age", "salary", "experience", "education"]
for i, feature in enumerate(features):
    print(f"  Feature {i}: {feature}")

# --- 3. while loops ---
# Used in early stopping, training until convergence
patience    = 0
max_patience = 3
best_loss   = float("inf")
losses      = [0.8, 0.6, 0.58, 0.59, 0.60, 0.61]

for loss in losses:
    if loss < best_loss:
        best_loss = loss
        patience  = 0
    else:
        patience += 1

    if patience >= max_patience:
        print(f"Early stopping triggered at loss={loss:.4f}")
        break

# --- 4. break / continue ---
# Skip NaN values in a dataset
data = [1.2, 3.4, None, 2.1, None, 5.6]

for val in data:
    if val is None:
        continue        # skip missing values
    print(f"Processing: {val}")

# Stop once we find first outlier
threshold = 5.0
for val in data:
    if val is None:
        continue
    if val > threshold:
        print(f"Outlier found: {val}")
        break

# --- 5. Ternary (one-line if) ---
mode  = "train"
label = "Training Mode" if mode == "train" else "Evaluation Mode"
print(label)

# --- 6. Nested loops ---
# Common in grid search / hyperparameter tuning
learning_rates = [0.001, 0.01]
batch_sizes    = [16, 32]

for lr in learning_rates:
    for bs in batch_sizes:
        print(f"  Testing: lr={lr}, batch_size={bs}")

# --- 7. match/case (Python 3.10+) ---
# Useful for routing model types
model_type = "cnn"

match model_type:
    case "cnn":
        print("Using Convolutional Neural Network")
    case "rnn":
        print("Using Recurrent Neural Network")
    case "transformer":
        print("Using Transformer architecture")
    case _:
        print("Unknown model type")
