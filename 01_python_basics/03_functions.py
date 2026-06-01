# ============================================================
# 03 - Functions for ML/AI
# ============================================================

import math

# --- 1. Basic Function ---
def greet_ml():
    print("Welcome to ML with Python!")

greet_ml()

# --- 2. Parameters & Return Values ---
def calculate_accuracy(correct: int, total: int) -> float:
    """Return classification accuracy as a percentage."""
    return (correct / total) * 100

acc = calculate_accuracy(92, 100)
print(f"Accuracy: {acc:.2f}%")

# --- 3. Default Arguments ---
def train_model(epochs=10, learning_rate=0.001, verbose=True):
    for epoch in range(1, epochs + 1):
        loss = 1 / epoch               # fake decreasing loss
        if verbose:
            print(f"  Epoch {epoch} — Loss: {loss:.4f}")

train_model(epochs=3)
train_model(epochs=2, verbose=False)   # silent training

# --- 4. *args — variable positional arguments ---
def average_loss(*losses):
    """Compute mean of any number of loss values."""
    return sum(losses) / len(losses)

print(average_loss(0.9, 0.7, 0.5, 0.3))

# --- 5. **kwargs — variable keyword arguments ---
def build_config(**kwargs):
    """Build a model config dict from keyword arguments."""
    config = {}
    for key, value in kwargs.items():
        config[key] = value
    return config

cfg = build_config(model="ResNet", optimizer="adam", lr=0.001)
print(cfg)

# --- 6. Lambda Functions ---
# Quick single-expression functions, common in data pipelines
normalize   = lambda x, mean, std: (x - mean) / std
relu        = lambda x: max(0, x)
sigmoid     = lambda x: 1 / (1 + math.exp(-x))

print(normalize(10, 5, 2))    # 2.5
print(relu(-3))               # 0
print(f"{sigmoid(0):.4f}")    # 0.5000

# --- 7. Functions as First-Class Objects ---
# Pass functions as arguments (common in ML frameworks)
def apply_activation(values: list, activation_fn):
    return [activation_fn(v) for v in values]

raw_outputs = [-2.0, -0.5, 0.0, 1.0, 2.5]
activated   = apply_activation(raw_outputs, relu)
print(activated)   # [0, 0, 0, 1.0, 2.5]

# --- 8. Recursive Functions ---
def factorial(n: int) -> int:
    """Useful in probability calculations."""
    if n <= 1:
        return 1
    return n * factorial(n - 1)

print(factorial(5))   # 120

# --- 9. Docstrings (important for GitHub readability) ---
def softmax(scores: list) -> list:
    """
    Compute the softmax of a list of raw scores.

    Args:
        scores (list): Raw logit values from a model.

    Returns:
        list: Probability distribution (sums to 1.0).

    Example:
        >>> softmax([1.0, 2.0, 3.0])
        [0.09, 0.24, 0.67]
    """
    exps  = [math.exp(s) for s in scores]
    total = sum(exps)
    return [round(e / total, 4) for e in exps]

probs = softmax([1.0, 2.0, 3.0])
print(probs)          # [0.0900, 0.2447, 0.6652]
print(sum(probs))     # ≈ 1.0

# --- 10. Generators (memory-efficient for large datasets) ---
def batch_generator(data: list, batch_size: int):
    """Yield batches of data — memory efficient for large datasets."""
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]

dataset = list(range(100))    # 100 samples
for batch in batch_generator(dataset, batch_size=20):
    print(f"Batch size: {len(batch)}, first: {batch[0]}, last: {batch[-1]}")
