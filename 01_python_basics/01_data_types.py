# ============================================================
# 01 - Python Data Types for ML/AI
# ============================================================
# In ML, you constantly work with numbers, lists, dicts, and
# booleans. This file covers the essentials with ML context.

# --- 1. Numeric Types ---
integer_val = 42          # used for: epochs, batch size, labels
float_val   = 3.14159     # used for: loss, accuracy, weights
complex_val = 2 + 3j      # rare in ML, used in signal processing

print(type(integer_val))  # <class 'int'>
print(type(float_val))    # <class 'float'>

# --- 2. Strings ---
model_name = "ResNet-50"
dataset    = "ImageNet"

# f-strings (very common in ML logging)
epoch = 5
loss  = 0.234
print(f"Epoch {epoch} | Loss: {loss:.4f}")

# --- 3. Booleans ---
is_training  = True
use_gpu      = False

# Booleans in conditions
if is_training:
    print("Model is in training mode")

# --- 4. Lists (ordered, mutable) ---
# Common for storing metrics across epochs
train_losses = [0.9, 0.7, 0.5, 0.3, 0.2]
layers       = ["conv1", "relu", "maxpool", "fc"]

print(train_losses[0])    # first loss  → 0.9
print(train_losses[-1])   # last loss   → 0.2
print(train_losses[1:3])  # slice       → [0.7, 0.5]

# --- 5. Tuples (ordered, immutable) ---
# Common for image dimensions, shapes
image_shape = (224, 224, 3)   # height, width, channels
print(f"Image shape: {image_shape}")

# Unpacking
height, width, channels = image_shape
print(f"H={height}, W={width}, C={channels}")

# --- 6. Dictionaries (key-value pairs) ---
# Very common: storing hyperparameters, configs, results
hyperparams = {
    "learning_rate": 0.001,
    "batch_size":    32,
    "epochs":        100,
    "optimizer":     "adam",
    "dropout":       0.5
}

print(hyperparams["learning_rate"])   # 0.001
hyperparams["epochs"] = 200           # update value

# Iterate over a dict (common when logging)
for key, value in hyperparams.items():
    print(f"  {key}: {value}")

# --- 7. Sets (unique values, unordered) ---
# Useful for unique labels, vocabulary
labels_seen = {"cat", "dog", "cat", "bird"}
print(labels_seen)  # {'cat', 'dog', 'bird'} — duplicates removed

# --- 8. None ---
# Represents absence of value (uninitialized model, etc.)
best_model = None

if best_model is None:
    print("No model saved yet")

# --- 9. Type Conversion ---
# ML data often comes as strings from CSVs
str_val  = "42"
int_val  = int(str_val)      # "42" → 42
flt_val  = float(str_val)    # "42" → 42.0
bool_val = bool(0)           # 0 → False, any non-zero → True

print(int_val, flt_val, bool_val)

# --- 10. Checking Types ---
values = [1, 2.0, "three", True, None]
for v in values:
    print(f"{str(v):<10} → {type(v).__name__}")
