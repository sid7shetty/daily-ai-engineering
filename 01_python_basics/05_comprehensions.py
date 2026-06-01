# ============================================================
# 05 - Comprehensions & Pythonic Code for ML/AI
# ============================================================
# Comprehensions are heavily used in data preprocessing pipelines.

# --- 1. List Comprehensions ---
# Without comprehension:
squared = []
for x in range(10):
    squared.append(x ** 2)

# With comprehension (preferred):
squared = [x ** 2 for x in range(10)]
print(squared)

# With condition — filter values
positives = [x for x in [-3, -1, 0, 2, 5] if x > 0]
print(positives)   # [2, 5]

# Apply normalization to a list
data      = [10, 20, 30, 40, 50]
mean      = sum(data) / len(data)
std       = (sum((x - mean) ** 2 for x in data) / len(data)) ** 0.5
normalized = [(x - mean) / std for x in data]
print([round(v, 3) for v in normalized])

# --- 2. Dictionary Comprehensions ---
features = ["age", "height", "weight", "salary"]

# Map each feature to its index (useful for encoding)
feature_index = {feat: i for i, feat in enumerate(features)}
print(feature_index)  # {'age': 0, 'height': 1, ...}

# Invert the mapping
index_feature = {v: k for k, v in feature_index.items()}
print(index_feature)

# --- 3. Set Comprehensions ---
labels_raw = ["cat", "dog", "cat", "bird", "dog", "fish"]
unique_labels = {label for label in labels_raw}
print(unique_labels)   # {'cat', 'dog', 'bird', 'fish'}

# --- 4. Generator Expressions (memory efficient) ---
# Don't build the full list in memory
total = sum(x ** 2 for x in range(1_000_000))   # no list created
print(total)

# --- 5. Nested Comprehensions ---
# Flatten a 2D matrix to 1D
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
flat   = [val for row in matrix for val in row]
print(flat)   # [1, 2, 3, 4, 5, 6, 7, 8, 9]

# Transpose a matrix
transposed = [[row[i] for row in matrix] for i in range(3)]
print(transposed)

# --- 6. zip, map, filter ---
# zip: pair up features and labels
samples = [0.2, 0.5, 0.8, 0.1]
targets = [0,   1,   1,   0  ]

for sample, target in zip(samples, targets):
    print(f"  x={sample}, y={target}")

# map: apply function to every element
raw_scores = [-1.5, 0.0, 2.3, -0.7]
relu_scores = list(map(lambda x: max(0, x), raw_scores))
print(relu_scores)   # [0, 0, 2.3, 0]

# filter: keep only matching elements
valid = list(filter(lambda x: x is not None, [1.0, None, 2.0, None, 3.0]))
print(valid)   # [1.0, 2.0, 3.0]

# --- 7. enumerate and zip together ---
classes  = ["cat", "dog", "bird"]
accuracy = [0.91, 0.87, 0.78]

for i, (cls, acc) in enumerate(zip(classes, accuracy)):
    print(f"  [{i}] {cls:<6} → {acc*100:.1f}%")

# --- 8. Walrus Operator := (Python 3.8+) ---
# Assign and use in the same expression
import math
data_points = [0.1, 0.4, 0.9, 0.7, 0.3]

# Compute and immediately use
if (n := len(data_points)) > 3:
    print(f"Dataset has {n} points — sufficient for training")
