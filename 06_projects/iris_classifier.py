# ============================================================
# Mini Project 01 — Iris Flower Classifier (End-to-End)
# ============================================================
# This is a complete ML pipeline from raw data to evaluation.
# Great for your GitHub as a showcase project.

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets        import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing   import StandardScaler
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import accuracy_score, classification_report
from sklearn.pipeline        import Pipeline

# ─────────────────────────────────────────────────────────
# STEP 1: Load & Explore Data
# ─────────────────────────────────────────────────────────
print("=" * 55)
print(" Iris Flower Classification Pipeline")
print("=" * 55)

iris = load_iris()
df   = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print(f"\n[1] Dataset shape  : {df.shape}")
print(f"    Classes        : {df['species'].unique().tolist()}")
print(f"    Class balance  :\n{df['species'].value_counts()}")
print(f"\n    Summary stats:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────────────────
# STEP 2: Prepare Features & Labels
# ─────────────────────────────────────────────────────────
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[2] Train samples  : {X_train.shape[0]}")
print(f"    Test  samples  : {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────
# STEP 3: Build Pipeline (scaler + model)
# ─────────────────────────────────────────────────────────
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model",  RandomForestClassifier(random_state=42)),
])

# ─────────────────────────────────────────────────────────
# STEP 4: Hyperparameter Tuning with Grid Search
# ─────────────────────────────────────────────────────────
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth":    [None, 3, 5],
}

print("\n[3] Running GridSearchCV (3-fold CV)...")
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"    Best params    : {grid_search.best_params_}")
print(f"    Best CV score  : {grid_search.best_score_:.4f}")

# ─────────────────────────────────────────────────────────
# STEP 5: Evaluate on Test Set
# ─────────────────────────────────────────────────────────
best_model = grid_search.best_estimator_
y_pred     = best_model.predict(X_test)
test_acc   = accuracy_score(y_test, y_pred)

print(f"\n[4] Test Accuracy  : {test_acc:.4f} ({test_acc*100:.1f}%)")
print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ─────────────────────────────────────────────────────────
# STEP 6: Feature Importance
# ─────────────────────────────────────────────────────────
rf          = best_model.named_steps["model"]
importances = rf.feature_importances_

print("[5] Feature Importances:")
for feat, imp in sorted(zip(iris.feature_names, importances), key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    print(f"    {feat:<28} {bar} {imp:.4f}")

# ─────────────────────────────────────────────────────────
# STEP 7: Predict on New Unseen Flower
# ─────────────────────────────────────────────────────────
new_flower = np.array([[6.3, 2.9, 5.6, 1.8]])   # Virginia-like
prediction = best_model.predict(new_flower)
probas     = best_model.predict_proba(new_flower)[0]

print(f"\n[6] Prediction for new flower {new_flower[0].tolist()}:")
print(f"    Predicted species : {iris.target_names[prediction[0]]}")
print(f"    Confidence        :")
for species, prob in zip(iris.target_names, probas):
    print(f"      {species:<15} {prob:.4f}")

print("\n✅ Pipeline complete. Ready to push to GitHub!")
