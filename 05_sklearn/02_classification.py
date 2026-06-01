# ============================================================
# 02 - Classification with Scikit-Learn
# ============================================================
import numpy as np
from sklearn.datasets        import load_iris, make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.metrics         import (accuracy_score, classification_report,
                                     confusion_matrix)

np.random.seed(42)

# ── 1. Load Dataset ───────────────────────────────────────
iris    = load_iris()
X, y    = iris.data, iris.target
classes = iris.target_names

print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Classes: {classes}")

# ── 2. Train/Test Split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. Feature Scaling (critical for many algorithms) ─────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit on train, transform train
X_test  = scaler.transform(X_test)        # ONLY transform test (no data leakage!)

# ── 4. Train Multiple Classifiers ────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree":       DecisionTreeClassifier(max_depth=4),
    "Random Forest":       RandomForestClassifier(n_estimators=100),
    "SVM":                 SVC(kernel="rbf", C=1.0),
}

results = {}
print("\n── Model Comparison ──")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    acc      = accuracy_score(y_test, y_pred)
    cv_score = cross_val_score(model, X_train, y_train, cv=5).mean()
    results[name] = {"test_acc": acc, "cv_acc": cv_score}
    print(f"  {name:<25} Test Acc: {acc:.4f}  |  CV Acc: {cv_score:.4f}")

# ── 5. Best Model Evaluation ─────────────────────────────
best_name  = max(results, key=lambda k: results[k]["test_acc"])
best_model = models[best_name]

print(f"\nBest model: {best_name}")

y_pred = best_model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=classes))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ── 6. Feature Importance (Random Forest) ────────────────
rf    = models["Random Forest"]
imp   = rf.feature_importances_
names = iris.feature_names

print("\nFeature Importances:")
for feature, importance in sorted(zip(names, imp), key=lambda x: -x[1]):
    bar = "█" * int(importance * 40)
    print(f"  {feature:<25} {bar} {importance:.4f}")

# ── 7. Predict on New Sample ─────────────────────────────
new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])     # likely setosa
new_scaled = scaler.transform(new_sample)
pred       = best_model.predict(new_scaled)
proba      = best_model.predict_proba(new_scaled) if hasattr(best_model, "predict_proba") else None

print(f"\nNew sample prediction: {classes[pred[0]]}")
if proba is not None:
    for cls, p in zip(classes, proba[0]):
        print(f"  P({cls}) = {p:.4f}")
