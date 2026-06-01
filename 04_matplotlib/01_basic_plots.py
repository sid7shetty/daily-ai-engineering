# ============================================================
# 01 - Matplotlib for ML Visualization
# ============================================================
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works without display)
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# ── 1. Training Loss & Accuracy Curves ────────────────────
epochs      = np.arange(1, 51)
train_loss  = 1.0 / (1 + 0.1 * epochs) + np.random.rand(50) * 0.02
val_loss    = train_loss + 0.05 + np.random.rand(50) * 0.03
train_acc   = 1 - train_loss + np.random.rand(50) * 0.01
val_acc     = train_acc - 0.05

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(epochs, train_loss, label="Train Loss",  color="steelblue")
axes[0].plot(epochs, val_loss,   label="Val Loss",    color="tomato", linestyle="--")
axes[0].set_title("Training & Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs, train_acc, label="Train Acc",   color="seagreen")
axes[1].plot(epochs, val_acc,   label="Val Acc",     color="orange", linestyle="--")
axes[1].set_title("Training & Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: training_curves.png")

# ── 2. Confusion Matrix Heatmap ───────────────────────────
from sklearn.metrics import confusion_matrix
import seaborn as sns

y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 1])
y_pred = np.array([0, 2, 2, 0, 0, 2, 0, 1, 1, 1])
cm     = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Cat", "Dog", "Bird"],
            yticklabels=["Cat", "Dog", "Bird"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: confusion_matrix.png")

# ── 3. Feature Distribution (Histogram) ───────────────────
age    = np.random.normal(35, 10, 200)
salary = np.random.normal(55000, 15000, 200)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(age, bins=20, color="steelblue", edgecolor="white", alpha=0.8)
axes[0].axvline(age.mean(), color="red", linestyle="--", label=f"Mean={age.mean():.1f}")
axes[0].set_title("Age Distribution")
axes[0].set_xlabel("Age")
axes[0].legend()

axes[1].hist(salary, bins=20, color="seagreen", edgecolor="white", alpha=0.8)
axes[1].axvline(salary.mean(), color="red", linestyle="--", label=f"Mean={salary.mean():.0f}")
axes[1].set_title("Salary Distribution")
axes[1].set_xlabel("Salary (€)")
axes[1].legend()

plt.tight_layout()
plt.savefig("distributions.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: distributions.png")

# ── 4. Scatter Plot (Feature Correlation) ─────────────────
x1 = np.random.randn(100)
x2 = x1 * 0.7 + np.random.randn(100) * 0.5
labels = np.where(x1 + x2 > 0, 1, 0)

plt.figure(figsize=(6, 5))
plt.scatter(x1[labels == 0], x2[labels == 0], c="steelblue", label="Class 0", alpha=0.7)
plt.scatter(x1[labels == 1], x2[labels == 1], c="tomato",    label="Class 1", alpha=0.7)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Feature Space — Binary Classification")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("scatter.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved: scatter.png")

print("\nAll plots saved. Tip: commit these to your GitHub repo /assets folder!")
