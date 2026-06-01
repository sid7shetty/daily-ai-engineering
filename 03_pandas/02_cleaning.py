# ============================================================
# 02 - Data Cleaning with Pandas (Real ML Workflow)
# ============================================================
import pandas as pd
import numpy as np

# Simulate a messy real-world dataset
np.random.seed(42)

data = {
    "age":         [25, np.nan, 35, 45, np.nan, 28, 55, 33],
    "salary":      [40000, 60000, np.nan, 90000, 45000, np.nan, 110000, 55000],
    "experience":  [2, 5, 8, 15, 3, 4, 22, 7],
    "department":  ["IT", "HR", "IT", np.nan, "Finance", "HR", "IT", "Finance"],
    "hired":       [1, 0, 1, 1, 0, 0, 1, 1],
    "email":       ["a@x.com", "b@x.com", "INVALID", "d@x.com", "e@x.com", "f@x.com", "g@x.com", "h@x.com"],
}
df = pd.DataFrame(data)
print("Original dataset:")
print(df)

# --- 1. Check Missing Values ---
print("\nMissing values per column:")
print(df.isnull().sum())

missing_pct = df.isnull().mean() * 100
print("\nMissing %:")
print(missing_pct.round(1))

# --- 2. Handle Missing Values ---
# Option A: Drop rows with ANY null
df_dropped = df.dropna()
print(f"\nAfter dropna: {df_dropped.shape[0]} rows (was {df.shape[0]})")

# Option B: Fill with mean/median/mode (better for ML)
df_filled = df.copy()
df_filled["age"]    = df_filled["age"].fillna(df_filled["age"].median())
df_filled["salary"] = df_filled["salary"].fillna(df_filled["salary"].mean())
df_filled["department"] = df_filled["department"].fillna(df_filled["department"].mode()[0])

print("\nAfter filling nulls:")
print(df_filled.isnull().sum())

# --- 3. Remove Duplicates ---
df_filled = df_filled.drop_duplicates()

# --- 4. Fix Data Types ---
df_filled["age"]        = df_filled["age"].astype(int)
df_filled["salary"]     = df_filled["salary"].astype(float)
df_filled["hired"]      = df_filled["hired"].astype(int)

print("\nDtypes after fixing:")
print(df_filled.dtypes)

# --- 5. Validate & Fix Values ---
# Remove invalid emails
valid_email = df_filled["email"].str.contains(r"@.*\.", regex=True)
df_filled   = df_filled[valid_email]
print(f"\nRows with valid email: {len(df_filled)}")

# Clip outliers (salary > 200k is probably a typo)
df_filled["salary"] = df_filled["salary"].clip(lower=0, upper=200_000)

# --- 6. Encode Categorical Variables ---
# Label encoding
df_filled["dept_code"] = df_filled["department"].astype("category").cat.codes
print("\nDepartment encoding:")
print(df_filled[["department", "dept_code"]])

# One-hot encoding (preferred for non-ordinal categories)
df_encoded = pd.get_dummies(df_filled, columns=["department"], prefix="dept")
print("\nOne-hot encoded columns:", [c for c in df_encoded.columns if c.startswith("dept")])

# --- 7. Feature Engineering ---
df_filled["salary_per_year_exp"] = df_filled["salary"] / (df_filled["experience"] + 1)
df_filled["is_senior"]           = (df_filled["experience"] >= 10).astype(int)
df_filled["log_salary"]          = np.log1p(df_filled["salary"])

print("\nNew features:")
print(df_filled[["salary", "experience", "salary_per_year_exp", "is_senior"]].head())

# --- 8. Final Clean Dataset for ML ---
feature_cols = ["age", "salary", "experience", "is_senior", "dept_code"]
target_col   = "hired"

X = df_filled[feature_cols].values
y = df_filled[target_col].values

print(f"\nFinal X shape: {X.shape}")
print(f"Final y shape: {y.shape}")
print(f"Class balance: {y.mean():.2f} (fraction positive)")
