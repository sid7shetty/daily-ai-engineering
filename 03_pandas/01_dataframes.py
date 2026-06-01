# ============================================================
# 01 - Pandas DataFrames for ML/AI
# ============================================================
import pandas as pd
import numpy as np

np.random.seed(42)

# --- 1. Creating DataFrames ---
data = {
    "age":        [23, 45, 31, 52, 28],
    "salary":     [35000, 80000, 55000, 95000, 42000],
    "experience": [1, 12, 5, 20, 3],
    "degree":     ["BSc", "PhD", "MSc", "PhD", "BSc"],
    "hired":      [0, 1, 1, 1, 0],
}
df = pd.DataFrame(data)
print(df)
print("\nShape:", df.shape)   # (5, 5)

# --- 2. Inspection ---
print(df.head(3))          # first 3 rows
print(df.info())           # dtypes, nulls
print(df.describe())       # statistics

# --- 3. Selecting Columns & Rows ---
print(df["age"])               # single column → Series
print(df[["age", "salary"]])   # multiple columns → DataFrame

# By label (index)
print(df.loc[0])               # first row
print(df.loc[1:3, "age":"degree"])  # rows 1-3, cols age to degree

# By integer position
print(df.iloc[0])              # first row
print(df.iloc[:3, :2])         # first 3 rows, first 2 cols

# --- 4. Filtering Rows (like boolean indexing in numpy) ---
seniors      = df[df["experience"] > 5]
phd_hired    = df[(df["degree"] == "PhD") & (df["hired"] == 1)]
high_earners = df[df["salary"] > df["salary"].median()]

print("\nSeniors:\n", seniors)
print("\nPhD + Hired:\n", phd_hired)

# --- 5. Adding & Dropping Columns ---
df["salary_k"]  = df["salary"] / 1000           # new feature in thousands
df["senior"]    = (df["experience"] >= 10).astype(int)  # binary feature

df = df.drop(columns=["salary_k"])    # remove a column
print(df.head())

# --- 6. Sorting ---
df_sorted = df.sort_values("salary", ascending=False)
print("\nSorted by salary:\n", df_sorted)

# --- 7. Applying Functions ---
# Apply to a column
df["age_group"] = df["age"].apply(lambda x: "young" if x < 35 else "senior")

# Apply row-wise
df["score"] = df.apply(lambda row: row["experience"] * 2 + row["salary"] / 10000, axis=1)

print(df[["age", "age_group", "score"]].head())

# --- 8. Loading Real Data ---
# Typical in real projects:
# df = pd.read_csv("data.csv")
# df = pd.read_json("data.json")
# df = pd.read_excel("data.xlsx")

# Simulate loading from a CSV string
from io import StringIO
csv_data = """name,score,label
Alice,0.9,1
Bob,0.4,0
Charlie,0.75,1"""

df_csv = pd.read_csv(StringIO(csv_data))
print("\nLoaded CSV:\n", df_csv)

# --- 9. Saving Data ---
# df.to_csv("cleaned_data.csv", index=False)
# df.to_parquet("data.parquet")   # faster for large datasets
