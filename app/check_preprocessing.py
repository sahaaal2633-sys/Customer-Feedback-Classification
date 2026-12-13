
import pandas as pd

from predictor import (
    load_model_artifacts,
    preprocess_text
)

# Load saved model configuration
model, vectorizer, thresholds, config = load_model_artifacts()

# Load cleaned dataset
DATA_PATH = "../cleaned_data/processed_app_reviews.csv"

df = pd.read_csv(DATA_PATH)

# Check required columns
required_columns = [
    "review_text",
    "cleaned_review_text"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Reprocess original reviews
df["app_cleaned_text"] = (
    df["review_text"]
    .fillna("")
    .apply(preprocess_text)
)

# Compare both preprocessing results
df["match"] = (
    df["app_cleaned_text"]
    == df["cleaned_review_text"].fillna("")
)

mismatches = (~df["match"]).sum()

print("Total reviews:", len(df))
print("Matching reviews:", df["match"].sum())
print("Mismatches:", mismatches)

# Display examples if differences exist
if mismatches > 0:
    print("\nExamples of mismatches:")

    display_columns = [
        "review_text",
        "cleaned_review_text",
        "app_cleaned_text"
    ]

    print(df.loc[~df["match"], display_columns].head(10))
else:
    print("\nSUCCESS: All preprocessing results match!")
