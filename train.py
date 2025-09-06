# train.py
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# -------- text preprocessor for TF-IDF --------
def simple_preprocessor(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)                # remove urls
    text = re.sub(r'[^a-z0-9\s]', ' ', text)            # keep alphanumerics
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------- load dataset (update path if needed) --------
df = pd.read_csv("data/multilingual_mobile_app_reviews_2025.csv")

print("Loaded", df.shape, "rows")

# Basic cleaning / ensure columns exist
df["review_text"] = df.get("review_text", "").fillna("").astype(str)
df["num_helpful_votes"] = pd.to_numeric(df.get("num_helpful_votes", 0)).fillna(0)
# if user_age has NaN, fill with median
if "user_age" in df.columns:
    df["user_age"] = pd.to_numeric(df["user_age"], errors="coerce")
    df["user_age"] = df["user_age"].fillna(df["user_age"].median() if df["user_age"].notna().any() else 0)
else:
    df["user_age"] = 0

# Create binary label: positive if rating >= 3 else negative
df["rating"] = pd.to_numeric(df.get("rating", 0), errors="coerce").fillna(0)
df["label"] = (df["rating"] >= 3).astype(int)

# Features & target
X = df[["review_text", "num_helpful_votes", "user_age"]]
y = df["label"]

# -------- Pipelines --------
text_vectorizer = TfidfVectorizer(preprocessor=simple_preprocessor,
                                  max_features=5000,
                                  ngram_range=(1,2),
                                  stop_words='english')

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("text", text_vectorizer, "review_text"),
        ("num", num_pipeline, ["num_helpful_votes", "user_age"])
    ],
    remainder="drop"
)

clf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# -------- Train / Evaluate --------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
clf_pipeline.fit(X_train, y_train)

y_pred = clf_pipeline.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# -------- Save pipeline --------
joblib.dump(clf_pipeline, "review_pipeline.pkl")
print("\nSaved pipeline to review_pipeline.pkl")
