from preprocessing import clean_text
import pandas as pd
import re
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------
# 1. Load dataset
# ----------------------------------

df = pd.read_csv(
    "train.txt",
    sep=";",
    header=None,
    names=["text", "emotion"]
)

df.dropna(inplace=True)

print("Dataset shape:", df.shape)
print("\nEmotion distribution:")
print(df["emotion"].value_counts())


# ----------------------------------
# 3. Train-test split
# ----------------------------------

X = df["text"]
y = df["emotion"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------
# 4. Build TF-IDF + Logistic Regression
# ----------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            preprocessor=clean_text,
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# ----------------------------------
# 5. Train model
# ----------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

# ----------------------------------
# 6. Evaluate model
# ----------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ----------------------------------
# 7. Save trained model
# ----------------------------------

joblib.dump(model, "emotion_model.pkl")

print("\nModel saved successfully!")

# ----------------------------------
# 8. Save evaluation metrics
# ----------------------------------

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

metrics = {
    "accuracy": accuracy,
    "classification_report": report,
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist(),
    "classes": model.classes_.tolist()
}

with open("metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved successfully!")
