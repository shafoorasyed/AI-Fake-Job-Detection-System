
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

print("Loading dataset...")

# Read dataset
data = pd.read_csv("dataset/jobs.csv")

# Select useful text columns
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Handle missing values
data[text_columns] = data[text_columns].fillna("")

# Combine job information into one text column
data["combined_text"] = data[text_columns].astype(str).agg(" ".join, axis=1)

# Convert labels into numbers
# f = 0 (Legitimate)
# t = 1 (Fraudulent)
X = data["combined_text"]
y = data["fraudulent"].map({"f": 0, "t": 1})

print("Dataset prepared successfully!")

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train the model
print("\nTraining machine learning model...")
model.fit(X_train, y_train)

print("Model training completed!")

# Test the model
predictions = model.predict(X_test)

print("\nMODEL EVALUATION")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save the trained model
joblib.dump(model, "model/fake_job_model.pkl")

print("\nModel saved successfully!")
