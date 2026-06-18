import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("fake_news_text/data/fake_and_real_news.csv")

# Convert labels
data["label"] = data["label"].map({"Fake": 0, "Real": 1})

# Shuffle data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

data["Text"] = data["Text"].apply(clean_text)

# Features and labels
X = data["Text"]
y = data["label"]

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# SAVE MODEL (VERY IMPORTANT)
with open("fake_news_text/model/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("fake_news_text/model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved successfully")
