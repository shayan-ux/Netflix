import argparse
import csv
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def load_reviews(path):
    reviews = {}
    conflicting = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"content", "score"}.issubset(rows.fieldnames or []):
            raise ValueError("CSV must contain content and score columns.")
        for row in rows:
            text = " ".join((row["content"] or "").casefold().split())
            score = (row["score"] or "").strip()
            if text and score in {"1", "2", "3", "4", "5"}:
                rating = int(score)
                previous = reviews.setdefault(text, rating)
                if rating != previous:
                    conflicting.add(text)
    for text in conflicting:
        del reviews[text]
    return list(reviews), list(reviews.values())


def main():
    parser = argparse.ArgumentParser(description="Evaluate Netflix review rating baselines.")
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    reviews, ratings = load_reviews(args.csv_path)
    train_text, test_text, train_y, test_y = train_test_split(
        reviews, ratings, test_size=0.2, random_state=42, stratify=ratings
    )
    print(f"Unique labeled reviews: {len(reviews):,} | Test: {len(test_y):,}")
    models = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "TF-IDF + logistic regression": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
    }
    for name, model in models.items():
        predicted = model.fit(train_text, train_y).predict(test_text)
        print(f"\n{name}")
        print(f"Accuracy: {accuracy_score(test_y, predicted):.4f}")
        print(f"Macro F1: {f1_score(test_y, predicted, average='macro'):.4f}")
        print(classification_report(test_y, predicted, labels=[1, 2, 3, 4, 5], zero_division=0))


if __name__ == "__main__":
    main()
