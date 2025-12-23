import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter


def load_country_data(csv_path: str):
    df = pd.read_csv(csv_path)
    usernames = []
    labels = []

    country_mapping = {
        'Indian': 0,
        'Arab': 1,
        'Slav': 2,
        'Usa': 3
    }

    for col in ['Indian', 'Arab', 'Slav', 'Usa']:
        if col in df.columns:
            users = df[col].dropna().astype(str).tolist()
            usernames.extend(users)
            labels.extend([country_mapping[col]] * len(users))

    return usernames, labels


def main():
    print("=" * 60)
    print("BASELINE: BAG OF WORDS + DECISION TREE")
    print("=" * 60)

    usernames, labels = load_country_data('dataset/usernames.csv')

    print(f"\nTotal samples: {len(usernames)}")

    # Split 70/20/10
    X_train, X_temp, y_train, y_temp = train_test_split(
        usernames, labels, test_size=0.30, random_state=42, stratify=labels
    )
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=0.333, random_state=42, stratify=y_temp
    )

    print(f"\nSplit: Train {len(X_train)} | Test {len(X_test)} | Val {len(X_val)}")

    # Character-level BoW (n-grams 1-3)
    print("\nCreating character n-gram features...")
    vectorizer = CountVectorizer(
        analyzer='char',
        ngram_range=(1, 3),
        lowercase=True,
        max_features=5000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    X_val_vec = vectorizer.transform(X_val)

    print(f"Feature dimensions: {X_train_vec.shape[1]}")

    # Train Decision Tree
    print("\nTraining Decision Tree...")
    clf = DecisionTreeClassifier(random_state=42, max_depth=20)
    clf.fit(X_train_vec, y_train)

    # Evaluate
    train_pred = clf.predict(X_train_vec)
    test_pred = clf.predict(X_test_vec)
    val_pred = clf.predict(X_val_vec)

    train_acc = accuracy_score(y_train, train_pred) * 100
    test_acc = accuracy_score(y_test, test_pred) * 100
    val_acc = accuracy_score(y_val, val_pred) * 100

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nTrain Accuracy: {train_acc:.2f}%")
    print(f"Test Accuracy:  {test_acc:.2f}%")
    print(f"Val Accuracy:   {val_acc:.2f}%")

    # Per-class accuracy
    country_names = ['Indian', 'Arab', 'Slav', 'Usa']
    print(f"\nTest set per-class accuracy:")
    for i, country in enumerate(country_names):
        mask = np.array(y_test) == i
        if mask.sum() > 0:
            class_acc = accuracy_score(np.array(y_test)[mask], np.array(test_pred)[mask]) * 100
            print(f"  {country}: {class_acc:.2f}%")

    print("\nBaseline complete.")


if __name__ == '__main__':
    main()