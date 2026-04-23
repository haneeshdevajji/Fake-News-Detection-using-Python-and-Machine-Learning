#!/usr/bin/env python3
"""Fake news detection system with advanced text preprocessing and model tuning."""

import argparse
import joblib
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

try:
    import nltk
    from nltk.stem import WordNetLemmatizer
except ImportError:
    nltk = None
    WordNetLemmatizer = None

RANDOM_STATE = 42
LOGGING_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
MODEL_FILE = "best_fake_news_model.joblib"
MODEL_VERSION = 2
MIN_PREDICTION_TOKENS = 12

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b\S+@\S+\b")
DATELINE_PATTERN = re.compile(
    r"^\s*(?:[A-Z][A-Za-z.\-]+\s+){0,4}\((?:Reuters|Associated Press|AP|AFP)\)\s*[-:]\s*",
    re.IGNORECASE,
)
ARTIFACT_PATTERNS = [
    re.compile(r"\bfeatured image\b", re.IGNORECASE),
    re.compile(r"\bimage via\b", re.IGNORECASE),
    re.compile(r"\bimage by\b", re.IGNORECASE),
    re.compile(r"\bread more\b", re.IGNORECASE),
    re.compile(r"\bsource link\b", re.IGNORECASE),
    re.compile(r"\bshare this\b", re.IGNORECASE),
    re.compile(r"\bclick here\b", re.IGNORECASE),
    re.compile(r"\bwatch(?: live)?\b", re.IGNORECASE),
    re.compile(r"\bvideo\b", re.IGNORECASE),
    re.compile(r"\breuters\b", re.IGNORECASE),
    re.compile(r"\bgetty\b", re.IGNORECASE),
]


def ensure_nltk_resources() -> None:
    """Download NLTK resources if needed for optional lemmatization."""
    if nltk is None:
        return

    resources = ["stopwords", "wordnet", "omw-1.4"]
    for resource in resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource)


def load_dataset(
    fake_filepath: Optional[str] = None,
    true_filepath: Optional[str] = None,
    single_filepath: Optional[str] = None,
    text_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load a fake/true dataset, supporting either one combined CSV or separate files."""
    if single_filepath:
        df = pd.read_csv(single_filepath)
        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError("Single CSV must contain 'text' and 'label' columns.")
        df = df[["text", "label"]].dropna(subset=["text", "label"]).reset_index(drop=True)
        logging.info("Dataset size before duplicate removal: %d", len(df))
        df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
        logging.info("Dataset size after duplicate removal: %d", len(df))
        return df

    if not fake_filepath or not true_filepath:
        raise ValueError("Both fake_filepath and true_filepath must be provided when using separate datasets.")

    fake_df = pd.read_csv(fake_filepath)
    true_df = pd.read_csv(true_filepath)

    def combine_text(data: pd.DataFrame) -> pd.Series:
        if text_columns:
            columns = [c for c in text_columns if c in data.columns]
            if not columns:
                raise ValueError("None of the provided text_columns exist in the dataset.")
            return data[columns].fillna("").agg(" ".join, axis=1)
        if "title" in data.columns and "text" in data.columns:
            return data["title"].fillna("") + " " + data["text"].fillna("")
        if "text" in data.columns:
            return data["text"].fillna("")
        raise ValueError("Dataset must contain a 'text' column or both 'title' and 'text' columns.")

    fake_texts = combine_text(fake_df)
    true_texts = combine_text(true_df)

    df = pd.DataFrame(
        {
            "text": pd.concat([fake_texts, true_texts], ignore_index=True),
            "label": ["fake"] * len(fake_texts) + ["true"] * len(true_texts),
        }
    )
    logging.info("Dataset size before duplicate removal: %d", len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logging.info("Dataset size after duplicate removal: %d", len(df))
    return df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def normalize_text(text: str, lemmatize: bool = False) -> str:
    """Lowercase, remove punctuation, strip stopwords, and optionally lemmatize the text."""
    if not isinstance(text, str):
        text = str(text)

    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = DATELINE_PATTERN.sub(" ", text)
    for pattern in ARTIFACT_PATTERNS:
        text = pattern.sub(" ", text)

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = re.findall(r"\b[a-z0-9]{2,}\b", text)
    stopwords = set(ENGLISH_STOP_WORDS)
    tokens = [token for token in tokens if token not in stopwords]

    if lemmatize and WordNetLemmatizer is not None:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(token) for token in tokens]

    return " ".join(tokens)


def preprocess_series(text_series: pd.Series, lemmatize: bool = False) -> pd.Series:
    """Apply text normalization to a pandas Series."""
    return text_series.fillna("").astype(str).map(lambda x: normalize_text(x, lemmatize=lemmatize))


def build_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Construct a TF-IDF + classifier pipeline with consistent vectorizer settings."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.7,
        min_df=5,
        stop_words="english",
        lowercase=False,
        sublinear_tf=True,
        norm="l2",
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def get_model_grid() -> List[Tuple[str, Pipeline, Dict[str, List[float]]]]:
    """Return the model pipelines and hyperparameter grids for tuning."""
    return [
        (
            "Logistic Regression",
            build_pipeline(LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
            {"clf__C": [0.1, 1.0, 5.0, 10.0]},
        ),
        (
            "Linear SVM",
            build_pipeline(LinearSVC(class_weight="balanced", max_iter=10000, random_state=RANDOM_STATE)),
            {"clf__C": [0.01, 0.1, 1.0, 5.0]},
        ),
        (
            "Naive Bayes",
            build_pipeline(MultinomialNB()),
            {"clf__alpha": [0.1, 0.5, 1.0]},
        ),
    ]


def run_grid_search(
    pipeline: Pipeline,
    param_grid: Dict[str, List[float]],
    X_train: pd.Series,
    y_train: pd.Series,
) -> GridSearchCV:
    """Train a single model pipeline with GridSearchCV."""
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    return grid


def evaluate_model(model: BaseEstimator, X_test: pd.Series, y_test: pd.Series, labels: List[str]) -> Dict[str, object]:
    """Compute evaluation metrics and return a summary dictionary."""
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, labels=labels)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    balanced = (precision + recall) / 2.0

    return {
        "report": report,
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "balanced_score": balanced,
        "predictions": y_pred,
    }


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str) -> None:
    """Plot a confusion matrix with seaborn heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.show()


def select_best_model(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Choose the best model based on balanced precision and recall."""
    return max(results, key=lambda item: (item["balanced_score"], item["precision"], item["recall"]))


def save_model(model: Pipeline, lemmatize: bool, path: str = MODEL_FILE) -> None:
    """Save the trained pipeline and preprocessing metadata."""
    joblib.dump(
        {
            "pipeline": model,
            "lemmatize": lemmatize,
            "model_version": MODEL_VERSION,
        },
        path,
    )


def load_model(path: str = MODEL_FILE) -> Optional[Dict[str, object]]:
    """Load a persisted model pipeline and metadata."""
    if not os.path.exists(path):
        return None

    payload = joblib.load(path)
    if payload.get("model_version") != MODEL_VERSION:
        logging.info("Saved model is outdated. Retraining with updated preprocessing.")
        return None
    return payload


def predict_text(model: Pipeline, text: str, lemmatize: bool = False) -> str:
    """Preprocess a news article and predict Fake or Real."""
    cleaned = normalize_text(text, lemmatize=lemmatize)
    token_count = len(cleaned.split())
    if token_count < MIN_PREDICTION_TOKENS:
        logging.warning(
            "Prediction text is short (%d tokens). Full article paragraphs are more reliable than headlines.",
            token_count,
        )
    prediction = model.predict([cleaned])[0]
    return "Fake News" if prediction == "fake" else "Real News"


def prompt_for_article() -> Optional[str]:
    """Prompt the user for news text in interactive mode."""
    print("\nEnter a news article for prediction (press Enter to exit):")
    article = input("> ").strip()
    return article if article else None


def print_evaluation_summary(name: str, metrics: Dict[str, object]) -> None:
    """Print a readable metrics block for a model."""
    print(f"\n=== {name} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print(f"Balanced : {metrics['balanced_score']:.4f}\n")
    print(metrics["report"])


def train_and_select_model(args: argparse.Namespace) -> Tuple[Dict[str, object], List[str]]:
    """Train candidate models, compare them, and persist the best one."""
    if args.lemmatize:
        ensure_nltk_resources()
        if WordNetLemmatizer is None:
            raise ImportError("NLTK is required for lemmatization. Install it with 'pip install nltk'.")

    logging.info("Loading data...")
    data = load_dataset(
        fake_filepath=args.fake_file,
        true_filepath=args.true_file,
        single_filepath=args.single_file,
        text_columns=["title", "text"],
    )

    X = data["text"].fillna("").astype(str)
    y = data["label"]
    labels = sorted(y.unique().tolist())

    logging.info("Splitting dataset with stratified train/test split...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    logging.info("Preprocessing training and test text...")
    X_train = preprocess_series(X_train_raw, lemmatize=args.lemmatize)
    X_test = preprocess_series(X_test_raw, lemmatize=args.lemmatize)

    model_definitions = get_model_grid()
    evaluation_results = []

    for name, pipeline, grid_params in model_definitions:
        logging.info("Training and tuning model: %s", name)
        search = run_grid_search(pipeline, grid_params, X_train, y_train)
        logging.info("Best hyperparameters for %s: %s", name, search.best_params_)

        summary = evaluate_model(search.best_estimator_, X_test, y_test, labels=labels)
        print_evaluation_summary(name, summary)
        evaluation_results.append(
            {
                "name": name,
                "best_estimator": search.best_estimator_,
                "best_params": search.best_params_,
                "accuracy": summary["accuracy"],
                "precision": summary["precision"],
                "recall": summary["recall"],
                "f1_score": summary["f1_score"],
                "balanced_score": summary["balanced_score"],
                "confusion_matrix": summary["confusion_matrix"],
                "report": summary["report"],
            }
        )

    best_model_info = select_best_model(evaluation_results)
    save_model(best_model_info["best_estimator"], args.lemmatize)
    logging.info("Saved best model to %s", MODEL_FILE)
    return best_model_info, labels


def load_or_train_model(args: argparse.Namespace) -> Dict[str, object]:
    """Reuse a saved model when available, otherwise train a new one."""
    model_payload = load_model()
    if model_payload is not None:
        logging.info("Loaded saved model from %s", MODEL_FILE)
        return model_payload

    logging.info("Saved model not found. Training a new model for prediction...")
    best_model_info, _ = train_and_select_model(args)
    return {"pipeline": best_model_info["best_estimator"], "lemmatize": args.lemmatize}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fake News Detection System")
    parser.add_argument("--fake-file", default="data/Fake.csv", help="Path to fake news CSV file")
    parser.add_argument("--true-file", default="data/True.csv", help="Path to true news CSV file")
    parser.add_argument("--single-file", help="Optional single CSV file with text and label columns")
    parser.add_argument("--predict", help="Predict a single news article from the terminal")
    parser.add_argument("--interactive", action="store_true", help="Prompt for news text interactively")
    parser.add_argument("--lemmatize", action="store_true", help="Apply optional lemmatization during preprocessing")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data to reserve for testing")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="Random seed for reproducibility")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format=LOGGING_FORMAT)
    args = parse_arguments()

    if args.predict:
        model_payload = load_or_train_model(args)
        prediction = predict_text(model_payload["pipeline"], args.predict, lemmatize=model_payload["lemmatize"])
        print(f"Prediction: {prediction}")
        return

    best_model_info, labels = train_and_select_model(args)
    logging.info(
        "Selected best model: %s with balanced score %.4f",
        best_model_info["name"],
        best_model_info["balanced_score"],
    )
    print("\n=== BEST MODEL SUMMARY ===")
    print(f"Best model: {best_model_info['name']}")
    print(f"Best params: {best_model_info['best_params']}")
    print(f"Accuracy : {best_model_info['accuracy']:.4f}")
    print(f"Precision: {best_model_info['precision']:.4f}")
    print(f"Recall   : {best_model_info['recall']:.4f}")
    print(f"F1-score : {best_model_info['f1_score']:.4f}")
    print(f"Balanced : {best_model_info['balanced_score']:.4f}\n")
    print(best_model_info["report"])

    plot_confusion_matrix(
        best_model_info["confusion_matrix"],
        labels=labels,
        title=f"Confusion Matrix - {best_model_info['name']}",
    )

    if args.interactive or not args.predict:
        model_payload = load_model()
        if model_payload is None:
            raise FileNotFoundError(f"Trained model file not found: {MODEL_FILE}")

        while True:
            article = prompt_for_article()
            if article is None:
                print("Exiting interactive prediction.")
                return
            prediction = predict_text(model_payload["pipeline"], article, lemmatize=model_payload["lemmatize"])
            print(f"Prediction: {prediction}\n")


if __name__ == "__main__":
    main()
