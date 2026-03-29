from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/"
    "smsspamcollection.zip"
)

RAW_ARCHIVE_PATH = PROJECT_DIR / "smsspamcollection.zip"
RAW_DATA_PATH = PROJECT_DIR / "SMSSpamCollection"
FULL_DATASET_PATH = PROJECT_DIR / "sms_spam_dataset.csv"
TOY_DATASET_PATH = PROJECT_DIR / "sample_sms_messages.csv"
CLEANED_TOY_DATASET_PATH = PROJECT_DIR / "cleaned_sample_sms_messages.csv"
VECTORIZER_PATH = PROJECT_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = PROJECT_DIR / "naive_bayes_model.pkl"
METRICS_PATH = PROJECT_DIR / "model_metrics.json"
CONFUSION_MATRIX_PATH = PROJECT_DIR / "confusion_matrix.png"

LABEL_NAMES = {0: "Ham", 1: "Spam"}


def ensure_stopwords() -> set[str]:
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


def clean_text(text: str, stop_words: set[str] | None = None) -> str:
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    stop_words = stop_words or ensure_stopwords()

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    cleaned_tokens = [token for token in text.split() if token not in stop_words]
    return " ".join(cleaned_tokens).strip()


def download_dataset_archive() -> Path:
    if RAW_ARCHIVE_PATH.exists():
        return RAW_ARCHIVE_PATH

    urlretrieve(DATASET_URL, RAW_ARCHIVE_PATH)
    return RAW_ARCHIVE_PATH


def extract_raw_dataset() -> Path:
    if RAW_DATA_PATH.exists():
        return RAW_DATA_PATH

    archive_path = download_dataset_archive()
    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(PROJECT_DIR)

    return RAW_DATA_PATH


def prepare_full_dataset() -> pd.DataFrame:
    if FULL_DATASET_PATH.exists():
        return pd.read_csv(FULL_DATASET_PATH)

    raw_path = extract_raw_dataset()
    dataset = pd.read_csv(
        raw_path,
        sep="\t",
        header=None,
        names=["LabelText", "Message"],
        encoding="latin-1",
    )
    dataset.insert(0, "Index", range(len(dataset)))
    dataset["SpamLabel"] = dataset["LabelText"].map({"ham": 0, "spam": 1})
    dataset = dataset[["Index", "Message", "SpamLabel", "LabelText"]]
    dataset.to_csv(FULL_DATASET_PATH, index=False)
    return dataset


def create_toy_sample(
    dataset: pd.DataFrame,
    sample_size: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    toy_dataset, _ = train_test_split(
        dataset,
        train_size=sample_size,
        stratify=dataset["SpamLabel"],
        random_state=random_state,
    )
    toy_dataset = toy_dataset.sort_values("Index").reset_index(drop=True)
    toy_dataset.to_csv(TOY_DATASET_PATH, index=False)
    return toy_dataset


def clean_dataframe(dataframe: pd.DataFrame, text_column: str = "Message") -> pd.DataFrame:
    cleaned = dataframe.copy()
    cleaned = cleaned.dropna(subset=[text_column]).reset_index(drop=True)
    stop_words = ensure_stopwords()
    cleaned["CleanedMessage"] = cleaned[text_column].astype(str).apply(
        lambda text: clean_text(text, stop_words)
    )
    cleaned = cleaned[cleaned["CleanedMessage"] != ""].reset_index(drop=True)
    return cleaned


def prepare_project_files(
    sample_size: int = 100,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    full_dataset = prepare_full_dataset()
    toy_dataset = create_toy_sample(
        full_dataset,
        sample_size=sample_size,
        random_state=random_state,
    )
    cleaned_toy_dataset = clean_dataframe(toy_dataset)
    cleaned_toy_dataset.to_csv(CLEANED_TOY_DATASET_PATH, index=False)

    return {
        "full_dataset": full_dataset,
        "toy_dataset": toy_dataset,
        "cleaned_toy_dataset": cleaned_toy_dataset,
    }


def train_and_evaluate(
    cleaned_dataset: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> dict[str, Any]:
    x = cleaned_dataset["CleanedMessage"]
    y = cleaned_dataset["SpamLabel"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.95)
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(x_train_tfidf, y_train)
    y_pred = model.predict(x_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        output_dict=True,
        zero_division=0,
    )

    metrics_df = pd.DataFrame(
        [
            {
                "Accuracy": round(accuracy, 4),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-Score": round(f1, 4),
                "Training Samples": int(len(x_train)),
                "Testing Samples": int(len(x_test)),
            }
        ]
    )

    conf_matrix = confusion_matrix(y_test, y_pred)
    confusion_matrix_df = pd.DataFrame(
        conf_matrix,
        index=["Actual Ham", "Actual Spam"],
        columns=["Predicted Ham", "Predicted Spam"],
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("SMS Spam Detection Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()

    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(model, model_path)

    metrics_payload = {
        "dataset_url": DATASET_URL,
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "training_samples": int(len(x_train)),
        "testing_samples": int(len(x_test)),
        "classification_report": report,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    test_examples_df = pd.DataFrame(
        {
            "Message": x_test.reset_index(drop=True),
            "Actual Label": y_test.reset_index(drop=True).map(LABEL_NAMES),
            "Predicted Label": pd.Series(y_pred).map(LABEL_NAMES),
        }
    )

    return {
        "metrics_df": metrics_df,
        "confusion_matrix_df": confusion_matrix_df,
        "test_examples_df": test_examples_df,
        "metrics_payload": metrics_payload,
        "x_train": x_train.reset_index(drop=True),
        "x_test": x_test.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "vectorizer": vectorizer,
        "model": model,
    }


def load_artifacts(
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> tuple[MultinomialNB, TfidfVectorizer]:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_message(
    message: str,
    model: MultinomialNB | None = None,
    vectorizer: TfidfVectorizer | None = None,
) -> dict[str, Any]:
    if model is None or vectorizer is None:
        model, vectorizer = load_artifacts()

    cleaned_message = clean_text(message)
    feature_vector = vectorizer.transform([cleaned_message])
    predicted_label = int(model.predict(feature_vector)[0])
    probabilities = model.predict_proba(feature_vector)[0]
    confidence = float(probabilities[predicted_label])

    return {
        "original_message": message,
        "cleaned_message": cleaned_message,
        "predicted_label": predicted_label,
        "predicted_name": LABEL_NAMES[predicted_label],
        "confidence": round(confidence, 4),
    }
