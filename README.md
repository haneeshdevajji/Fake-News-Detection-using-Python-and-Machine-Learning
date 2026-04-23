# Fake News Detection

A TF-IDF based fake news classification project that compares Logistic Regression, Linear SVM, and Naive Bayes with `Pipeline` and `GridSearchCV`.

## Overview

This project trains multiple text classification models on `Fake.csv` and `True.csv`, evaluates them on a holdout split, and saves the best-performing model for later predictions.

The latest version focuses on more realistic behavior:

- duplicate articles are removed before training
- train/test split happens before text transformation
- TF-IDF stays inside the sklearn pipeline to avoid leakage
- common source artifacts such as `Reuters`, `featured image`, `video`, URLs, and wire-style datelines are stripped during preprocessing
- saved models are version-checked so outdated models retrain automatically

## Features

- text normalization with lowercasing, punctuation cleanup, stopword removal, and optional lemmatization
- duplicate removal with dataset size logging before and after cleanup
- model comparison across Logistic Regression, Linear SVM, and Multinomial Naive Bayes
- hyperparameter tuning with `GridSearchCV`
- evaluation with accuracy, precision, recall, F1-score, classification report, and confusion matrix
- reusable prediction mode through `--predict`
- interactive prediction prompt after training when no `--predict` value is supplied

## Project Structure

```text
Fake News Detection/
|-- data/
|   |-- Fake.csv
|   `-- True.csv
|-- fake_news_detection.py
|-- best_fake_news_model.joblib
|-- requirements.txt
`-- README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Train, compare, and save the best model:

```bash
python fake_news_detection.py
```

Predict from a saved model:

```bash
python fake_news_detection.py --predict "Paste a news article here"
```

Use the project virtual environment on Windows:

```powershell
& '.\.venv\Scripts\python.exe' '.\fake_news_detection.py' --predict "Paste a news article here"
```

## Arguments

- `--fake-file`: path to fake news CSV, default `data/Fake.csv`
- `--true-file`: path to true news CSV, default `data/True.csv`
- `--single-file`: optional combined CSV with `text` and `label`
- `--predict`: run a one-off prediction using the saved model
- `--interactive`: keep prompting for input after training
- `--lemmatize`: enable NLTK lemmatization
- `--test-size`: test split ratio, default `0.2`
- `--random-state`: reproducible random seed

## Pipeline

1. Load `Fake.csv` and `True.csv`
2. Merge title and article text when available
3. Remove duplicate rows based on `text`
4. Split into train and test sets with stratification
5. Apply the same preprocessing logic to both training data and prediction inputs
6. Train candidate models with TF-IDF inside a sklearn pipeline
7. Evaluate each model and select the best one using balanced precision and recall
8. Save the best model to `best_fake_news_model.joblib`

## Latest Holdout Results

These metrics come from the latest retraining run on the included dataset after preprocessing improvements:

| Model | Accuracy | Precision | Recall | F1-score | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9895 | 0.9899 | 0.9891 | 0.9894 | 0.9895 |
| Linear SVM | 0.9917 | 0.9919 | 0.9913 | 0.9916 | 0.9916 |
| Naive Bayes | 0.9591 | 0.9583 | 0.9595 | 0.9588 | 0.9589 |

Best model from that run: `Linear SVM`

## Notes on Predictions

- Full article paragraphs are more reliable than short headlines.
- This model is a text classifier, not a fact-checking system.
- Predictions can still be biased by the style and time period of the training dataset.
- If preprocessing changes in code, older saved models are treated as outdated and retrained automatically.

## Limitations

- The dataset is heavily political and source-specific, so generalization to unseen news domains is limited.
- High holdout accuracy does not guarantee strong real-world performance.
- Short or context-poor inputs can produce unstable predictions.

## Future Improvements

- add calibrated confidence scores for predictions
- support probability-style output where the classifier allows it
- evaluate on a truly external validation set
- add automated tests for preprocessing and model loading behavior
