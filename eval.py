"""Evaluate a trained landmark classifier without retraining it.

Usage:
    python eval.py                              # hold-out split of data/landmarks.csv
    python eval.py --data data/landmarks.csv    # same, explicit
    python eval.py --data data/session2.csv --no-split
        # evaluate on every row of a separate session file (honest check:
        # these rows were not used to train the model)

The model is the joblib bundle saved by train_landmarks.py
(models/landmark_model.joblib by default): {"model": ..., "feature_size": 63,
"labels": [...]}. Prints accuracy, a classification report and a confusion
matrix (rows = true label, columns = predicted label).

Warning, same as in train_landmarks.py: frames recorded in one burst are
very similar to each other, so a hold-out split of the training file tends
to be optimistic. The real test is the live webcam demo (main.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import DATA_PATH, MODEL_PATH
from hand_features import FEATURE_SIZE


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a landmarks CSV (label,f0..f62), skipping malformed rows."""
    features, labels = [], []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader, None)
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != FEATURE_SIZE + 1:
                print(
                    f"Linha {line_number} ignorada: {len(row)} colunas "
                    f"(esperado {FEATURE_SIZE + 1})"
                )
                continue
            labels.append(row[0])
            features.append([float(v) for v in row[1:]])
    return np.array(features, dtype=np.float32), np.array(labels)


def main() -> int:
    parser = argparse.ArgumentParser(description="Avalia o classificador treinado.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH,
                        help="Modelo joblib (padrao: models/landmark_model.joblib)")
    parser.add_argument("--data", nargs="+", type=Path, default=[DATA_PATH],
                        help="CSVs de landmarks (padrao: data/landmarks.csv)")
    parser.add_argument("--no-split", action="store_true",
                        help="Avalia em todas as linhas, sem separar hold-out")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fracao do hold-out quando --no-split nao e usado (padrao: 0.2)")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Seed do hold-out, igual a train_landmarks.py (padrao: 42)")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Modelo nao encontrado: {args.model}. Rode antes train_landmarks.py")
        return 1

    bundle = joblib.load(args.model)
    if bundle.get("feature_size") != FEATURE_SIZE:
        print("Modelo incompativel com hand_features.py (feature_size diferente).")
        return 1
    model = bundle["model"]
    classes = [str(c) for c in bundle.get("labels", model.classes_)]

    parts_X, parts_y = [], []
    for path in args.data:
        if not path.exists():
            print(f"Arquivo nao encontrado: {path}")
            return 1
        X_part, y_part = load_dataset(path)
        print(f"{path}: {len(y_part)} exemplos")
        parts_X.append(X_part)
        parts_y.append(y_part)
    X = np.concatenate(parts_X)
    y = np.concatenate(parts_y)
    if len(y) == 0:
        print("Os CSVs estao vazios.")
        return 1

    known = np.isin(y, classes)
    if not known.all():
        print(f"Ignorando {int((~known).sum())} linhas com letras fora do modelo: "
              f"{sorted(set(y[~known].tolist()))}")
        X, y = X[known], y[known]

    if args.no_split:
        X_eval, y_eval = X, y
        print(f"\nAvaliando em todos os {len(y_eval)} exemplos (sem hold-out).")
    else:
        X_eval, _, y_eval, _ = train_test_split(
            X, y, test_size=args.test_size,
            random_state=args.random_state, stratify=y,
        )
        print(f"\nAvaliando no hold-out: {len(y_eval)} de {len(y)} exemplos "
              f"(test_size={args.test_size}, seed={args.random_state}).")

    predictions = model.predict(X_eval)
    print(f"\nAcuracia: {accuracy_score(y_eval, predictions):.4f}")
    print("\nRelatorio de classificacao:")
    print(classification_report(y_eval, predictions, labels=classes, zero_division=0))
    print("Matriz de confusao (linhas = real, colunas = previsto):")
    print("    " + " ".join(f"{c:>4}" for c in classes))
    for label, row in zip(classes, confusion_matrix(y_eval, predictions, labels=classes)):
        print(f"{label:>4}" + " ".join(f"{v:>4}" for v in row))
    print("\nAtencao: frames gravados em sequencia sao muito parecidos entre si,")
    print("entao essa acuracia tende a ser otimista. O teste real e na webcam.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
