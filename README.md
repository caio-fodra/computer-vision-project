<div align="center">

# Hand Sign Recognition

Real-time hand sign recognition with OpenCV, MediaPipe Hands, and a custom landmark classifier.

[Setup](#setup) | [Supported signs](#supported-signs) | [Run the pipeline](#run-the-pipeline) | [Metrics](#metrics) | [Controls](#controls) | [Project layout](#project-layout)

</div>

<!--
GIF da demonstração, 10 a 15 s, com python main.py:
1. formar uma palavra curta com sinais estáveis (por exemplo L, U, A)
2. juntar polegar e indicador para inserir um espaço
3. mostrar as duas mãos para limpar o texto
Enquadrar só as mãos, com fundo neutro e boa luz. Salvar em docs/demo.gif e trocar este bloco por:
![Hand sign recognition demo](docs/demo.gif)
-->

---

## Overview

The application tracks 21 hand landmarks, converts them into 63 normalized features, and classifies signs with a scikit-learn MLP model. You can collect examples with your webcam and train a model for your setup. If no trained model is available, the app falls back to a small rule-based recognizer.

Features: for each of the 21 MediaPipe hand landmarks, the (x, y, z) coordinates are taken relative to the wrist (landmark 0), mirrored on the x-axis for a left hand, and scaled by the largest absolute coordinate value, giving 63 normalized features (`hand_features.py`).

## Supported signs

There is no fixed, pre-trained gesture vocabulary in this repository — no dataset or trained model is committed, so no accuracy figure is claimed here. Which signs work depends on which mode is running:

- **Trained model (`models/landmark_model.joblib`, after you train it):** any letter **A–Z** that you collect yourself. `collect_data.py` records a letter when you press its key (`A`–`Z`); `train_landmarks.py` only keeps letters with at least **50 examples** each, and you need at least **2 different letters** to train. Each recording burst captures up to **150 frames** of the same pose, so one key press per letter is usually enough to reach the minimum — but vary hand angle, distance and lighting across bursts for a model that works in practice.
- **Heuristic fallback (no trained model yet):** the rule-based recognizer in `main.py` (`recognize_sign`) distinguishes these signs from finger positions: **A, B, D, F, I, L, S, U, V, W, Y**. It also has a rule for the "I Love You" pose (thumb, index and pinky extended), but that multi-word label is shown on screen only — it is not added to the typed text, because the app only inserts single letters (or a space).
- **Gestures that are not letters:** pinch thumb + index finger (or press `Space`) inserts a space; showing two hands clears the text.

## Setup

Requirements: Python 3.9 or newer and a working webcam.

```bash
git clone https://github.com/caio-fodra/computer-vision-project.git
cd computer-vision-project
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the pipeline

### 1. Collect examples

```bash
python collect_data.py
```

Show a hand sign and press its letter key (`A`-`Z`). Each recording burst captures up to 150 frames. Collect at least two different letters, with at least 50 examples for each class you want to train.

The examples are appended to `data/landmarks.csv` (header `label,f0..f62`, one row per frame). Press `Backspace` to cancel the current burst (frames already saved stay saved) and `Esc` to quit. The script prints the running count per letter when it exits.

### 2. Train the classifier

```bash
python train_landmarks.py --data data/landmarks.csv
```

Without `--data`, the script uses every landmarks CSV it finds (`data/landmarks.csv` and `data/mnist_landmarks.csv`, see `config.py`). It trains a `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=1000)` pipeline on an 80/20 stratified train/test split (`random_state=42`), prints the evaluation metrics (see [Metrics](#metrics)), and saves the trained model to `models/landmark_model.joblib`.

### 3. Start recognition

```bash
python main.py
```

The application searches camera indexes for a working webcam and loads the trained model when available. Dataset files and trained models are generated locally; they are not required in the source commit (and are ignored by `.gitignore`).

## Metrics

No accuracy number is published for this project, because there is no committed dataset or model to measure — any figure would have to come from your own data. Two commands generate the numbers, both from your local CSV:

**1. Metrics printed by training** — run the training command above. It prints, on the 20% stratified test split, a `classification_report` (precision, recall, F1 per letter) and a confusion matrix (rows = true label, columns = predicted label).

```bash
python train_landmarks.py --data data/landmarks.csv
```

**2. Evaluate an already-trained model without retraining** — `eval.py` loads `models/landmark_model.joblib` and evaluates it on a CSV. By default it uses the same 20% hold-out split as training (seed 42); pass `--no-split` to evaluate on every row of a file, which is the honest check when that file is a separate recording session the model never saw.

```bash
python eval.py --data data/landmarks.csv
python eval.py --data data/session2.csv --no-split
python eval.py --model models/landmark_model.joblib --data data/landmarks.csv
```

Both commands print accuracy, the classification report and the confusion matrix. **Read the numbers with care:** frames recorded in one burst are almost identical to each other, so a hold-out split of the same file tends to be optimistic. A model that scores well there can still fail on a new hand, angle or lighting. The real test is the live webcam demo, ideally with examples collected in a different session than the training ones.

## Controls

| Action | Control |
| --- | --- |
| Add a recognized sign | Hold the hand pose steady |
| Insert a space | Pinch thumb and index finger, or press `Space` |
| Delete the last character | `Backspace` |
| Clear the text | Show two hands |
| Exit | `Q` or `Esc` |

The app waits for a stable pose before adding a character. Release the pose between signs.

## Configuration

Adjust camera detection and tracking thresholds, model confidence, and data/model paths in `config.py`.

## Project layout

```text
.
|-- camera.py           # Webcam access and MediaPipe hand detection
|-- collect_data.py     # Webcam dataset collection
|-- config.py           # Paths, thresholds, and keyboard controls
|-- eval.py             # Evaluate a trained model (accuracy, report, confusion matrix)
|-- hand_features.py    # Landmark feature extraction and normalization
|-- main.py             # Real-time recognition and text input
|-- train_landmarks.py  # MLP training and evaluation
`-- requirements.txt    # Python dependencies
```

The `data/` and `models/` directories are created as needed and contain generated local files.

## Troubleshooting

- **No camera found:** Check that the webcam is connected and not being used by another application.
- **Model not found:** Run the collection and training steps above. The app uses heuristic recognition until a trained model is available.
- **Low recognition accuracy:** Collect more varied examples across hand angles, distances, and lighting conditions, then retrain.
