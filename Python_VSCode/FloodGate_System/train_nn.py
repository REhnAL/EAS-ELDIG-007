
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json
import time

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "camera_dataset.csv"

RESULT_DIR = BASE_DIR / "nn_results"
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "detected",
    "center_x",
    "center_y",
    "area",
    "circularity",
    "aspect_ratio",
    "hue",
    "saturation",
    "value"
]

LABELS = [0, 1, 2, 3]

CLASS_NAMES = [
    "DOWN",
    "UP",
    "NO_OBJECT",
    "TRANSITION"
]

print("=" * 55)
print("FLOODGATE - NEURAL NETWORK TRAINING")
print("=" * 55)

# ==========================================
# LOAD DATASET
# ==========================================

if not DATASET_FILE.exists():
    raise SystemExit("ERROR: Dataset tidak ditemukan!")

df = pd.read_csv(DATASET_FILE)

required_columns = FEATURES + ["label"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise SystemExit(
        f"Missing columns: {missing_columns}"
    )

df[required_columns] = df[
    required_columns
].apply(pd.to_numeric, errors="raise")

if df[required_columns].isna().any().any():
    raise SystemExit("ERROR: Dataset memiliki missing value!")

if not np.isfinite(df[required_columns].to_numpy()).all():
    raise SystemExit("ERROR: Dataset memiliki nilai non-finite!")

if set(df["label"].unique()) != set(LABELS):
    raise SystemExit("ERROR: Label dataset tidak sesuai!")

print("\n[1] DATASET INFORMATION")

print("Total samples :", len(df))
print("Input features:", len(FEATURES))
print("Missing values:", df[required_columns].isna().sum().sum())

print("\nClass distribution:")

for label, name in zip(LABELS, CLASS_NAMES):

    count = (df["label"] == label).sum()

    print(f"{name:12s}: {count}")

if "session_id" in df.columns:
    print("\nTotal sessions:", df["session_id"].nunique())

# ==========================================
# INPUT AND TARGET
# ==========================================

X = df[FEATURES].copy()

y = df["label"].astype(int)

# ==========================================
# DATA SPLITTING
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\n[2] DATA SPLITTING")

print("Training   :", len(X_train))
print("Validation :", len(X_val))
print("Testing    :", len(X_test))

# ==========================================
# BUILD NEURAL NETWORK
# ==========================================

model = Pipeline([

    (
        "scaler",
        StandardScaler()
    ),

    (
        "mlp",
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=RANDOM_STATE,
            early_stopping=False,
            tol=0.0001,
            n_iter_no_change=30,
            verbose=False
        )
    )

])

# ==========================================
# TRAINING
# ==========================================

print("\n[3] TRAINING NEURAL NETWORK")
print("Training started...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

mlp = model.named_steps["mlp"]

print("Training completed!")
print(f"Training time : {training_time:.3f} s")
print("Iterations    :", mlp.n_iter_)
print(f"Final loss    : {mlp.loss_:.6f}")

# ==========================================
# MODEL PREDICTION
# ==========================================

y_train_pred = model.predict(X_train)

y_val_pred = model.predict(X_val)

y_test_pred = model.predict(X_test)

train_acc = accuracy_score(
    y_train, y_train_pred
)

val_acc = accuracy_score(
    y_val, y_val_pred
)

test_acc = accuracy_score(
    y_test, y_test_pred
)

precision = precision_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

# ==========================================
# EVALUATION RESULTS
# ==========================================

print("\n[4] MODEL EVALUATION")

print("-" * 55)

print(f"Training Accuracy   : {train_acc * 100:.2f}%")
print(f"Validation Accuracy : {val_acc * 100:.2f}%")
print(f"Testing Accuracy    : {test_acc * 100:.2f}%")

print("-" * 55)

print(f"Macro Precision : {precision:.4f}")
print(f"Macro Recall    : {recall:.4f}")
print(f"Macro F1-Score  : {f1:.4f}")

report = classification_report(
    y_test,
    y_test_pred,
    labels=LABELS,
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=LABELS
)

print("\nConfusion Matrix:")
print(cm)

# ==========================================
# RULE-BASED BASELINE
# ==========================================

baseline_pred = np.where(
    X_test["detected"] == 0,
    2,
    np.where(
        X_test["center_x"] < 370,
        1,
        np.where(
            X_test["center_x"] > 430,
            0,
            3
        )
    )
)

baseline_acc = accuracy_score(
    y_test,
    baseline_pred
)

print("\n[5] BASELINE COMPARISON")

print(f"Rule-Based Accuracy : {baseline_acc * 100:.2f}%")
print(f"MLP Accuracy        : {test_acc * 100:.2f}%")

# ==========================================
# SAVE MODEL
# ==========================================

model_path = RESULT_DIR / "floodgate_nn.joblib"

joblib.dump(model, model_path)

print("\n[6] SAVING RESULTS")

print("Model saved:", model_path)

# ==========================================
# SAVE METRICS
# ==========================================

metrics = {
    "total_samples": int(len(df)),
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "testing_samples": int(len(X_test)),
    "training_accuracy": float(train_acc),
    "validation_accuracy": float(val_acc),
    "testing_accuracy": float(test_acc),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "rule_based_accuracy": float(baseline_acc),
    "training_time_seconds": float(training_time),
    "iterations": int(mlp.n_iter_),
    "final_loss": float(mlp.loss_),
    "hidden_layers": [32, 16],
    "features": FEATURES,
    "classes": CLASS_NAMES,
    "evaluation_type": "same-session stratified split"
}

with open(
    RESULT_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)

# ==========================================
# SAVE TEST PREDICTIONS
# ==========================================

probabilities = model.predict_proba(X_test)

predictions = X_test.copy()

predictions["actual_label"] = y_test.to_numpy()

predictions["predicted_label"] = y_test_pred

predictions["actual_class"] = [
    CLASS_NAMES[i] for i in y_test
]

predictions["predicted_class"] = [
    CLASS_NAMES[i] for i in y_test_pred
]

predictions["confidence"] = probabilities.max(axis=1)

predictions["correct"] = (
    predictions["actual_label"]
    == predictions["predicted_label"]
).astype(int)

predictions.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

# ==========================================
# SAVE CONFUSION MATRIX CSV
# ==========================================

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)

# ==========================================
# SAVE DATA SPLIT
# ==========================================

split_df = df.copy()

split_df["split"] = ""

split_df.loc[X_train.index, "split"] = "TRAIN"

split_df.loc[X_val.index, "split"] = "VALIDATION"

split_df.loc[X_test.index, "split"] = "TEST"

split_df.to_csv(
    RESULT_DIR / "dataset_split.csv",
    index=False
)

# ==========================================
# PLOT 1: TRAINING LOSS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(mlp.loss_curve_) + 1),
    mlp.loss_curve_,
    color="#2563EB",
    linewidth=2
)

plt.title("FLOODGATE - Neural Network Training Loss")

plt.xlabel("Iteration")
plt.ylabel("Loss")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "training_loss.png",
    dpi=300
)

plt.close()

pd.DataFrame({
    "iteration": range(
        1, len(mlp.loss_curve_) + 1
    ),
    "loss": mlp.loss_curve_
}).to_csv(
    RESULT_DIR / "training_loss.csv",
    index=False
)

# ==========================================
# PLOT 2: CONFUSION MATRIX
# ==========================================

fig, ax = plt.subplots(figsize=(8, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

display.plot(
    cmap="Blues",
    values_format="d",
    ax=ax,
    colorbar=False
)

plt.title("FLOODGATE - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# PLOT 3: ACCURACY COMPARISON
# ==========================================

names = [
    "Training",
    "Validation",
    "Testing"
]

values = [
    train_acc * 100,
    val_acc * 100,
    test_acc * 100
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    names,
    values,
    color=[
        "#16A34A",
        "#EAB308",
        "#2563EB"
    ]
)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center",
        fontweight="bold"
    )

plt.ylim(0, 110)

plt.ylabel("Accuracy (%)")

plt.title("FLOODGATE - Model Accuracy")

plt.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# PLOT 4: POSITION DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

for label, name, color in [
    (0, "DOWN", "#2563EB"),
    (1, "UP", "#16A34A"),
    (3, "TRANSITION", "#EAB308")
]:

    subset = df[df["label"] == label]

    plt.scatter(
        subset["center_x"],
        subset["center_y"],
        label=name,
        color=color,
        alpha=0.5,
        s=15
    )

plt.axvline(
    370,
    color="orange",
    linestyle="--"
)

plt.axvline(
    400,
    color="black",
    linestyle="--"
)

plt.axvline(
    430,
    color="orange",
    linestyle="--"
)

plt.xlim(0, 800)
plt.ylim(600, 0)

plt.xlabel("Center X (pixel)")
plt.ylabel("Center Y (pixel)")

plt.title("FLOODGATE - Object Position Distribution")

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "position_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)

print("NEURAL NETWORK TRAINING COMPLETED")

print("=" * 55)

print(f"Training Accuracy   : {train_acc * 100:.2f}%")
print(f"Validation Accuracy : {val_acc * 100:.2f}%")
print(f"Testing Accuracy    : {test_acc * 100:.2f}%")
print(f"Macro F1-Score      : {f1:.4f}")

print("\nAll results saved to:")

print(RESULT_DIR)

print("\nIMPORTANT:")

print("This is an internal evaluation.")
print("Independent-session testing is still required.")

print("=" * 55)
    