"""
Retrain the static-letter models with the original dataset + your own custom data.

Run from the SignBridge folder:
    python -m src.static_recognition.train_with_custom_data

Options:
    --test-person NAME   keep ALL of this person's custom data for testing only
                         (the most honest test: the model never saw that person)
    --repeat 3           how many times the custom training rows are repeated

New models are saved with a _custom name, your old models are not touched.
"""
import argparse
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_CSV = Path("datasets/processed/static_landmarks.csv")
VIDEO_CSV = Path("datasets/custom_static/video_landmarks.csv")
WEBCAM_DIR = Path("datasets/custom_static/webcam")
OLD_MODEL = Path("models/static_best_model.joblib")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
FEATURES = [f"f{i}" for i in range(63)]

parser = argparse.ArgumentParser()
parser.add_argument("--test-person", default=None)
parser.add_argument("--repeat", type=int, default=3)
args = parser.parse_args()

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# 1. Load the original dataset and the custom data
base = pd.read_csv(BASE_CSV)
base["person"] = "dataset"
base["source"] = "dataset"

custom_files = [VIDEO_CSV] if VIDEO_CSV.exists() else []
custom_files += sorted(WEBCAM_DIR.glob("session_*.csv"))
frames = []
for f in custom_files:
    part = pd.read_csv(f)
    if len(part):
        frames.append(part)
if not frames:
    print("No custom data found. Record some first (collect_static_data or extract_from_videos).")
    raise SystemExit
custom = pd.concat(frames, ignore_index=True)

print("Original dataset rows:", len(base))
print("Custom rows:", len(custom), "| people:", sorted(custom["person"].unique()))
print(custom["label"].value_counts().sort_index().to_string())
print()

# 2. Split. Original data: random 80/20. Custom data: split by whole clip/video
#    (or by whole person), so near-identical neighbouring frames never leak into the test set.
base_train, base_test = train_test_split(
    base, test_size=0.2, random_state=42, stratify=base["label"]
)

if args.test_person:
    mask = custom["person"] == args.test_person.strip().lower()
    if not mask.any():
        print("No custom data for that person. People found:", sorted(custom["person"].unique()))
        raise SystemExit
    custom_test, custom_train = custom[mask], custom[~mask]
else:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(custom, groups=custom["source"]))
    custom_train, custom_test = custom.iloc[train_idx], custom.iloc[test_idx]

train = pd.concat([base_train] + [custom_train] * args.repeat, ignore_index=True)
print(f"Training rows: {len(train)} (custom part repeated {args.repeat}x)")
print(f"Test rows: dataset {len(base_test)}, custom {len(custom_test)}")
print()

X_train, y_train = train[FEATURES], train["label"]
labels = sorted(base["label"].unique())


def evaluate(model, df):
    if df.empty:
        return float("nan"), float("nan"), None
    pred = model.predict(df[FEATURES])
    return (
        accuracy_score(df["label"], pred),
        f1_score(df["label"], pred, average="macro", zero_division=0),
        pred,
    )


# 3. How good is the OLD model on the custom test data? (the "before" number)
old_model = joblib.load(OLD_MODEL)["model"]
old_acc, old_f1, _ = evaluate(old_model, custom_test)
print(f"BEFORE (old model) on custom test data: accuracy {old_acc:.4f} | F1 {old_f1:.4f}")
print()

# 4. Same three models as before
models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, probability=True, random_state=42),
    ),
    "MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
    ),
}

results = []
trained = {}
custom_preds = {}
for name, model in models.items():
    print(f"Training {name} ...")
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start

    d_acc, d_f1, _ = evaluate(model, base_test)
    c_acc, c_f1, c_pred = evaluate(model, custom_test)
    results.append(
        {
            "Model": name,
            "Dataset accuracy": d_acc,
            "Dataset F1": d_f1,
            "Custom accuracy": c_acc,
            "Custom F1": c_f1,
            "Train time (s)": seconds,
        }
    )
    trained[name] = model
    custom_preds[name] = c_pred
    print(f"  Done in {seconds:.1f} s | dataset acc {d_acc:.4f} | custom acc {c_acc:.4f}")

    file_name = name.lower().replace(" ", "_")
    if c_pred is not None:
        report = classification_report(custom_test["label"], c_pred, zero_division=0)
        (OUTPUTS_DIR / f"report_{file_name}_custom.txt").write_text(report, encoding="utf-8")

# 5. Pick the best model by the custom test score and save everything
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUTS_DIR / "static_model_comparison_custom.csv", index=False)
best_name = results_df.sort_values("Custom F1", ascending=False).iloc[0]["Model"]

for name, model in trained.items():
    joblib.dump(model, MODELS_DIR / f"static_{name.lower().replace(' ', '_')}_custom.joblib")
joblib.dump(
    {"name": best_name, "model": trained[best_name]},
    MODELS_DIR / "static_best_model_custom.joblib",
)

cm = confusion_matrix(custom_test["label"], custom_preds[best_name], labels=labels)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title(f"Confusion Matrix on custom test data - {best_name}")
plt.xlabel("Predicted letter")
plt.ylabel("True letter")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "confusion_matrix_custom_best.png", dpi=120)
plt.close()

print()
print("=" * 70)
print(f"BEFORE (old model) on custom test data: accuracy {old_acc:.4f} | F1 {old_f1:.4f}")
print(results_df.round(4).to_string(index=False))
print("=" * 70)
print("Best model (by custom F1):", best_name)
print("Saved: models/static_best_model_custom.joblib (+ one per model)")
print("To use it live, change MODEL_PATH in src/webcam/live_static_test.py to")
print('       "models/static_best_model_custom.joblib"')
