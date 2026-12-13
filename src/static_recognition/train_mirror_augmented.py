"""
Retrain the static-letter models with LEFT + RIGHT hand (mirror augmentation).

Why: the Kaggle ASL images show one hand (mostly left-hand style). A right hand is
the mirror image, so the old model guesses wrong or does not detect it.
Fix: add an x-mirrored copy of every training row, so the model sees both hands.

Run from the SignBridge folder:
    python -m src.static_recognition.train_mirror_augmented

Options:
    --only svm        train only one model: svm | rf | mlp   (default: all three)
    --custom          also merge custom data (webcam sessions + video_landmarks.csv)
                      recorded with collect_static_data / extract_from_videos
                      (custom rows are mirrored too, and repeated 3x)

Old models are NOT touched. New files:
    models/static_<name>_mirror.joblib
    models/static_best_model_mirror.joblib   (use this one in live tests)
    outputs/static_model_comparison_mirror.csv
    outputs/confusion_matrix_mirror_best.png
"""
import argparse
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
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
parser.add_argument("--only", choices=["svm", "rf", "mlp"], default=None)
parser.add_argument("--custom", action="store_true")
parser.add_argument("--repeat", type=int, default=3, help="repeat custom training rows")
args = parser.parse_args()

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def mirror(df):
    """Flip the x coordinate of all 21 landmarks (left hand <-> right hand)."""
    out = df.copy()
    arr = np.array(out[FEATURES], dtype=float).reshape(-1, 21, 3)
    arr[:, :, 0] *= -1
    out[FEATURES] = arr.reshape(-1, 63)
    return out


def evaluate(model, df):
    pred = model.predict(df[FEATURES])
    return (
        accuracy_score(df["label"], pred),
        f1_score(df["label"], pred, average="macro", zero_division=0),
        pred,
    )


# 1. Load + split the original dataset (same split settings as the first training)
base = pd.read_csv(BASE_CSV)
base_train, base_test = train_test_split(
    base[["label"] + FEATURES], test_size=0.2, random_state=42, stratify=base["label"]
)
base_test_mirror = mirror(base_test)  # = the same test hands, but as a RIGHT hand
labels = sorted(base["label"].unique())

# 2. BEFORE: how does the old model do on mirrored (other-hand) data?
old_model = joblib.load(OLD_MODEL)["model"]
b_acc, b_f1, _ = evaluate(old_model, base_test)
bm_acc, bm_f1, _ = evaluate(old_model, base_test_mirror)
print("BEFORE (old model)")
print(f"  original-hand test : accuracy {b_acc:.4f} | F1 {b_f1:.4f}")
print(f"  mirrored-hand test : accuracy {bm_acc:.4f} | F1 {bm_f1:.4f}   <- this is your right-hand problem")
print()

# 3. Training data = original + mirrored copy (+ custom data if asked)
train_parts = [base_train, mirror(base_train)]
custom_test = None
if args.custom:
    files = [VIDEO_CSV] if VIDEO_CSV.exists() else []
    files += sorted(WEBCAM_DIR.glob("session_*.csv"))
    parts = [pd.read_csv(f) for f in files]
    parts = [p for p in parts if len(p)]
    if parts:
        custom = pd.concat(parts, ignore_index=True)
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr, te = next(splitter.split(custom, groups=custom["source"]))
        c_train, custom_test = custom.iloc[tr], custom.iloc[te]
        c_train = c_train[["label"] + FEATURES]
        for _ in range(args.repeat):
            train_parts += [c_train, mirror(c_train)]
        print(f"Custom data merged: {len(custom)} rows ({len(c_train)} train, {len(custom_test)} test)")
    else:
        print("--custom given but no custom data found, continuing without it.")

train = pd.concat(train_parts, ignore_index=True)
print(f"Training rows: {len(train)}")
print()

# 4. Models
all_models = {
    "Random Forest": ("rf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
    "SVM": (
        "svm",
        make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, probability=True, random_state=42)),
    ),
    "MLP": (
        "mlp",
        make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=42),
        ),
    ),
}
if args.only:
    all_models = {k: v for k, v in all_models.items() if v[0] == args.only}

results, trained, preds_mirror = [], {}, {}
for name, (_, model) in all_models.items():
    print(f"Training {name} ... (SVM can take a few minutes)")
    start = time.time()
    model.fit(train[FEATURES], train["label"])
    seconds = time.time() - start

    o_acc, o_f1, _ = evaluate(model, base_test)
    m_acc, m_f1, m_pred = evaluate(model, base_test_mirror)
    row = {
        "Model": name,
        "Original-hand acc": o_acc,
        "Mirrored-hand acc": m_acc,
        "Mirrored-hand F1": m_f1,
        "Train time (s)": seconds,
    }
    if custom_test is not None:
        row["Custom acc"] = evaluate(model, custom_test)[0]
    results.append(row)
    trained[name] = model
    preds_mirror[name] = m_pred
    print(f"  Done in {seconds:.0f} s | original {o_acc:.4f} | mirrored {m_acc:.4f}")

# 5. Save
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUTS_DIR / "static_model_comparison_mirror.csv", index=False)
best_name = results_df.sort_values("Mirrored-hand F1", ascending=False).iloc[0]["Model"]

for name, model in trained.items():
    joblib.dump(model, MODELS_DIR / f"static_{name.lower().replace(' ', '_')}_mirror.joblib")
joblib.dump({"name": best_name, "model": trained[best_name]}, MODELS_DIR / "static_best_model_mirror.joblib")

# 6. Where is the best model still weak? (mirrored test)
y_true, y_pred = base_test_mirror["label"].to_numpy(), preds_mirror[best_name]
per_letter = (
    pd.DataFrame({"label": y_true, "ok": y_pred == y_true}).groupby("label")["ok"].mean().sort_values()
)
conf = pd.DataFrame({"true": y_true, "pred": y_pred})
conf = conf[conf["true"] != conf["pred"]].value_counts().head(8)

cm = confusion_matrix(y_true, y_pred, labels=labels)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title(f"Confusion Matrix, mirrored-hand test - {best_name}")
plt.xlabel("Predicted letter")
plt.ylabel("True letter")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "confusion_matrix_mirror_best.png", dpi=120)
plt.close()

print()
print("=" * 70)
print(f"BEFORE (old model): original {b_acc:.4f} | mirrored {bm_acc:.4f}")
print(results_df.round(4).to_string(index=False))
print("=" * 70)
print("Best model:", best_name)
print("5 weakest letters (mirrored test):")
for letter, acc in per_letter.head(5).items():
    print(f"  {letter}: {acc * 100:.0f}%")
print("Most common mix-ups (true -> predicted : count):")
for (t, p), n in conf.items():
    print(f"  {t} -> {p} : {n}")
print()
print("Saved: models/static_best_model_mirror.joblib")
print("Live use: change MODEL_PATH in live_sentence_test.py to")
print('       "models/static_best_model_mirror.joblib"')
print("NOTE: these numbers come from the same dataset, so the real test is YOUR right hand live.")
