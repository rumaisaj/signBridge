import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts as files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_CSV = Path("datasets/processed/static_landmarks.csv")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# 1. Load the data
data = pd.read_csv(DATA_CSV)
X = data.drop(columns=["label"])
y = data["label"]
print("Loaded data:", X.shape[0], "samples,", X.shape[1], "features,", y.nunique(), "classes")

# 2. Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", len(X_train), " Testing samples:", len(X_test))
print()

# 3. The three models we want to compare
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
trained_models = {}
labels = sorted(y.unique())

# 4. Train, test, and save results for each model
for name, model in models.items():
    print(f"Training {name} ...")
    start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    results.append(
        {
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Train time (s)": train_seconds,
        }
    )
    trained_models[name] = model
    print(f"  Done in {train_seconds:.1f} s | Accuracy: {accuracy:.4f} | F1-score: {f1:.4f}")

    file_name = name.lower().replace(" ", "_")

    # Save the full per-letter report
    report = classification_report(y_test, y_pred, zero_division=0)
    (OUTPUTS_DIR / f"report_{file_name}.txt").write_text(report, encoding="utf-8")

    # Save the confusion matrix picture
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted letter")
    plt.ylabel("True letter")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"confusion_matrix_{file_name}.png", dpi=120)
    plt.close()
    print()

# 5. Compare the models
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUTS_DIR / "static_model_comparison.csv", index=False)

plot_df = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
    var_name="Metric",
    value_name="Score",
)
plt.figure(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric")
plt.ylim(0.5, 1.0)
plt.title("Static Gesture Models - Comparison")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "model_comparison.png", dpi=120)
plt.close()

# 6. Save every model, and mark the best one (highest F1-score)
for name, model in trained_models.items():
    file_name = name.lower().replace(" ", "_")
    joblib.dump(model, MODELS_DIR / f"static_{file_name}.joblib")

best_name = results_df.sort_values("F1-score", ascending=False).iloc[0]["Model"]
joblib.dump(
    {"name": best_name, "model": trained_models[best_name]},
    MODELS_DIR / "static_best_model.joblib",
)

print("=" * 60)
print(results_df.round(4).to_string(index=False))
print("=" * 60)
print("Best model:", best_name)
print("Saved models in:", MODELS_DIR)
print("Saved charts and reports in:", OUTPUTS_DIR)
