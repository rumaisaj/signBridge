"""
Train the GRU model for dynamic gestures.

Run from the SignBridge folder:
    python -m src.dynamic_recognition.train_gru

Options:
    --epochs 60         number of training rounds
    --min-clips 10      a gesture folder needs at least this many clips to be used
    --test-person NAME  keep ALL clips of this person for testing only (honest test;
                        works only when every gesture also has clips from other people)

Classes are read from the folder names in datasets/custom_dynamic. A new word only
needs its clips recorded, then run this script again.

Saved: models/gru_dynamic.pt, outputs/gru_confusion_matrix.png,
       outputs/gru_training_curve.png, outputs/gru_report.txt
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path("datasets/custom_dynamic")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
EXPECTED_SHAPE = (30, 130)
HIDDEN_SIZE = 64
NUM_LAYERS = 2
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--min-clips", type=int, default=10)
parser.add_argument("--test-person", default=None)
args = parser.parse_args()

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load all clips
clips, labels, people, classes = [], [], [], []
for folder in sorted(DATA_DIR.iterdir()):
    if not folder.is_dir():
        continue
    good = []
    for path in sorted(folder.glob("*.npy")):
        clip = np.load(path)
        if clip.shape == EXPECTED_SHAPE:
            good.append((path, clip))
    if len(good) < args.min_clips:
        print(f"Skipping {folder.name}: {len(good)} clips (need {args.min_clips})")
        continue
    class_index = len(classes)
    classes.append(folder.name)
    for path, clip in good:
        clips.append(clip)
        labels.append(class_index)
        people.append(path.stem.split("_")[0])
    print(f"{folder.name}: {len(good)} clips")

if len(classes) < 2:
    print("Need at least 2 gestures with enough clips.")
    raise SystemExit

X = np.stack(clips).astype(np.float32)
y = np.array(labels)
people = np.array(people)
print("Classes:", classes, "| total clips:", len(y))

# 2. Split into training and testing
if args.test_person:
    test_mask = people == args.test_person.strip().lower()
    if not test_mask.any():
        print("No clips for that person. People found:", sorted(set(people)))
        raise SystemExit
    train_idx, test_idx = np.where(~test_mask)[0], np.where(test_mask)[0]
else:
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
X_train, y_train, X_test, y_test = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
print(f"Training clips: {len(y_train)} | Testing clips: {len(y_test)}\n")


class ClipDataset(Dataset):
    def __init__(self, data, targets, augment):
        self.data, self.targets, self.augment = data, targets, augment

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x = self.data[i].copy()
        if self.augment:
            shift = np.random.randint(-9, 10)  # move the clip in time (live windows are not perfectly aligned)
            if shift > 0:
                x = np.roll(x, shift, axis=0)
                x[:shift] = x[shift]
            elif shift < 0:
                x = np.roll(x, shift, axis=0)
                x[shift:] = x[shift - 1]
            speed = np.random.uniform(0.8, 1.25)  # the sign done a bit slower or faster
            positions = np.clip(np.round(14.5 + (np.arange(len(x)) - 14.5) * speed), 0, len(x) - 1).astype(int)
            x = x[positions]
            noise = np.random.normal(0, 0.01, x.shape).astype(np.float32)
            x = x + noise * (x != 0)  # no noise where the hand is missing
        return torch.from_numpy(x), int(self.targets[i])


class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.drop(out[:, -1, :]))


train_loader = DataLoader(ClipDataset(X_train, y_train, True), batch_size=16, shuffle=True)
model = GRUClassifier(EXPECTED_SHAPE[1], HIDDEN_SIZE, NUM_LAYERS, len(classes))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()


def predict(data):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(data)).argmax(dim=1).numpy()


# 3. Train (the last epoch is kept, so the test clips never influence the model)
losses, train_accs, test_accs = [], [], []
start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_y)
    losses.append(total_loss / len(y_train))
    train_accs.append(accuracy_score(y_train, predict(X_train)))
    test_accs.append(accuracy_score(y_test, predict(X_test)))
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | loss {losses[-1]:.4f} | train acc {train_accs[-1]:.3f} | test acc {test_accs[-1]:.3f}")
print(f"\nTraining time: {time.time() - start:.0f} s")

# 4. Evaluate
y_pred = predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="macro", zero_division=0
)
report = classification_report(
    y_test, y_pred, labels=list(range(len(classes))), target_names=classes, zero_division=0
)
(OUTPUTS_DIR / "gru_report.txt").write_text(report, encoding="utf-8")

cm = confusion_matrix(y_test, y_pred, labels=list(range(len(classes))))
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
plt.title("GRU confusion matrix (test clips)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "gru_confusion_matrix.png", dpi=120)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(losses)
axes[0].set_title("Training loss")
axes[0].set_xlabel("epoch")
axes[1].plot(train_accs, label="train")
axes[1].plot(test_accs, label="test")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("epoch")
axes[1].legend()
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / "gru_training_curve.png", dpi=120)
plt.close()

torch.save(
    {
        "state_dict": model.state_dict(),
        "classes": classes,
        "input_size": EXPECTED_SHAPE[1],
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "seq_len": EXPECTED_SHAPE[0],
    },
    MODELS_DIR / "gru_dynamic.pt",
)

print("=" * 60)
print(report)
print(f"Accuracy {accuracy:.4f} | Precision {precision:.4f} | Recall {recall:.4f} | F1 {f1:.4f}")
print("Saved: models/gru_dynamic.pt and charts in outputs/")
